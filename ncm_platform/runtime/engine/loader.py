import contextlib
import copy
import gc
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Tuple

import torch
from tokenizers import Tokenizer

from .models import NCMConfig, NCMGenerator, NCMTokenizerVQVAE


class CheckpointParityError(RuntimeError):
    """Raised when Stage 1 VQ-VAE, Stage 2 Generator, or Tokenizer hashes/configs mismatch."""


@dataclass
class LatentPoolSpec:
    pool_id: str
    tokenizer: Optional[Tokenizer]
    tokenizer_sha256: str
    vq_model: Optional[NCMTokenizerVQVAE]
    vq_sha256: str
    vq_config: NCMConfig
    description: str = ""
    backend: str = "ncm_vq"
    hf_model: Optional[object] = None
    hf_tokenizer: Optional[object] = None
    base_model_id: Optional[str] = None
    adapter_dtype: Optional[str] = None
    quantization: str = "none"
    lock: threading.RLock = field(default_factory=threading.RLock)


@dataclass
class ExpertSpec:
    name: str
    pool_id: str
    model: Optional[NCMGenerator]
    verifier_type: str
    default_temperature: float
    fallback_expert: Optional[str]
    description: str
    adapter_name: Optional[str] = None
    adapter_path: Optional[Path] = None
    adapter_digest: Optional[str] = None


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class NCMModelRegistry:
    """
    Multi-Pool NCM Model Registry:
    - Supports Pool A (L=256 Python/Godot) and Pool B (L=512 Web/Java/MATLAB) concurrently,
      as well as legacy single-pool registry.json files.
    - Enforces SHA-256 hash locks, special token IDs (<MASK>=0, <PAD>=1, <EOS>=2), and VRAM ceilings.
    """

    def __init__(self, registry_path: str = "config/registry.json", device: Optional[str] = None):
        self.registry_path = Path(registry_path).resolve()
        self.root_dir = self.registry_path.parent
        # If registry sits inside config/, resolve relative checkpoint paths from package root if needed
        self.package_root = self.root_dir.parent if self.root_dir.name == "config" else self.root_dir
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        with open(self.registry_path, "r", encoding="utf-8") as f:
            self.raw_registry = json.load(f)

        self.pools: Dict[str, LatentPoolSpec] = {}
        self.experts: Dict[str, ExpertSpec] = {}
        self.missing_experts: Dict[str, str] = {}
        self.entropy_threshold: float = float(self.raw_registry.get("entropy_branch_threshold", 3.2))
        self._reload_lock = threading.RLock()

    # Backward-compatible properties when a single pool is loaded
    @property
    def tokenizer(self) -> Optional[Tokenizer]:
        first = next(iter(self.pools.values()), None)
        return first.tokenizer if first else None

    @property
    def vq_model(self) -> Optional[NCMTokenizerVQVAE]:
        first = next(iter(self.pools.values()), None)
        return first.vq_model if first else None

    @property
    def vq_config(self) -> Optional[NCMConfig]:
        first = next(iter(self.pools.values()), None)
        return first.vq_config if first else None

    def _resolve_path(self, rel_or_abs: str) -> Path:
        p = Path(rel_or_abs)
        if p.is_absolute():
            return p
        cand_root = (self.root_dir / p).resolve()
        if cand_root.exists():
            return cand_root
        return (self.package_root / p).resolve()

    def _resolve_model_ref(self, base_id: str) -> str:
        local_cand = self._resolve_path(base_id)
        return str(local_cand) if local_cand.exists() else base_id

    @staticmethod
    def _norm_adapter_dtype(adapter_dtype: Optional[str]) -> Optional[str]:
        if not adapter_dtype:
            return None
        return str(adapter_dtype).strip().lower()

    def _pool_backbone_signature(self, pool_cfg: Dict[str, Any]) -> Tuple[str, str, str, int, Optional[str]]:
        backend = str(pool_cfg.get("backend", "ncm_vq")).strip()
        model_ref = self._resolve_model_ref(str(pool_cfg.get("base_model", ""))) if backend == "hf_lora" else ""
        quant_mode = str(pool_cfg.get("quantization", "none")).strip().lower()
        seq_len = int(pool_cfg.get("seq_len", 512))
        adapter_dtype = self._norm_adapter_dtype(pool_cfg.get("adapter_dtype"))
        return (backend, model_ref, quant_mode, seq_len, adapter_dtype)

    @classmethod
    def _existing_pool_signature(cls, pool: LatentPoolSpec) -> Tuple[str, str, str, int, Optional[str]]:
        return (
            pool.backend,
            str(pool.base_model_id or ""),
            str(pool.quantization or "none").strip().lower(),
            int(pool.vq_config.seq_len),
            cls._norm_adapter_dtype(pool.adapter_dtype),
        )

    @staticmethod
    def _adapter_dir_digest(adapter_dir: Optional[Path]) -> Optional[str]:
        if adapter_dir is None or not adapter_dir.exists():
            return None
        h = hashlib.sha256()
        for fpath in sorted(p for p in adapter_dir.rglob("*") if p.is_file()):
            rel = fpath.relative_to(adapter_dir).as_posix()
            st = fpath.stat()
            h.update(f"{rel}:{st.st_size}:{compute_file_sha256(fpath)}\n".encode("utf-8"))
        return h.hexdigest()

    @staticmethod
    def verify_tokenizer_contract(tokenizer: Tokenizer) -> None:
        required_ids = {"<MASK>": 0, "<PAD>": 1, "<EOS>": 2}
        for tok, expected_id in required_ids.items():
            actual_id = tokenizer.token_to_id(tok)
            if actual_id != expected_id:
                raise CheckpointParityError(
                    f"Tokenizer contract violation: expected {tok} == {expected_id}, got {actual_id}"
                )

    def _load_hf_lora_pool(self, pool_id: str, pool_cfg: Dict) -> LatentPoolSpec:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        base_id = pool_cfg["base_model"]
        model_ref = self._resolve_model_ref(base_id)

        hf_tok = AutoTokenizer.from_pretrained(model_ref, trust_remote_code=False)
        if hf_tok.pad_token_id is None:
            hf_tok.pad_token = hf_tok.eos_token
        hf_tok.padding_side = "left"

        use_bf16 = self.device.startswith("cuda") and torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if use_bf16 else (torch.float16 if self.device.startswith("cuda") else torch.float32)
        quant_mode = str(pool_cfg.get("quantization", "none")).strip().lower()
        load_kwargs: Dict[str, Any] = {"trust_remote_code": False}
        try:
            from transformers import PreTrainedModel

            if hasattr(PreTrainedModel, "set_use_kernels"):
                load_kwargs["use_kernels"] = False
        except Exception:
            pass
        if quant_mode in ("4bit", "8bit"):
            try:
                from transformers import BitsAndBytesConfig
            except ImportError as exc:
                raise RuntimeError(
                    f"Pool '{pool_id}' requested quantization='{quant_mode}', but BitsAndBytesConfig is unavailable."
                ) from exc
            if quant_mode == "4bit":
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=dtype,
                )
            else:
                load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            load_kwargs["device_map"] = {"": self.device}
        else:
            load_kwargs["dtype"] = dtype

        try:
            hf_model = AutoModelForCausalLM.from_pretrained(model_ref, attn_implementation="sdpa", **load_kwargs)
        except (TypeError, ValueError):
            hf_model = AutoModelForCausalLM.from_pretrained(model_ref, **load_kwargs)
        if quant_mode not in ("4bit", "8bit"):
            hf_model.to(self.device)
        hf_model.eval()

        seq_len = int(pool_cfg.get("seq_len", 512))
        cfg = NCMConfig(
            domain_name=pool_id,
            seq_len=seq_len,
            vocab_size=len(hf_tok),
            scales=(2, 4, 8, 16, 32, 64, 128, 256, 512) if seq_len >= 512 else (2, 4, 8, 16, 32, 64, 128, 256),
            dim=int(getattr(hf_model.config, "hidden_size", 896)),
        )
        return LatentPoolSpec(
            pool_id=pool_id,
            tokenizer=None,
            tokenizer_sha256="hf_pretrained",
            vq_model=None,
            vq_sha256="hf_pretrained",
            vq_config=cfg,
            description=pool_cfg.get("description", ""),
            backend="hf_lora",
            hf_model=hf_model,
            hf_tokenizer=hf_tok,
            base_model_id=model_ref,
            adapter_dtype=pool_cfg.get("adapter_dtype"),
            quantization=quant_mode,
        )

    @staticmethod
    def _maybe_cast_adapter_dtype(hf_model: Optional[object], adapter_dtype: Optional[str]) -> None:
        if hf_model is None or not adapter_dtype:
            return
        norm = str(adapter_dtype).strip().lower()
        target_dtype = None
        if norm in ("bfloat16", "bf16"):
            target_dtype = torch.bfloat16
        elif norm in ("float16", "fp16", "half"):
            target_dtype = torch.float16
        elif norm in ("float32", "fp32"):
            target_dtype = torch.float32
        if target_dtype is None:
            raise ValueError(f"Unsupported adapter_dtype='{adapter_dtype}'. Expected bfloat16, float16, or float32.")
        for name, param in hf_model.named_parameters():
            if ("lora_A" in name or "lora_B" in name) and param.dtype != target_dtype:
                param.data = param.data.to(target_dtype)

    @staticmethod
    def _invalidate_fast_adapter_cache(hf_model: Optional[object]) -> None:
        if hf_model is None:
            return
        if hasattr(hf_model, "_ncm_fast_tuner_layers"):
            try:
                delattr(hf_model, "_ncm_fast_tuner_layers")
            except Exception:
                setattr(hf_model, "_ncm_fast_tuner_layers", None)
        if hasattr(hf_model, "eval") and callable(hf_model.eval):
            hf_model.eval()
        if hasattr(hf_model, "named_parameters"):
            for name, param in hf_model.named_parameters():
                if ("lora_A" in name or "lora_B" in name) and getattr(param, "requires_grad", False):
                    param.requires_grad_(False)

    @staticmethod
    def _compute_adapter_bytes(hf_model: Optional[object], adapter_name: Optional[str]) -> int:
        if hf_model is None or not adapter_name:
            return 0
        if adapter_name not in getattr(hf_model, "peft_config", {}):
            return 0
        try:
            from peft import get_peft_model_state_dict

            sd = get_peft_model_state_dict(hf_model, adapter_name=adapter_name)
            return sum(t.nelement() * t.element_size() for t in sd.values() if torch.is_tensor(t))
        except Exception:
            return 0

    @staticmethod
    def _restore_valid_active_adapter(hf_model: Optional[object], preferred: Optional[str] = None) -> None:
        if hf_model is None:
            return
        peft_cfg = getattr(hf_model, "peft_config", None)
        if not isinstance(peft_cfg, dict) or not peft_cfg:
            return
        target = preferred if (preferred and preferred in peft_cfg) else next(iter(peft_cfg.keys()))
        if hasattr(hf_model, "set_adapter"):
            try:
                hf_model.set_adapter(target, inference_mode=True)
            except TypeError:
                hf_model.set_adapter(target)

    def _load_pool(self, pool_id: str, pool_cfg: Dict) -> LatentPoolSpec:
        if pool_cfg.get("backend", "ncm_vq") == "hf_lora":
            return self._load_hf_lora_pool(pool_id, pool_cfg)
        tok_path = self._resolve_path(pool_cfg["tokenizer_path"])
        if not tok_path.exists():
            raise FileNotFoundError(f"[{pool_id}] Tokenizer not found: {tok_path}")
        tokenizer = Tokenizer.from_file(str(tok_path))
        self.verify_tokenizer_contract(tokenizer)
        tok_sha = compute_file_sha256(tok_path)

        vq_path = self._resolve_path(pool_cfg["shared_vq_path"])
        if not vq_path.exists():
            raise FileNotFoundError(f"[{pool_id}] Shared Stage 1 VQ-VAE not found: {vq_path}")
        vq_sha = compute_file_sha256(vq_path)
        vq_ckpt = torch.load(vq_path, map_location=self.device, weights_only=True)

        if vq_ckpt.get("tokenizer_sha256") != tok_sha:
            raise CheckpointParityError(
                f"[{pool_id}] Stage 1 VQ-VAE tokenizer hash mismatch! Expected {tok_sha}, "
                f"ckpt has {vq_ckpt.get('tokenizer_sha256')}"
            )

        vq_config = NCMConfig.from_dict(vq_ckpt["config"])
        if vq_config.vocab_size != tokenizer.get_vocab_size():
            raise CheckpointParityError(
                f"[{pool_id}] Vocab size mismatch: VQ-VAE={vq_config.vocab_size}, "
                f"Tokenizer={tokenizer.get_vocab_size()}"
            )

        vq = NCMTokenizerVQVAE(vq_config).to(self.device)
        vq.load_state_dict(vq_ckpt["state_dict"])
        vq.eval()

        return LatentPoolSpec(
            pool_id=pool_id,
            tokenizer=tokenizer,
            tokenizer_sha256=tok_sha,
            vq_model=vq,
            vq_sha256=vq_sha,
            vq_config=vq_config,
            description=pool_cfg.get("description", ""),
        )

    def _can_reload_hf_lora_in_place(self, enabled_pools_cfg: Dict[str, Dict[str, Any]]) -> bool:
        if not self.pools or not enabled_pools_cfg:
            return False
        for pool_id, pool_cfg in enabled_pools_cfg.items():
            existing = self.pools.get(pool_id)
            if existing is None or existing.backend != "hf_lora" or existing.hf_model is None:
                return False
            if self._pool_backbone_signature(pool_cfg) != self._existing_pool_signature(existing):
                return False
        return True

    def _reload_hf_lora_pools_in_place(
        self,
        new_raw: Dict[str, Any],
        enabled_pools_cfg: Dict[str, Dict[str, Any]],
        *,
        skip_missing_experts: bool = False,
    ) -> None:
        from peft import PeftModel, get_peft_model_state_dict, set_peft_model_state_dict

        new_entropy_threshold = float(new_raw.get("entropy_branch_threshold", 3.2))
        max_vram_gb = float(new_raw.get("max_vram_gb", 1.5))

        with contextlib.ExitStack() as stack:
            for pool in list(self.pools.values()):
                stack.enter_context(pool.lock)

            pre_stage_gb = self._compute_footprint_gb(self.pools, self.experts)
            dropped_pool_ids = [pid for pid in self.pools if pid not in enabled_pools_cfg]
            dropped_gb = (
                self._compute_footprint_gb(
                    {pid: self.pools[pid] for pid in dropped_pool_ids},
                    {name: spec for name, spec in self.experts.items() if spec.pool_id in dropped_pool_ids},
                )
                if dropped_pool_ids
                else 0.0
            )

            target_experts: Dict[str, ExpertSpec] = {}
            new_missing: Dict[str, str] = {}
            per_pool_plan: Dict[str, Dict[str, Any]] = {}

            for pool_id in enabled_pools_cfg:
                pool = self.pools[pool_id]
                prev_active = getattr(pool.hf_model, "active_adapter", None)
                if isinstance(prev_active, (list, tuple)):
                    prev_active = prev_active[0] if prev_active else None
                peft_cfg = getattr(pool.hf_model, "peft_config", {})
                mounted_names = set(peft_cfg.keys()) if isinstance(pool.hf_model, PeftModel) and isinstance(peft_cfg, dict) else set()
                per_pool_plan[pool_id] = {
                    "pool": pool,
                    "prev_model": pool.hf_model,
                    "prev_active": prev_active,
                    "mounted_before": mounted_names,
                    "staged": [],        # List[(expert_name, cfg, cpu_state_dict, staged_bytes, wrapped_direct)]
                    "to_remove": [],     # List[expert_name]
                    "to_replace": [],    # List[expert_name]
                    "staged_names": [],  # List[stage_name] currently mounted if any error hits mid-stage
                }

            # 1. Partition experts into unchanged, staged updates, and removals
            for expert_name, meta in new_raw.get("experts", {}).items():
                if not meta.get("enabled", True):
                    continue
                pool_id = meta.get("pool", "default")
                if pool_id not in enabled_pools_cfg:
                    continue

                adapter_rel = meta.get("adapter_path")
                adapter_dir: Optional[Path] = self._resolve_path(adapter_rel) if adapter_rel else None
                if adapter_dir is not None and not adapter_dir.exists():
                    if skip_missing_experts:
                        new_missing[expert_name] = str(adapter_dir)
                        continue
                    raise FileNotFoundError(f"LoRA adapter for '{expert_name}' not found: {adapter_dir}")

                new_digest = self._adapter_dir_digest(adapter_dir)
                spec = ExpertSpec(
                    name=expert_name,
                    pool_id=pool_id,
                    model=None,
                    verifier_type=meta.get("verifier", "python_ast_exec"),
                    default_temperature=float(meta.get("default_temperature", 0.4)),
                    fallback_expert=meta.get("fallback_expert"),
                    description=meta.get("description", ""),
                    adapter_name=expert_name if adapter_dir is not None else None,
                    adapter_path=adapter_dir,
                    adapter_digest=new_digest,
                )
                target_experts[expert_name] = spec

                plan = per_pool_plan[pool_id]
                old_spec = self.experts.get(expert_name)
                same_path = old_spec is not None and old_spec.pool_id == pool_id and old_spec.adapter_path == adapter_dir
                same_digest = old_spec is not None and old_spec.adapter_digest == new_digest
                adapter_mounted = adapter_dir is None or (expert_name in plan["mounted_before"])
                if not (same_path and same_digest and adapter_mounted):
                    if adapter_dir is not None:
                        if expert_name in plan["mounted_before"]:
                            plan["to_replace"].append(expert_name)
                        plan["staged"].append((expert_name, spec))

            for old_name, old_spec in self.experts.items():
                if old_spec.pool_id not in enabled_pools_cfg:
                    continue
                plan = per_pool_plan[old_spec.pool_id]
                if old_name not in plan["mounted_before"]:
                    continue
                new_spec = target_experts.get(old_name)
                if new_spec is None or new_spec.adapter_path is None:
                    plan["to_remove"].append(old_name)

            # 2. Stage changed/new adapters in isolation and verify VRAM budget before mutating live adapters
            staged_payloads: Dict[str, List[Tuple[str, Any, Dict[str, torch.Tensor], bool]]] = {
                pid: [] for pid in enabled_pools_cfg
            }
            total_staged_bytes = 0
            total_freed_bytes = 0

            def _cleanup_staging_failure() -> None:
                for plan in per_pool_plan.values():
                    pool = plan["pool"]
                    if pool.hf_model is not plan["prev_model"]:
                        pool.hf_model = plan["prev_model"]
                    elif isinstance(pool.hf_model, PeftModel):
                        for sname in list(plan["staged_names"]):
                            if sname in getattr(pool.hf_model, "peft_config", {}):
                                try:
                                    pool.hf_model.delete_adapter(sname)
                                except Exception:
                                    pass
                    self._restore_valid_active_adapter(pool.hf_model, plan["prev_active"])
                    self._invalidate_fast_adapter_cache(pool.hf_model)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            try:
                for pool_id, plan in per_pool_plan.items():
                    pool = plan["pool"]
                    for old_name in plan["to_replace"] + plan["to_remove"]:
                        total_freed_bytes += self._compute_adapter_bytes(pool.hf_model, old_name)

                    for expert_name, spec in plan["staged"]:
                        assert spec.adapter_path is not None
                        if not isinstance(pool.hf_model, PeftModel):
                            pool.hf_model = PeftModel.from_pretrained(
                                pool.hf_model, str(spec.adapter_path), adapter_name=expert_name
                            )
                            pool.hf_model.eval()
                            self._maybe_cast_adapter_dtype(pool.hf_model, pool.adapter_dtype)
                            self._invalidate_fast_adapter_cache(pool.hf_model)
                            sbytes = self._compute_adapter_bytes(pool.hf_model, expert_name)
                            total_staged_bytes += sbytes
                            staged_payloads[pool_id].append((expert_name, None, {}, True))
                        else:
                            stage_name = f"__ncm_stage_{expert_name}"
                            if stage_name in getattr(pool.hf_model, "peft_config", {}):
                                pool.hf_model.delete_adapter(stage_name)
                            plan["staged_names"].append(stage_name)
                            pool.hf_model.load_adapter(str(spec.adapter_path), adapter_name=stage_name)
                            self._maybe_cast_adapter_dtype(pool.hf_model, pool.adapter_dtype)
                            sbytes = self._compute_adapter_bytes(pool.hf_model, stage_name)
                            scfg = copy.deepcopy(pool.hf_model.peft_config[stage_name])
                            sstate = {
                                k: v.detach().cpu().clone()
                                for k, v in get_peft_model_state_dict(pool.hf_model, adapter_name=stage_name).items()
                            }
                            pool.hf_model.delete_adapter(stage_name)
                            plan["staged_names"].remove(stage_name)
                            total_staged_bytes += sbytes
                            staged_payloads[pool_id].append((expert_name, scfg, sstate, False))

                projected_gb = max(
                    0.0,
                    pre_stage_gb - dropped_gb + (total_staged_bytes - total_freed_bytes) / (1024 ** 3),
                )
                if projected_gb > max_vram_gb:
                    raise CheckpointParityError(
                        f"Loaded NCM roster exceeds memory budget: {projected_gb:.3f} GB > {max_vram_gb:.3f} GB"
                    )
            except Exception:
                _cleanup_staging_failure()
                raise

            # 3. Commit adapter diffs in place with CPU backups for atomic rollback on swap failure
            backups: Dict[str, List[Tuple[str, Any, Dict[str, torch.Tensor]]]] = {
                pid: [] for pid in enabled_pools_cfg
            }
            added_names: Dict[str, List[str]] = {pid: [] for pid in enabled_pools_cfg}
            try:
                for pool_id, plan in per_pool_plan.items():
                    pool = plan["pool"]
                    if isinstance(pool.hf_model, PeftModel) and (plan["to_remove"] or plan["to_replace"] or staged_payloads[pool_id]):
                        for old_name in plan["to_remove"] + plan["to_replace"]:
                            if old_name in getattr(pool.hf_model, "peft_config", {}):
                                prev_cfg = copy.deepcopy(pool.hf_model.peft_config[old_name])
                                prev_sd = {
                                    k: v.detach().cpu().clone()
                                    for k, v in get_peft_model_state_dict(pool.hf_model, adapter_name=old_name).items()
                                }
                                backups[pool_id].append((old_name, prev_cfg, prev_sd))
                                pool.hf_model.delete_adapter(old_name)

                        for expert_name, scfg, sstate, wrapped_direct in staged_payloads[pool_id]:
                            if wrapped_direct:
                                continue
                            pool.hf_model.add_adapter(expert_name, scfg)
                            set_peft_model_state_dict(pool.hf_model, sstate, adapter_name=expert_name)
                            added_names[pool_id].append(expert_name)

                        if staged_payloads[pool_id]:
                            self._maybe_cast_adapter_dtype(pool.hf_model, pool.adapter_dtype)

                    pool.description = enabled_pools_cfg[pool_id].get("description", "")
                    preferred = plan["prev_active"] if (plan["prev_active"] in target_experts and target_experts[plan["prev_active"]].pool_id == pool_id) else None
                    self._restore_valid_active_adapter(pool.hf_model, preferred)
                    self._invalidate_fast_adapter_cache(pool.hf_model)
            except Exception:
                for pool_id, plan in per_pool_plan.items():
                    pool = plan["pool"]
                    if pool.hf_model is not plan["prev_model"]:
                        pool.hf_model = plan["prev_model"]
                    elif isinstance(pool.hf_model, PeftModel):
                        for name in added_names[pool_id]:
                            if name in getattr(pool.hf_model, "peft_config", {}):
                                try:
                                    pool.hf_model.delete_adapter(name)
                                except Exception:
                                    pass
                        for name, bcfg, bsd in backups[pool_id]:
                            try:
                                if name in getattr(pool.hf_model, "peft_config", {}):
                                    pool.hf_model.delete_adapter(name)
                                pool.hf_model.add_adapter(name, bcfg)
                                set_peft_model_state_dict(pool.hf_model, bsd, adapter_name=name)
                                self._maybe_cast_adapter_dtype(pool.hf_model, pool.adapter_dtype)
                            except Exception:
                                pass
                    self._restore_valid_active_adapter(pool.hf_model, plan["prev_active"])
                    self._invalidate_fast_adapter_cache(pool.hf_model)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise

            self.raw_registry = new_raw
            self.entropy_threshold = new_entropy_threshold
            self.pools = {pid: self.pools[pid] for pid in enabled_pools_cfg}
            self.experts = target_experts
            self.missing_experts = new_missing
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def load_all(self, skip_missing_experts: bool = False) -> None:
        """Atomically reloads pools and experts; preserves last known-good state if any stage fails."""
        with self._reload_lock:
            with open(self.registry_path, "r", encoding="utf-8") as f:
                new_raw = json.load(f)
            new_entropy_threshold = float(new_raw.get("entropy_branch_threshold", 3.2))

            new_pools: Dict[str, LatentPoolSpec] = {}
            new_experts: Dict[str, ExpertSpec] = {}
            new_missing: Dict[str, str] = {}

            # Pre-validate enabled hf_lora paths so missing adapters fail fast without disturbing live VRAM
            if "pools" in new_raw:
                enabled_pools_cfg = {pid: cfg for pid, cfg in new_raw["pools"].items() if cfg.get("enabled", True)}
            else:
                enabled_pools_cfg = {"default": new_raw}

            for expert_name, meta in new_raw.get("experts", {}).items():
                if not meta.get("enabled", True):
                    continue
                pool_id = meta.get("pool", "default")
                if pool_id not in enabled_pools_cfg:
                    continue
                if enabled_pools_cfg[pool_id].get("backend", "ncm_vq") == "hf_lora":
                    adapter_rel = meta.get("adapter_path")
                    if adapter_rel:
                        adapter_dir = self._resolve_path(adapter_rel)
                        if not adapter_dir.exists() and not skip_missing_experts:
                            raise FileNotFoundError(
                                f"LoRA adapter for '{expert_name}' not found: {adapter_dir}"
                            )

            if self._can_reload_hf_lora_in_place(enabled_pools_cfg):
                self._reload_hf_lora_pools_in_place(
                    new_raw,
                    enabled_pools_cfg,
                    skip_missing_experts=skip_missing_experts,
                )
                return

            try:
                # 1. Stage enabled latent pools
                for pool_id, pool_cfg in enabled_pools_cfg.items():
                    new_pools[pool_id] = self._load_pool(pool_id, pool_cfg)

                # 2. Stage Stage 2 specialists belonging to enabled pools
                for expert_name, meta in new_raw.get("experts", {}).items():
                    if not meta.get("enabled", True):
                        continue
                    pool_id = meta.get("pool", "default")
                    if pool_id not in new_pools:
                        continue

                    pool = new_pools[pool_id]
                    if pool.backend == "hf_lora":
                        adapter_rel = meta.get("adapter_path")
                        adapter_name: Optional[str] = None
                        adapter_dir: Optional[Path] = None
                        if adapter_rel:
                            adapter_dir = self._resolve_path(adapter_rel)
                            if adapter_dir.exists():
                                from peft import PeftModel
                                if isinstance(pool.hf_model, PeftModel):
                                    pool.hf_model.load_adapter(str(adapter_dir), adapter_name=expert_name)
                                else:
                                    pool.hf_model = PeftModel.from_pretrained(
                                        pool.hf_model, str(adapter_dir), adapter_name=expert_name
                                    )
                                    pool.hf_model.eval()
                                self._maybe_cast_adapter_dtype(pool.hf_model, pool.adapter_dtype)
                                self._invalidate_fast_adapter_cache(pool.hf_model)
                                adapter_name = expert_name
                            elif skip_missing_experts:
                                new_missing[expert_name] = str(adapter_dir)
                                continue
                            else:
                                raise FileNotFoundError(f"LoRA adapter for '{expert_name}' not found: {adapter_dir}")

                        new_experts[expert_name] = ExpertSpec(
                            name=expert_name,
                            pool_id=pool_id,
                            model=None,
                            verifier_type=meta.get("verifier", "python_ast_exec"),
                            default_temperature=float(meta.get("default_temperature", 0.4)),
                            fallback_expert=meta.get("fallback_expert"),
                            description=meta.get("description", ""),
                            adapter_name=adapter_name,
                            adapter_path=adapter_dir,
                            adapter_digest=self._adapter_dir_digest(adapter_dir),
                        )
                        continue

                    ckpt_rel = meta.get("checkpoint_path") or meta.get("checkpoint")
                    ckpt_path = self._resolve_path(ckpt_rel)
                    if not ckpt_path.exists():
                        if skip_missing_experts:
                            new_missing[expert_name] = str(ckpt_path)
                            continue
                        raise FileNotFoundError(f"Specialist '{expert_name}' checkpoint not found: {ckpt_path}")

                    ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
                    if ckpt.get("tokenizer_sha256") != pool.tokenizer_sha256:
                        raise CheckpointParityError(
                            f"Expert '{expert_name}' tokenizer_sha256 mismatch against pool '{pool_id}'."
                        )
                    if ckpt.get("vq_sha256") and ckpt.get("vq_sha256") != pool.vq_sha256:
                        raise CheckpointParityError(
                            f"Expert '{expert_name}' vq_sha256 mismatch against pool '{pool_id}' VQ-VAE."
                        )

                    gen_cfg = NCMConfig.from_dict(ckpt["config"])
                    if gen_cfg.scales != pool.vq_config.scales or gen_cfg.dim != pool.vq_config.dim:
                        raise CheckpointParityError(
                            f"Expert '{expert_name}' latent config (scales={gen_cfg.scales}, dim={gen_cfg.dim}) "
                            f"does not match pool '{pool_id}' VQ-VAE (scales={pool.vq_config.scales}, dim={pool.vq_config.dim})."
                        )

                    gen = NCMGenerator(gen_cfg).to(self.device)
                    gen.load_state_dict(ckpt["state_dict"])
                    gen.eval()

                    new_experts[expert_name] = ExpertSpec(
                        name=expert_name,
                        pool_id=pool_id,
                        model=gen,
                        verifier_type=meta.get("verifier", "python_ast_exec"),
                        default_temperature=float(meta.get("default_temperature", 0.6)),
                        fallback_expert=meta.get("fallback_expert"),
                        description=meta.get("description", ""),
                    )

                # 3. Verify staged memory footprint ceiling before committing
                max_vram_gb = float(new_raw.get("max_vram_gb", 1.5))
                used_gb = self._compute_footprint_gb(new_pools, new_experts)
                if used_gb > max_vram_gb:
                    raise CheckpointParityError(
                        f"Loaded NCM roster exceeds memory budget: {used_gb:.3f} GB > {max_vram_gb:.3f} GB"
                    )
            except Exception:
                new_experts.clear()
                new_pools.clear()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise

            # Atomic promote under existing pool locks
            with contextlib.ExitStack() as stack:
                for p in list(self.pools.values()):
                    stack.enter_context(p.lock)
                self.raw_registry = new_raw
                self.entropy_threshold = new_entropy_threshold
                self.pools = new_pools
                self.experts = new_experts
                self.missing_experts = new_missing
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def load_single_expert(self, expert_name: str, skip_missing_experts: bool = False) -> None:
        """Hot-swaps a single hf_lora expert atomically; rolls back to previous expert state on failure."""
        with self._reload_lock:
            with open(self.registry_path, "r", encoding="utf-8") as f:
                new_raw = json.load(f)
            experts_cfg = new_raw.get("experts", {})
            meta = experts_cfg.get(expert_name)

            if meta is None or not meta.get("enabled", True):
                old_spec = self.experts.get(expert_name)
                pool = self.pools.get(old_spec.pool_id) if old_spec else None
                lock_ctx = pool.lock if pool is not None else contextlib.nullcontext()
                with lock_ctx:
                    self.experts.pop(expert_name, None)
                    self.missing_experts.pop(expert_name, None)
                    self.raw_registry = new_raw
                    if old_spec is not None and old_spec.adapter_name and pool and pool.hf_model is not None:
                        if hasattr(pool.hf_model, "delete_adapter") and old_spec.adapter_name in getattr(pool.hf_model, "peft_config", {}):
                            pool.hf_model.delete_adapter(old_spec.adapter_name)
                            self._invalidate_fast_adapter_cache(pool.hf_model)
                            gc.collect()
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                return

            pool_id = meta.get("pool", "default")
            pool = self.pools.get(pool_id)
            if pool is None or pool.backend != "hf_lora" or pool.hf_model is None:
                self.load_all(skip_missing_experts=skip_missing_experts)
                return

            from peft import PeftModel, get_peft_model_state_dict, set_peft_model_state_dict

            with pool.lock:
                adapter_rel = meta.get("adapter_path")
                adapter_dir: Optional[Path] = self._resolve_path(adapter_rel) if adapter_rel else None
                if adapter_dir is not None and not adapter_dir.exists():
                    if not skip_missing_experts:
                        raise FileNotFoundError(f"LoRA adapter for '{expert_name}' not found: {adapter_dir}")
                    prev_spec = self.experts.pop(expert_name, None)
                    self.missing_experts[expert_name] = str(adapter_dir)
                    self.raw_registry = new_raw
                    if prev_spec and prev_spec.adapter_name and hasattr(pool.hf_model, "delete_adapter"):
                        if prev_spec.adapter_name in getattr(pool.hf_model, "peft_config", {}):
                            pool.hf_model.delete_adapter(prev_spec.adapter_name)
                            self._restore_valid_active_adapter(pool.hf_model)
                            self._invalidate_fast_adapter_cache(pool.hf_model)
                    return

                prev_spec = self.experts.get(expert_name)
                prev_raw = self.raw_registry
                prev_missing = dict(self.missing_experts)
                prev_model = pool.hf_model
                prev_active = getattr(pool.hf_model, "active_adapter", None)
                if isinstance(prev_active, (list, tuple)):
                    prev_active = prev_active[0] if prev_active else None
                had_prev_adapter = isinstance(pool.hf_model, PeftModel) and expert_name in getattr(pool.hf_model, "peft_config", {})
                stage_name = f"__ncm_stage_{expert_name}"

                new_spec = ExpertSpec(
                    name=expert_name,
                    pool_id=pool_id,
                    model=None,
                    verifier_type=meta.get("verifier", "python_ast_exec"),
                    default_temperature=float(meta.get("default_temperature", 0.4)),
                    fallback_expert=meta.get("fallback_expert"),
                    description=meta.get("description", ""),
                    adapter_name=expert_name if adapter_dir is not None else None,
                    adapter_path=adapter_dir,
                    adapter_digest=self._adapter_dir_digest(adapter_dir),
                )
                candidate_experts = dict(self.experts)
                candidate_experts[expert_name] = new_spec
                max_vram_gb = float(new_raw.get("max_vram_gb", 1.5))

                if adapter_dir is not None and isinstance(pool.hf_model, PeftModel):
                    # Stage candidate in isolation BEFORE mutating the live adapter so corrupt same-path disk replacements leave live weights intact.
                    if stage_name in getattr(pool.hf_model, "peft_config", {}):
                        pool.hf_model.delete_adapter(stage_name)
                    try:
                        pool.hf_model.load_adapter(str(adapter_dir), adapter_name=stage_name)
                        self._maybe_cast_adapter_dtype(pool.hf_model, pool.adapter_dtype)
                        staged_gb = self._compute_footprint_gb(self.pools, candidate_experts)
                        old_gb = (
                            self._compute_adapter_bytes(pool.hf_model, expert_name) / (1024 ** 3)
                            if had_prev_adapter
                            else 0.0
                        )
                        projected_gb = max(0.0, staged_gb - old_gb)
                        if projected_gb > max_vram_gb:
                            raise CheckpointParityError(
                                f"Loaded NCM roster exceeds memory budget: {projected_gb:.3f} GB > {max_vram_gb:.3f} GB"
                            )
                        staged_cfg = copy.deepcopy(pool.hf_model.peft_config[stage_name])
                        staged_state = {
                            k: v.detach().cpu().clone()
                            for k, v in get_peft_model_state_dict(pool.hf_model, adapter_name=stage_name).items()
                        }
                    except Exception:
                        try:
                            if stage_name in getattr(pool.hf_model, "peft_config", {}):
                                pool.hf_model.delete_adapter(stage_name)
                        except Exception:
                            pass
                        self._restore_valid_active_adapter(pool.hf_model, prev_active)
                        self._invalidate_fast_adapter_cache(pool.hf_model)
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        raise

                    prev_cfg = copy.deepcopy(pool.hf_model.peft_config[expert_name]) if had_prev_adapter else None
                    prev_state = (
                        {
                            k: v.detach().cpu().clone()
                            for k, v in get_peft_model_state_dict(pool.hf_model, adapter_name=expert_name).items()
                        }
                        if had_prev_adapter
                        else None
                    )

                    try:
                        pool.hf_model.delete_adapter(stage_name)
                        if had_prev_adapter:
                            pool.hf_model.delete_adapter(expert_name)
                            self._invalidate_fast_adapter_cache(pool.hf_model)
                            gc.collect()
                        pool.hf_model.add_adapter(expert_name, staged_cfg)
                        set_peft_model_state_dict(pool.hf_model, staged_state, adapter_name=expert_name)
                        self._maybe_cast_adapter_dtype(pool.hf_model, pool.adapter_dtype)
                        self._restore_valid_active_adapter(pool.hf_model, prev_active or expert_name)
                        self._invalidate_fast_adapter_cache(pool.hf_model)

                        self.experts[expert_name] = new_spec
                        self.missing_experts.pop(expert_name, None)
                        self.raw_registry = new_raw
                    except Exception:
                        try:
                            if expert_name in getattr(pool.hf_model, "peft_config", {}):
                                pool.hf_model.delete_adapter(expert_name)
                            if had_prev_adapter and prev_cfg is not None and prev_state is not None:
                                pool.hf_model.add_adapter(expert_name, prev_cfg)
                                set_peft_model_state_dict(pool.hf_model, prev_state, adapter_name=expert_name)
                                self._maybe_cast_adapter_dtype(pool.hf_model, pool.adapter_dtype)
                        except Exception:
                            pass
                        self._restore_valid_active_adapter(pool.hf_model, prev_active)
                        self._invalidate_fast_adapter_cache(pool.hf_model)
                        if prev_spec is not None:
                            self.experts[expert_name] = prev_spec
                        else:
                            self.experts.pop(expert_name, None)
                        self.raw_registry = prev_raw
                        self.missing_experts = prev_missing
                        raise
                    return

                # Base model not yet wrapped in PeftModel, or adapter_dir is None
                try:
                    if adapter_dir is not None:
                        pool.hf_model = PeftModel.from_pretrained(
                            pool.hf_model, str(adapter_dir), adapter_name=expert_name
                        )
                        pool.hf_model.eval()
                        self._maybe_cast_adapter_dtype(pool.hf_model, pool.adapter_dtype)
                        self._invalidate_fast_adapter_cache(pool.hf_model)

                    used_gb = self._compute_footprint_gb(self.pools, candidate_experts)
                    if used_gb > max_vram_gb:
                        raise CheckpointParityError(
                            f"Loaded NCM roster exceeds memory budget: {used_gb:.3f} GB > {max_vram_gb:.3f} GB"
                        )
                    self.experts[expert_name] = new_spec
                    self.missing_experts.pop(expert_name, None)
                    self.raw_registry = new_raw
                except Exception:
                    pool.hf_model = prev_model
                    self._invalidate_fast_adapter_cache(pool.hf_model)
                    if prev_spec is not None:
                        self.experts[expert_name] = prev_spec
                    else:
                        self.experts.pop(expert_name, None)
                    self.raw_registry = prev_raw
                    self.missing_experts = prev_missing
                    raise

    def canonical_registry_sha256(self) -> Optional[str]:
        """Returns the LF-normalized SHA-256 of the active registry file, if present."""
        if not self.registry_path.exists():
            return None
        normalized = self.registry_path.read_bytes().replace(b"\r\n", b"\n")
        return hashlib.sha256(normalized).hexdigest()

    def reload_from_path(
        self, new_registry_path: str, skip_missing_experts: bool = False
    ) -> Dict[str, Any]:
        """Atomically loads a staged or rollback registry manifest path; restores previous state on error."""
        with self._reload_lock:
            target = Path(new_registry_path).resolve()
            if not target.exists():
                raise FileNotFoundError(f"Registry path not found: {target}")
            with open(target, "r", encoding="utf-8") as f:
                json.load(f)

            prev_registry_path = self.registry_path
            prev_root_dir = self.root_dir
            prev_package_root = self.package_root
            prev_raw = self.raw_registry
            try:
                self.registry_path = target
                self.root_dir = target.parent
                if target.parent.name == "config":
                    self.package_root = target.parent.parent
                elif (prev_package_root / "checkpoints").exists():
                    self.package_root = prev_package_root
                self.load_all(skip_missing_experts=skip_missing_experts)
            except Exception:
                self.registry_path = prev_registry_path
                self.root_dir = prev_root_dir
                self.package_root = prev_package_root
                self.raw_registry = prev_raw
                raise

            return {
                "registry_path": str(self.registry_path),
                "registry_sha256": self.canonical_registry_sha256(),
                "loaded_experts": list(self.experts.keys()),
                "memory_gib": round(self.get_memory_footprint_gb(), 4),
            }

    @staticmethod
    def _compute_footprint_gb(
        pools: Dict[str, LatentPoolSpec],
        experts: Dict[str, ExpertSpec],
    ) -> float:
        total_bytes = 0
        models = (
            [p.vq_model for p in pools.values()]
            + [p.hf_model for p in pools.values()]
            + [e.model for e in experts.values()]
        )
        for m in models:
            if m is None:
                continue
            for p in m.parameters():
                total_bytes += p.nelement() * p.element_size()
                qs = getattr(p, "quant_state", None)
                if qs is not None:
                    for attr in ("absmax", "code", "offset"):
                        qt = getattr(qs, attr, None)
                        if torch.is_tensor(qt):
                            total_bytes += qt.nelement() * qt.element_size()
                    st2 = getattr(qs, "state2", None)
                    if st2 is not None:
                        for attr in ("absmax", "code"):
                            qt2 = getattr(st2, attr, None)
                            if torch.is_tensor(qt2):
                                total_bytes += qt2.nelement() * qt2.element_size()
            for b in m.buffers():
                total_bytes += b.nelement() * b.element_size()
        return total_bytes / (1024 ** 3)

    def get_memory_footprint_gb(self) -> float:
        return self._compute_footprint_gb(self.pools, self.experts)

    def get_expert(self, expert_name: str) -> ExpertSpec:
        if expert_name not in self.experts:
            raise KeyError(f"Unknown NCM expert '{expert_name}'. Available: {list(self.experts.keys())}")
        return self.experts[expert_name]

    def get_pool_for_expert(self, expert_name: str) -> LatentPoolSpec:
        expert = self.get_expert(expert_name)
        return self.pools[expert.pool_id]
