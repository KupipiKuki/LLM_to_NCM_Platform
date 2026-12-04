import gc
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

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
        self.entropy_threshold: float = float(self.raw_registry.get("entropy_branch_threshold", 3.2))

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
        local_cand = self._resolve_path(base_id)
        model_ref = str(local_cand) if local_cand.exists() else base_id

        hf_tok = AutoTokenizer.from_pretrained(model_ref, trust_remote_code=False)
        if hf_tok.pad_token_id is None:
            hf_tok.pad_token = hf_tok.eos_token
        hf_tok.padding_side = "left"

        use_bf16 = self.device.startswith("cuda") and torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if use_bf16 else (torch.float16 if self.device.startswith("cuda") else torch.float32)
        quant_mode = str(pool_cfg.get("quantization", "none")).strip().lower()
        load_kwargs = {"trust_remote_code": False}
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

    def load_all(self, skip_missing_experts: bool = False) -> None:
        with open(self.registry_path, "r", encoding="utf-8") as f:
            self.raw_registry = json.load(f)
        self.entropy_threshold = float(self.raw_registry.get("entropy_branch_threshold", 3.2))
        self.pools.clear()
        self.experts.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 1. Load enabled latent pools (supports both multi-pool and legacy single-pool format)
        if "pools" in self.raw_registry:
            for pool_id, pool_cfg in self.raw_registry["pools"].items():
                if not pool_cfg.get("enabled", True):
                    continue
                self.pools[pool_id] = self._load_pool(pool_id, pool_cfg)
        else:
            self.pools["default"] = self._load_pool("default", self.raw_registry)

        # 2. Load Stage 2 specialists belonging to enabled pools
        for expert_name, meta in self.raw_registry.get("experts", {}).items():
            if not meta.get("enabled", True):
                continue
            pool_id = meta.get("pool", "default")
            if pool_id not in self.pools:
                continue  # Pool is disabled

            pool = self.pools[pool_id]
            if pool.backend == "hf_lora":
                adapter_rel = meta.get("adapter_path")
                adapter_name: Optional[str] = None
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
                    elif not skip_missing_experts and meta.get("require_adapter", False):
                        raise FileNotFoundError(f"LoRA adapter for '{expert_name}' not found: {adapter_dir}")

                self.experts[expert_name] = ExpertSpec(
                    name=expert_name,
                    pool_id=pool_id,
                    model=None,
                    verifier_type=meta.get("verifier", "python_ast_exec"),
                    default_temperature=float(meta.get("default_temperature", 0.4)),
                    fallback_expert=meta.get("fallback_expert"),
                    description=meta.get("description", ""),
                    adapter_name=adapter_name,
                )
                continue

            ckpt_rel = meta.get("checkpoint_path") or meta.get("checkpoint")
            ckpt_path = self._resolve_path(ckpt_rel)
            if not ckpt_path.exists():
                if skip_missing_experts:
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

            self.experts[expert_name] = ExpertSpec(
                name=expert_name,
                pool_id=pool_id,
                model=gen,
                verifier_type=meta.get("verifier", "python_ast_exec"),
                default_temperature=float(meta.get("default_temperature", 0.6)),
                fallback_expert=meta.get("fallback_expert"),
                description=meta.get("description", ""),
            )

        # 3. Verify total memory footprint ceiling
        max_vram_gb = float(self.raw_registry.get("max_vram_gb", 1.5))
        used_gb = self.get_memory_footprint_gb()
        if used_gb > max_vram_gb:
            raise CheckpointParityError(
                f"Loaded NCM roster exceeds memory budget: {used_gb:.3f} GB > {max_vram_gb:.3f} GB"
            )

    def load_single_expert(self, expert_name: str, skip_missing_experts: bool = False) -> None:
        """Hot-swaps a single hf_lora expert from disk without reloading the shared backbone."""
        with open(self.registry_path, "r", encoding="utf-8") as f:
            self.raw_registry = json.load(f)
        experts_cfg = self.raw_registry.get("experts", {})
        meta = experts_cfg.get(expert_name)

        if meta is None or not meta.get("enabled", True):
            old_spec = self.experts.pop(expert_name, None)
            if old_spec is not None and old_spec.adapter_name:
                pool = self.pools.get(old_spec.pool_id)
                if pool and pool.hf_model is not None and hasattr(pool.hf_model, "delete_adapter"):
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

        from peft import PeftModel

        adapter_rel = meta.get("adapter_path")
        adapter_name: Optional[str] = None
        if adapter_rel:
            adapter_dir = self._resolve_path(adapter_rel)
            if adapter_dir.exists():
                if isinstance(pool.hf_model, PeftModel) and expert_name in getattr(pool.hf_model, "peft_config", {}):
                    pool.hf_model.delete_adapter(expert_name)
                    gc.collect()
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
            elif not skip_missing_experts and meta.get("require_adapter", False):
                raise FileNotFoundError(f"LoRA adapter for '{expert_name}' not found: {adapter_dir}")

        self.experts[expert_name] = ExpertSpec(
            name=expert_name,
            pool_id=pool_id,
            model=None,
            verifier_type=meta.get("verifier", "python_ast_exec"),
            default_temperature=float(meta.get("default_temperature", 0.4)),
            fallback_expert=meta.get("fallback_expert"),
            description=meta.get("description", ""),
            adapter_name=adapter_name,
        )
        max_vram_gb = float(self.raw_registry.get("max_vram_gb", 1.5))
        used_gb = self.get_memory_footprint_gb()
        if used_gb > max_vram_gb:
            raise CheckpointParityError(
                f"Loaded NCM roster exceeds memory budget: {used_gb:.3f} GB > {max_vram_gb:.3f} GB"
            )

    def get_memory_footprint_gb(self) -> float:
        total_bytes = 0
        models = (
            [p.vq_model for p in self.pools.values()]
            + [p.hf_model for p in self.pools.values()]
            + [e.model for e in self.experts.values()]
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

    def get_expert(self, expert_name: str) -> ExpertSpec:
        if expert_name not in self.experts:
            raise KeyError(f"Unknown NCM expert '{expert_name}'. Available: {list(self.experts.keys())}")
        return self.experts[expert_name]

    def get_pool_for_expert(self, expert_name: str) -> LatentPoolSpec:
        expert = self.get_expert(expert_name)
        return self.pools[expert.pool_id]
