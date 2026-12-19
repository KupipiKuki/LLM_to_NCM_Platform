"""Backbone-agnostic HuggingFace model & tokenizer loading helpers for NCM specialists.

Supports standard causal LMs (Qwen2.5, OLMo-2, gpt-oss) as well as multimodal-wrapped
text backbones (Gemma 4 E2B IT, Ministral 3 3B Instruct BF16) with pinned revisions,
4-bit/8-bit BitsAndBytes quantization, and text-only LoRA module discovery.
"""

from __future__ import annotations

import contextlib
import json
import os
import struct
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

_SAFETENSORS_DTYPE_MAP = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


class _NoMmapSlice:
    def __init__(self, reader: "_NoMmapSafeOpen", key: str) -> None:
        self._reader = reader
        self._key = key
        self._info = reader._header[key]

    def get_shape(self) -> List[int]:
        return list(self._info["shape"])

    def get_dtype(self) -> str:
        return str(self._info["dtype"])

    def __getitem__(self, idx: Any) -> torch.Tensor:
        return self._reader.get_tensor(self._key)[idx]


class _NoMmapSafeOpen:
    """Streaming non-mmap safetensors reader preventing Windows working-set RSS spikes."""

    def __init__(self, filename: Any, framework: str = "pt", device: str = "cpu", **kwargs: Any) -> None:
        self._path = str(filename)
        self._device = device
        self._fp = open(self._path, "rb")
        hdr_len = struct.unpack("<Q", self._fp.read(8))[0]
        self._data_offset = 8 + hdr_len
        raw_hdr = json.loads(self._fp.read(hdr_len).decode("utf-8"))
        self._metadata = raw_hdr.pop("__metadata__", None)
        self._header = raw_hdr
        self._lock = threading.Lock()

    def __enter__(self) -> "_NoMmapSafeOpen":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._fp and not self._fp.closed:
            self._fp.close()

    def keys(self) -> List[str]:
        return list(self._header.keys())

    def metadata(self) -> Optional[Dict[str, str]]:
        return self._metadata

    def get_slice(self, key: str) -> _NoMmapSlice:
        return _NoMmapSlice(self, key)

    def get_tensor(self, key: str) -> torch.Tensor:
        info = self._header[key]
        start, end = info["data_offsets"]
        nbytes = end - start
        dtype = _SAFETENSORS_DTYPE_MAP[info["dtype"]]
        shape = info["shape"]
        if nbytes == 0:
            t = torch.empty(shape, dtype=dtype)
        else:
            buf = bytearray(nbytes)
            with self._lock:
                self._fp.seek(self._data_offset + start)
                mv = memoryview(buf)
                got = 0
                while got < nbytes:
                    r = self._fp.readinto(mv[got:])
                    if not r:
                        break
                    got += r
            if got != nbytes:
                raise EOFError(
                    f"Truncated tensor read for {key!r} in {self._path}: expected {nbytes} bytes, got {got}"
                )
            t = torch.frombuffer(buf, dtype=dtype).reshape(shape)
        if str(self._device) != "cpu":
            t = t.to(self._device)
        return t


_STREAMING_LOAD_LOCK = threading.RLock()


@contextlib.contextmanager
def _streaming_safetensors_load_if_needed(quant_mode: str):
    """Avoid Windows mmap RSS spikes during quantized HF backbone loads (serialized via RLock)."""
    use_streaming = (
        os.name == "nt"
        and quant_mode in ("4bit", "8bit")
        and os.environ.get("NCM_DISABLE_SAFETENSORS_MMAP", "1").strip() != "0"
    )
    if not use_streaming:
        yield
        return
    import transformers.modeling_utils as mu

    with _STREAMING_LOAD_LOCK:
        orig_safe_open = getattr(mu, "safe_open", None)
        orig_async = os.environ.get("HF_DEACTIVATE_ASYNC_LOAD")
        if orig_safe_open is None:
            yield
            return
        os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
        mu.safe_open = _NoMmapSafeOpen
        try:
            yield
        finally:
            mu.safe_open = orig_safe_open
            if orig_async is None:
                os.environ.pop("HF_DEACTIVATE_ASYNC_LOAD", None)
            else:
                os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = orig_async

DEFAULT_LORA_TARGETS: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def get_text_hidden_size(config: Any, default: int = 896) -> int:
    """Return text hidden_size from either flat CausalLM config or nested text_config."""
    if hasattr(config, "hidden_size") and isinstance(config.hidden_size, int):
        return int(config.hidden_size)
    text_cfg = getattr(config, "text_config", None)
    if text_cfg is not None and hasattr(text_cfg, "hidden_size") and isinstance(text_cfg.hidden_size, int):
        return int(text_cfg.hidden_size)
    return default


def resolve_hf_model_class(config: Any):
    """Choose AutoModelForCausalLM when supported, else AutoModelForImageTextToText."""
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    if type(config) in AutoModelForCausalLM._model_mapping:
        return AutoModelForCausalLM
    if type(config) in AutoModelForImageTextToText._model_mapping:
        return AutoModelForImageTextToText
    return AutoModelForCausalLM


def load_hf_tokenizer(
    model_ref: str,
    *,
    revision: Optional[str] = None,
    padding_side: str = "left",
    local_files_only: bool = False,
    fix_mistral_regex: bool = False,
):
    from transformers import AutoTokenizer

    kwargs: Dict[str, Any] = {"trust_remote_code": False}
    if revision:
        kwargs["revision"] = revision
    if local_files_only:
        kwargs["local_files_only"] = True
    if fix_mistral_regex:
        kwargs["fix_mistral_regex"] = True
    try:
        tok = AutoTokenizer.from_pretrained(model_ref, **kwargs)
    except TypeError:
        kwargs.pop("fix_mistral_regex", None)
        tok = AutoTokenizer.from_pretrained(model_ref, **kwargs)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = padding_side
    return tok


def load_hf_backbone(
    model_ref: str,
    *,
    device: str = "cuda",
    quantization: str = "none",
    revision: Optional[str] = None,
    local_files_only: bool = False,
    attn_implementation: Optional[str] = "sdpa",
):
    """Load an HF backbone (CausalLM or ImageTextToText) with optional 4bit/8bit quantization."""
    from transformers import AutoConfig

    cfg_kwargs: Dict[str, Any] = {"trust_remote_code": False}
    if revision:
        cfg_kwargs["revision"] = revision
    if local_files_only:
        cfg_kwargs["local_files_only"] = True
    config = AutoConfig.from_pretrained(model_ref, **cfg_kwargs)
    model_cls = resolve_hf_model_class(config)

    use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.startswith("cuda") else torch.float32)
    quant_mode = str(quantization or "none").strip().lower()

    # Respect native checkpoint quantization (e.g., gpt-oss MXFP4) when quantization == 'native' or 'none'
    native_quant = getattr(config, "quantization_config", None)
    load_kwargs: Dict[str, Any] = {"trust_remote_code": False}
    if revision:
        load_kwargs["revision"] = revision
    if local_files_only:
        load_kwargs["local_files_only"] = True
    try:
        from transformers import PreTrainedModel

        if hasattr(PreTrainedModel, "set_use_kernels"):
            load_kwargs["use_kernels"] = False
    except Exception:
        pass

    if quant_mode in ("4bit", "8bit"):
        from transformers import BitsAndBytesConfig

        if quant_mode == "4bit":
            # Avoid quantizing vision/audio towers if multimodal; keep lm_head unquantized
            skip_modules = ["lm_head", "vision_tower", "audio_tower", "multi_modal_projector", "embed_vision", "embed_audio"]
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
                llm_int8_skip_modules=skip_modules,
            )
        else:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        load_kwargs["device_map"] = {"": device}
    elif native_quant is not None and quant_mode in ("native", "auto"):
        load_kwargs["device_map"] = "auto"
    else:
        load_kwargs["dtype"] = dtype

    with _streaming_safetensors_load_if_needed(quant_mode):
        if attn_implementation:
            try:
                model = model_cls.from_pretrained(model_ref, attn_implementation=attn_implementation, **load_kwargs)
            except (TypeError, ValueError):
                model = model_cls.from_pretrained(model_ref, **load_kwargs)
        else:
            model = model_cls.from_pretrained(model_ref, **load_kwargs)

    if quant_mode not in ("4bit", "8bit", "native", "auto") and not getattr(model, "hf_device_map", None):
        model.to(device)

    return model, config, model_cls.__name__


def discover_text_lora_targets(
    model: Any,
    preferred: Sequence[str] = DEFAULT_LORA_TARGETS,
) -> List[str]:
    """Return LoRA target module suffixes present in the text decoder (excluding vision/audio towers)."""
    found: set[str] = set()
    excluded_prefixes = ("vision_tower", "audio_tower", "multi_modal_projector", "embed_vision", "embed_audio")
    for name, mod in model.named_modules():
        parts = name.split(".")
        if any(p in excluded_prefixes for p in parts):
            continue
        leaf = parts[-1]
        if leaf in preferred:
            found.add(leaf)
    return [t for t in preferred if t in found]


def resolve_lora_target_regex_or_list(model: Any, preferred: Sequence[str] = DEFAULT_LORA_TARGETS):
    """If model has vision/audio towers, return a regex targeting only language_model/text decoder projections."""
    has_non_text = any(
        any(p in ("vision_tower", "audio_tower", "multi_modal_projector") for p in name.split("."))
        for name, _ in model.named_modules()
    )
    leaves = discover_text_lora_targets(model, preferred=preferred)
    if not has_non_text:
        return leaves
    # Restrict LoRA strictly to language_model / model.layers projections
    leaf_pat = "|".join(leaves)
    return rf".*(?:language_model|text_model).*\.({leaf_pat})$"
