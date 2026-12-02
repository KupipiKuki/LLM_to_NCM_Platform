import hashlib
import json
from pathlib import Path
from typing import Dict, Any
import torch
from tokenizers import Tokenizer
from .models import NCMConfig, NCMTokenizerVQVAE, NCMGenerator


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class NCMModelRoster:
    """
    Phase 1 Registry Loader:
    - Enforces <MASK>==0, <PAD>==1, <EOS>==2 special token IDs.
    - Enforces SHA-256 hash lock between tokenizer, Stage 1 VQ-VAE, and Stage 2 specialists.
    - Holds shared Stage 1 VQ-VAE and active Stage 2 specialists resident on device.
    """
    def __init__(self, registry_path: str, device: str = "cuda"):
        self.reg_path = Path(registry_path).resolve()
        self.root_dir = self.reg_path.parent
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"

        with open(self.reg_path, "r", encoding="utf-8") as f:
            self.registry = json.load(f)

        tok_path = self.root_dir / self.registry["tokenizer_path"]
        self.tokenizer = Tokenizer.from_file(str(tok_path))
        self.tok_sha256 = sha256_file(tok_path)
        self._audit_special_tokens()

        vq_path = self.root_dir / self.registry["shared_vq_path"]
        vq_ckpt = torch.load(vq_path, map_location=self.device, weights_only=True)
        self._verify_checkpoint_hash(vq_ckpt, expected_tok_hash=self.tok_sha256, label="shared_vq")
        self.vq_sha256 = sha256_file(vq_path)

        self.cfg = NCMConfig(**vq_ckpt["config"])
        self.vq = NCMTokenizerVQVAE(self.cfg).to(self.device)
        self.vq.load_state_dict(vq_ckpt["state_dict"])
        self.vq.eval()

        self.experts: Dict[str, NCMGenerator] = {}
        self.expert_meta: Dict[str, Dict[str, Any]] = {}
        for name, meta in self.registry["experts"].items():
            ckpt_file = self.root_dir / meta["checkpoint"]
            if ckpt_file.exists():
                self.load_expert(name, ckpt_file, meta)

    def _audit_special_tokens(self):
        assert self.tokenizer.token_to_id("<MASK>") == 0, "STOP GATE 0/1 FAIL: <MASK> must be ID 0"
        assert self.tokenizer.token_to_id("<PAD>") == 1, "STOP GATE 0/1 FAIL: <PAD> must be ID 1"
        assert self.tokenizer.token_to_id("<EOS>") == 2, "STOP GATE 0/1 FAIL: <EOS> must be ID 2"

    def _verify_checkpoint_hash(self, ckpt: dict, expected_tok_hash: str, label: str):
        if ckpt.get("tokenizer_sha256") != expected_tok_hash:
            raise ValueError(f"STOP GATE 1 FAIL [{label}]: tokenizer SHA-256 mismatch.")
        if "vq_sha256" in ckpt and ckpt["vq_sha256"] != self.vq_sha256:
            raise ValueError(f"STOP GATE 1 FAIL [{label}]: Stage 1 VQ-VAE SHA-256 mismatch.")

    def load_expert(self, name: str, ckpt_path: Path, meta: Dict[str, Any]):
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        self._verify_checkpoint_hash(ckpt, expected_tok_hash=self.tok_sha256, label=name)
        exp_cfg = NCMConfig(**ckpt["config"])
        assert exp_cfg.scales == self.cfg.scales, f"Scale mismatch for expert {name}"

        gen = NCMGenerator(exp_cfg).to(self.device)
        gen.load_state_dict(ckpt["state_dict"])
        gen.eval()
        self.experts[name] = gen
        self.expert_meta[name] = meta
