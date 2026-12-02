"""
Automated Stop-Gate QA/QC Verification Suite (Phases 0-3):
Validates tokenizer special IDs, Stage 1/2 hash lock, header immutability,
and sandbox timeout/escape containment using synthetic checkpoints.
"""
import hashlib
import json
import tempfile
from dataclasses import asdict
from pathlib import Path
import torch
from tokenizers import ByteLevelBPETokenizer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.models import NCMConfig, NCMTokenizerVQVAE, NCMGenerator
from engine.loader import NCMModelRoster, sha256_file
from engine.inference import NCMInferenceEngine
from engine.verifiers import verify_python_candidate, verify_gdscript_candidate


def run_qaqc_suite():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ckpt_dir = tmp_path / "checkpoints"
        ckpt_dir.mkdir()

        # 1. Train mini tokenizer & verify Stop Gate 0
        corpus = tmp_path / "corpus.txt"
        corpus.write_text("def add(a: int, b: int) -> int:\n    return a + b\n<EOS>\n", encoding="utf-8")
        bpe = ByteLevelBPETokenizer()
        bpe.train(files=[str(corpus)], vocab_size=256, min_frequency=1, special_tokens=["<MASK>", "<PAD>", "<EOS>"])
        tok_path = ckpt_dir / "tokenizer.json"
        bpe.save(str(tok_path))
        tok_hash = sha256_file(tok_path)

        # 2. Save synthetic Stage 1 & Stage 2 checkpoints & verify Stop Gate 1
        cfg = NCMConfig(seq_len=64, vocab_size=256, scales=(2, 4, 8, 16, 32, 64), dim=64, codebook_size=64, vq_layers=2, gen_layers=2, nhead=4)
        vq = NCMTokenizerVQVAE(cfg)
        vq_path = ckpt_dir / "vq_shared_py.pt"
        torch.save({"config": asdict(cfg), "tokenizer_sha256": tok_hash, "state_dict": vq.state_dict()}, vq_path)
        vq_hash = sha256_file(vq_path)

        gen = NCMGenerator(cfg)
        gen_path = ckpt_dir / "ncm_py_core.pt"
        torch.save({"config": asdict(cfg), "tokenizer_sha256": tok_hash, "vq_sha256": vq_hash, "state_dict": gen.state_dict()}, gen_path)

        reg_path = tmp_path / "registry.json"
        reg_path.write_text(json.dumps({
            "tokenizer_path": "checkpoints/tokenizer.json",
            "shared_vq_path": "checkpoints/vq_shared_py.pt",
            "experts": {"core": {"checkpoint": "checkpoints/ncm_py_core.pt", "verifier": "python_ast_exec"}}
        }), encoding="utf-8")

        roster = NCMModelRoster(str(reg_path), device="cpu")
        engine = NCMInferenceEngine(roster)

        # 3. Stop Gate 2: Header Immutability Check
        header = "def add(a: int, b: int) -> int:"
        cond = engine.pack_header_condition(header, num_candidates=2)
        out = engine.synthesize("core", cond, temperature=0.6)
        assert out["code"].startswith(header), f"Header mutated: {out['code']}"

        # 4. Stop Gate 2: Sandbox Timeout & Forbidden Import Containment
        loop_res = verify_python_candidate("def hang():\n    while True: pass", ["hang()"], timeout_sec=0.5)
        assert not loop_res["tests_passed"] and "TimeoutError" in loop_res["error"]

        sec_res = verify_python_candidate("import os\ndef bad(): os.system('echo hi')")
        assert not sec_res["ast_valid"] and "Forbidden" in sec_res["error"]

        gd_res = verify_gdscript_candidate("func move(delta: float) -> void:\n    yield(get_tree(), 'idle_frame')")
        assert not gd_res["ast_valid"] and "Legacy" in gd_res["error"]

        print("ALL QA/QC STOP GATES (0, 1, 2) PASSED SUCCESSFULLY.")


if __name__ == "__main__":
    run_qaqc_suite()
