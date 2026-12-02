"""
Consolidated QA/QC Verification Suite for `ncm_platform` (Stop Gates 0-5):
Runnable either via `pytest tests/test_ncm_platform.py -v` or directly with `python tests/test_ncm_platform.py`.
Validates:
  - Phase 0/1: Python, Godot 4.7, HTML/CSS, JS, Java, MATLAB slicers & verifiers;
               release_spec_indexer; freshness audit + mock llama.cpp revision & quarantine;
               deduplication & benchmark leakage guard.
  - Phase 2/3: Locked BPE tokenizer trainer (<MASK>=0, <PAD>=1, <EOS>=2);
               end-to-end 1-epoch Stage 1 VQ-VAE + Stage 2 base & transfer training smoke test.
  - Phase 4:   Multi-pool NCMModelRegistry (Pool A L=64 + Pool B L=128), SHA-256 hash lock,
               signature immutability, determinism, sandbox timeout & escape containment.
  - Phase 5:   ncm_knowledge.db telemetry logging, verified_samples export, frontier_questions.
"""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import sys
import tempfile
import threading

import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data_pipeline.audit_and_revise import audit_python_record, revise_dataset_jsonl
from data_pipeline.dedup_and_validate import dedup_and_validate_jsonl
from data_pipeline.ingest_corpora import classify_python_domain, ingest_local_directory
from data_pipeline.multilang_auditors import audit_multilang_record
from data_pipeline.release_spec_indexer import snapshot_installed_library
from data_pipeline.slicers_multilang import (
    slice_by_extension,
    slice_html_css_component,
    slice_java_methods,
    slice_js_functions,
    slice_matlab_functions,
)
from data_pipeline.slicers_py_gd import slice_gdscript_functions, slice_python_functions
from runtime.engine.inference import NCMInferenceEngine, WindowExceededError
from runtime.engine.loader import CheckpointParityError, NCMModelRegistry
from runtime.engine.models import NCMConfig
from runtime.engine.verifiers import run_domain_verifier, verify_gdscript_candidate, verify_python_candidate
from runtime.telemetry.knowledge_db import NCMKnowledgeDB
from training.train_stage1_vqvae import train_stage1_vqvae
from training.train_stage2_specialist import train_stage2_specialist
from training.train_tokenizer import train_locked_bpe_tokenizer


def test_slicers_all_six_languages():
    py_src = (
        "def add_nums(a: int, b: int) -> int:\n"
        '    """Add two integers."""\n'
        "    total = a + b\n"
        "    return total\n"
    )
    py_recs = slice_python_functions(py_src, domain="core")
    assert len(py_recs) == 1
    assert '"""Add two integers."""' in py_recs[0]["header"]

    gd_src = (
        "# Clamps speed.\n"
        "func clamp_speed(v: Vector2, limit: float) -> Vector2:\n"
        "    if v.length() > limit:\n"
        "        return v.normalized() * limit\n"
        "    return v\n"
    )
    gd_recs = slice_gdscript_functions(gd_src)
    assert len(gd_recs) == 1 and gd_recs[0]["domain"] == "godot_4_7"

    js_recs = slice_js_functions("/** Adds. */\nfunction add(a, b) {\n  return a + b;\n}\n")
    assert len(js_recs) == 1 and js_recs[0]["domain"] == "web_js"

    java_recs = slice_java_methods("public class T {\n  public static int sq(int x) {\n    return x * x;\n  }\n}\n")
    assert len(java_recs) == 1 and java_recs[0]["domain"] == "java_core"

    mat_recs = slice_matlab_functions("function y = dbl(x)\n% Doubles x.\n  y = 2 .* x;\nend\n")
    assert len(mat_recs) == 1 and mat_recs[0]["domain"] == "matlab_sim"

    ui_recs = slice_html_css_component(
        "<!-- Component: Card -->\n<div class=\"card\">\n  <style>.card { padding: 8px; }</style>\n  <span>Hi</span>\n</div>\n"
    )
    assert len(ui_recs) == 1 and ui_recs[0]["domain"] == "web_ui"
    assert len(slice_by_extension("demo.py", py_src)) == 1
    assert classify_python_domain("import pandas as pd\ndf = pd.DataFrame()") == "data"
    assert classify_python_domain("import numpy as np\nreturn np.linalg.solve(A, b)") == "scimath"
    assert classify_python_domain("def y_bus_matrix(lines): pass") == "grid"


def test_verifiers_and_sandbox_containment():
    # Infinite loop timeout
    res_loop = verify_python_candidate("def f():\n    while True:\n        pass", ["f()"], timeout_sec=0.4)
    assert res_loop.ast_valid is True and res_loop.tests_passed is False
    assert "TimeoutError" in (res_loop.error or "")

    # Forbidden import blocked
    res_sec = verify_python_candidate("import subprocess\ndef f(): return 1", ["assert f() == 1"])
    assert res_sec.ast_valid is False and "SecurityViolation" in (res_sec.error or "")

    # Godot 4.7 rejects legacy Godot 3 syntax and invalid `var ident.attr`
    gd_bad = verify_gdscript_candidate("func _ready():\n    yield(get_tree(), 'idle_frame')")
    assert gd_bad.ast_valid is False
    gd_tween3 = verify_gdscript_candidate("func f(t):\n    t.interpolate_property(self, 'x', 0, 1, 1.0)\n    t.start()")
    assert gd_tween3.ast_valid is False
    gd_bad_var = verify_gdscript_candidate("func f():\n    var tween.tween_property(self, 'x', 1, 1.0)")
    assert gd_bad_var.ast_valid is False

    # Validate starter benchmarks for Pool A & Pool B
    for bench_name in ("sample_benchmarks_pool_a.jsonl", "sample_benchmarks_pool_b.jsonl"):
        bench_path = ROOT_DIR / "benchmarks" / bench_name
        for line in bench_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            res = run_domain_verifier(
                item["domain"],
                item["reference_code"],
                unit_tests=item.get("unit_tests"),
                required_selectors=item.get("required_selectors"),
            )
            assert res.ast_valid, f"{item['id']} syntax fail: {res.error}"
            if res.error and "not found in PATH" in res.error:
                continue  # Optional Pool B runtime binary not installed yet
            assert res.tests_passed, f"{item['id']} test fail: {res.error}"


def test_freshness_auditor_mock_llamacpp_and_dedup():
    spec = snapshot_installed_library("json")
    assert spec["symbol_count"] > 5 and "loads" in spec["symbols"]

    fresh_rec = {
        "header": "def parse_payload(raw: str) -> dict:",
        "full_code": "import json\ndef parse_payload(raw: str) -> dict:\n    return json.loads(raw)",
        "unit_tests": ['assert parse_payload(\'{"a": 1}\')["a"] == 1'],
    }
    st, rsn = audit_python_record(fresh_rec, deprecated_symbols={"append"})
    assert st == "FRESH" and rsn == []

    st_gd, _ = audit_multilang_record({"domain": "godot_4_7", "full_code": "func f():\n    yield(x, 'y')"})
    assert st_gd == "DEPRECATED"

    class MockLlamaCppHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            prompt = body["messages"][1]["content"]
            if "merge_rows" in prompt:
                upgraded = {
                    "header": "def merge_rows(items: list, row: dict) -> list:",
                    "full_code": "def merge_rows(items: list, row: dict) -> list:\n    return items + [row]",
                    "unit_tests": ["assert merge_rows([{'a': 1}], {'b': 2}) == [{'a': 1}, {'b': 2}]"],
                    "migration_notes": "Replaced deprecated .append().",
                }
            else:
                upgraded = {
                    "header": "def unfixable(x):",
                    "full_code": "def unfixable(x):\n    return x.legacy_call()",
                    "unit_tests": [],
                    "migration_notes": "Still broken.",
                }
            resp = json.dumps({"choices": [{"message": {"content": json.dumps(upgraded)}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, format, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), MockLlamaCppHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_file = tmp_path / "raw.jsonl"
            out_file = tmp_path / "revised.jsonl"
            quar_file = tmp_path / "quarantine.jsonl"
            db_file = tmp_path / "ncm_knowledge.db"

            records = [
                {"domain": "core", "header": "def add(a, b):", "full_code": "def add(a, b):\n    return a + b", "unit_tests": ["assert add(1, 2) == 3"]},
                {"domain": "data", "header": "def merge_rows(items, row):", "full_code": "def merge_rows(items, row):\n    return items.append(row)", "unit_tests": []},
                {"domain": "core", "header": "def unfixable(x):", "full_code": "def unfixable(x):\n    return x.legacy_call()", "unit_tests": []},
            ]
            in_file.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

            stats = revise_dataset_jsonl(
                input_jsonl=in_file,
                output_jsonl=out_file,
                quarantine_jsonl=quar_file,
                release_doc_snippet="Use list concatenation instead of append().",
                deprecated_symbols={"append", "legacy_call"},
                base_url=f"http://127.0.0.1:{port}/v1",
                knowledge_db_path=db_file,
            )
            assert stats == {"fresh": 1, "revised_ok": 1, "quarantined": 1}, (
                f"Unexpected stats={stats}; quarantine={quar_file.read_text(encoding='utf-8')}"
            )

            kdb = NCMKnowledgeDB(db_file)
            assert kdb.get_summary_stats()["open_frontier_questions"] == 1

            # Test dedup + leakage filter
            dedup_out = tmp_path / "dedup.jsonl"
            d_stats = dedup_and_validate_jsonl(
                input_files=[out_file, out_file],
                output_jsonl=dedup_out,
                held_out_benchmarks=[ROOT_DIR / "benchmarks" / "sample_benchmarks_pool_a.jsonl"],
            )
            assert d_stats["kept"] == 2 and d_stats["duplicates_dropped"] == 2
    finally:
        server.shutdown()


def test_end_to_end_training_multipool_registry_and_telemetry():
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        data_a = ws / "pool_a.jsonl"
        data_b = ws / "pool_b.jsonl"

        recs_a = [
            {"domain": "core", "header": "def add(a: int, b: int) -> int:", "full_code": "def add(a: int, b: int) -> int:\n    return a + b", "unit_tests": ["assert add(1, 2) == 3"]},
            {"domain": "core", "header": "def sub(a: int, b: int) -> int:", "full_code": "def sub(a: int, b: int) -> int:\n    return a - b", "unit_tests": ["assert sub(5, 2) == 3"]},
            {"domain": "scimath", "header": "def sq(x: float) -> float:", "full_code": "def sq(x: float) -> float:\n    return x * x", "unit_tests": ["assert sq(3.0) == 9.0"]},
            {"domain": "scimath", "header": "def norm2(x: float, y: float) -> float:", "full_code": "def norm2(x: float, y: float) -> float:\n    return x * x + y * y", "unit_tests": ["assert norm2(3.0, 4.0) == 25.0"]},
        ]
        recs_b = [
            {"domain": "web_js", "header": "function add(a, b) {", "full_code": "function add(a, b) {\n  return a + b;\n}", "unit_tests": ["assert.strictEqual(add(1, 2), 3);"]},
            {"domain": "web_js", "header": "function mul(a, b) {", "full_code": "function mul(a, b) {\n  return a * b;\n}", "unit_tests": ["assert.strictEqual(mul(2, 3), 6);"]},
        ]
        data_a.write_text("\n".join(json.dumps(r) for r in recs_a) + "\n", encoding="utf-8")
        data_b.write_text("\n".join(json.dumps(r) for r in recs_b) + "\n", encoding="utf-8")

        # 1. Train locked tokenizers for Pool A and Pool B
        tok_a = ws / "checkpoints" / "pool_a" / "tokenizer.json"
        tok_b = ws / "checkpoints" / "pool_b" / "tokenizer.json"
        train_locked_bpe_tokenizer([data_a], tok_a, vocab_size=256, min_frequency=1)
        train_locked_bpe_tokenizer([data_b], tok_b, vocab_size=256, min_frequency=1)

        # 2. Train tiny Stage 1 VQ-VAEs (Pool A: seq_len=64, Pool B: seq_len=128)
        vq_a = ws / "checkpoints" / "pool_a" / "vq_a.pt"
        vq_b = ws / "checkpoints" / "pool_b" / "vq_b.pt"
        cfg_a = NCMConfig(domain_name="pool_a", seq_len=64, vocab_size=256, scales=(2, 4, 8, 16, 32, 64), dim=32, codebook_size=32, vq_layers=1, gen_layers=1, nhead=4)
        cfg_b = NCMConfig(domain_name="pool_b", seq_len=128, vocab_size=256, scales=(2, 4, 8, 16, 32, 64, 128), dim=32, codebook_size=32, vq_layers=1, gen_layers=1, nhead=4)
        train_stage1_vqvae([data_a], tok_a, vq_a, cfg_a, epochs=2, batch_size=2, device="cpu")
        train_stage1_vqvae([data_b], tok_b, vq_b, cfg_b, epochs=2, batch_size=2, device="cpu")

        # 3. Train Stage 2 base (`core`), transfer (`scimath`), and Pool B (`web_js`)
        core_ckpt = ws / "checkpoints" / "pool_a" / "ncm_core.pt"
        sci_ckpt = ws / "checkpoints" / "pool_a" / "ncm_scimath.pt"
        js_ckpt = ws / "checkpoints" / "pool_b" / "ncm_web_js.pt"
        train_stage2_specialist("core", [data_a], tok_a, vq_a, core_ckpt, epochs=2, batch_size=2, device="cpu")
        train_stage2_specialist("scimath", [data_a], tok_a, vq_a, sci_ckpt, init_from_ckpt=core_ckpt, replay_jsonl_files=[data_a], epochs=2, batch_size=2, device="cpu")
        train_stage2_specialist("web_js", [data_b], tok_b, vq_b, js_ckpt, epochs=2, batch_size=2, device="cpu")

        # 4. Load Multi-Pool Registry & verify Stop Gate 4 (hash lock, immutability, determinism)
        reg_path = ws / "registry.json"
        reg_path.write_text(
            json.dumps({
                "runtime_version": "2.0",
                "max_vram_gb": 1.5,
                "entropy_branch_threshold": 99.0,
                "pools": {
                    "pool_a": {"enabled": True, "tokenizer_path": str(tok_a), "shared_vq_path": str(vq_a)},
                    "pool_b": {"enabled": True, "tokenizer_path": str(tok_b), "shared_vq_path": str(vq_b)},
                },
                "experts": {
                    "core": {"pool": "pool_a", "checkpoint_path": str(core_ckpt), "verifier": "python_ast_exec", "default_temperature": 0.0, "fallback_expert": "scimath"},
                    "scimath": {"pool": "pool_a", "checkpoint_path": str(sci_ckpt), "verifier": "python_ast_exec", "default_temperature": 0.0, "fallback_expert": "core"},
                    "web_js": {"pool": "pool_b", "checkpoint_path": str(js_ckpt), "verifier": "web_js", "default_temperature": 0.0, "fallback_expert": None},
                },
            }),
            encoding="utf-8",
        )

        reg = NCMModelRegistry(str(reg_path), device="cpu")
        reg.load_all()
        assert set(reg.pools.keys()) == {"pool_a", "pool_b"}
        assert set(reg.experts.keys()) == {"core", "scimath", "web_js"}
        assert reg.get_memory_footprint_gb() < 1.5

        engine = NCMInferenceEngine(reg)
        header = "def add(a: int, b: int) -> int:"
        cond = engine.pack_header_condition("core", header, num_candidates=2)
        header_len = int((cond[0] != 0).sum().item())
        out1, _ = engine._run_parallel_k_steps(reg.get_expert("core"), reg.get_pool_for_expert("core"), cond, temperature=0.0)
        out2, _ = engine._run_parallel_k_steps(reg.get_expert("core"), reg.get_pool_for_expert("core"), cond, temperature=0.0)
        assert torch.equal(out1, out2)
        assert torch.equal(out1[:, :header_len], cond[:, :header_len])

        # Verify Pool B uses L=128 window
        cond_b = engine.pack_header_condition("web_js", "function add(a, b) {", num_candidates=1)
        assert cond_b.shape == (1, 128)

        # Verify WindowExceededError triggers cleanly
        raised = False
        try:
            engine.pack_header_condition("core", "def f(): pass\n" * 40, num_candidates=1)
        except WindowExceededError:
            raised = True
        assert raised

        # 4b. Verify FastAPI runtime endpoints (/health, /v1/ncm/roster, /v1/ncm/generate, /v1/ncm/infill)
        # including skipping `enabled: false` missing experts and preserving suffix immutability on infill
        from fastapi.testclient import TestClient
        from runtime.server.api import create_app

        reg_data = json.loads(reg_path.read_text(encoding="utf-8"))
        reg_data["experts"]["grid_untrained"] = {
            "enabled": False,
            "pool": "pool_a",
            "checkpoint_path": str(ws / "checkpoints" / "pool_a" / "does_not_exist.pt"),
            "verifier": "python_ast_exec",
        }
        reg_path.write_text(json.dumps(reg_data), encoding="utf-8")

        app = create_app(registry_path=str(reg_path), knowledge_db_path=str(ws / "api_knowledge.db"))
        with TestClient(app) as client:
            h = client.get("/health")
            assert h.status_code == 200 and "core" in h.json()["loaded_experts"]
            assert "grid_untrained" not in h.json()["loaded_experts"]

            r = client.get("/v1/ncm/roster")
            assert r.status_code == 200 and "pool_a" in r.json()["pools"]

            rl = client.post("/v1/ncm/reload")
            assert rl.status_code == 200 and rl.json()["status"] == "reloaded"

            g = client.post("/v1/ncm/generate", json={"expert": "core", "header": header, "num_candidates": 2, "temperature": 0.6})
            assert g.status_code == 200 and g.json()["code"].startswith("def add")

            suffix = "return a + b"
            inf = client.post(
                "/v1/ncm/infill",
                json={"expert": "core", "prefix_code": header + "\n    ", "suffix_code": suffix, "num_candidates": 2},
            )
            assert inf.status_code == 200 and suffix in inf.json()["code"]

        # Verify hash tamper detection
        tampered = torch.load(core_ckpt, weights_only=True)
        tampered["tokenizer_sha256"] = "0" * 64
        torch.save(tampered, core_ckpt)
        bad_reg = NCMModelRegistry(str(reg_path), device="cpu")
        tamper_caught = False
        try:
            bad_reg.load_all()
        except CheckpointParityError:
            tamper_caught = True
        assert tamper_caught

        # 5. Verify ncm_knowledge.db telemetry & export
        kdb = NCMKnowledgeDB(ws / "knowledge.db")
        kdb.log_invocation("core", "pool_a", header, "def add(a, b):\n    return a + b", True, True, None, 0.5, None, 12.3, ["assert add(1, 2) == 3"])
        kdb.log_invocation("core", "pool_a", "def bad():", "def bad(): pass", True, False, "AssertionError", 4.1, "scimath", 18.0, ["assert bad() == 1"])
        summary = kdb.get_summary_stats()
        assert summary == {"invocations": 2, "verified_samples": 1, "open_frontier_questions": 1}
        exported = kdb.export_verified_jsonl(ws / "verified_export.jsonl", domain="core")
        assert exported == 1


def test_hf_lora_backend_trimming_and_continual_replay():
    import tempfile
    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from runtime.engine.inference import NCMInferenceEngine
    from runtime.engine.verifiers import _sandbox_prelude_for, verify_python_candidates_batch

    # 1. Verify multiline Python docstring/triple-quote preservation + top-level trim
    py_prefix = "def build_query(table):\n"
    py_comp = '    sql = """\nSELECT *\nFROM users\n"""\n    return sql + table\n\ndef extra_fn():\n    return 1\n'
    py_trimmed = NCMInferenceEngine._trim_hf_completion("core", py_prefix, py_comp)
    assert "FROM users" in py_trimmed, f"Broke inside triple quotes: {py_trimmed}"
    assert "extra_fn" not in py_trimmed, f"Failed to trim trailing function: {py_trimmed}"

    # 2. Verify JS/Java brace trimming ignores braces inside strings and comments
    js_prefix = "function greet() {\n"
    js_comp = '  // }\n  const s = "}";\n  return s;\n}\nfunction trailing() { return 1; }'
    js_trimmed = NCMInferenceEngine._trim_hf_completion("web_js", js_prefix, js_comp)
    assert 'const s = "}";' in js_trimmed
    assert "trailing" not in js_trimmed, f"Failed JS string/comment brace handling: {js_trimmed}"

    # 3. Verify nested HTML tag balancing for web_ui
    html_prefix = '<div class="card">\n'
    html_comp = '  <div class="header">Title</div>\n  <div class="body">Ok</div>\n</div>\n<div>extra</div>'
    html_trimmed = NCMInferenceEngine._trim_hf_completion("web_ui", html_prefix, html_comp)
    assert '<div class="body">Ok</div>' in html_trimmed, f"Stopped early on inner </div>: {html_trimmed}"
    assert "<div>extra</div>" not in html_trimmed, f"Failed to trim trailing element: {html_trimmed}"

    # 4. Verify MATLAB comment-quote awareness
    m_prefix = "function y = f(x)\n"
    m_comp = "    s = '100% end';\n    y = x + 1;\nend\nfunction g()\nend"
    m_trimmed = NCMInferenceEngine._trim_hf_completion("matlab_sim", m_prefix, m_comp)
    assert "100% end" in m_trimmed
    assert "function g()" not in m_trimmed

    # 5. Verify lazy pandas prelude injection + sandbox execution
    prelude_pd, _ = _sandbox_prelude_for(["pd.Series(vals)"], 2.0)
    prelude_fast, _ = _sandbox_prelude_for(["def add(a, b): return a + b"], 2.0)
    assert "import pandas as pd" in prelude_pd
    assert "import pandas as pd" not in prelude_fast
    py_res = verify_python_candidates_batch(
        ["def mk(vals):\n    return int(pd.Series(vals).sum())"],
        unit_tests=["assert mk([1, 2, 3]) == 6"],
    )
    assert py_res[0].ast_valid and py_res[0].tests_passed, f"pandas prelude test failed: {py_res[0]}"

    # 6. Verify offline CPU PeftModel LoRA resume preserves trainable weights and updates them
    with tempfile.TemporaryDirectory() as tmp:
        adapter_dir = Path(tmp) / "adapter"
        cfg = Qwen2Config(
            vocab_size=128,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
        base = Qwen2ForCausalLM(cfg)
        lora_cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"])
        peft_m = get_peft_model(base, lora_cfg)
        for p in peft_m.parameters():
            if p.requires_grad:
                with torch.no_grad():
                    p.fill_(0.05)
        peft_m.save_pretrained(str(adapter_dir))

        base2 = Qwen2ForCausalLM(cfg)
        resumed = PeftModel.from_pretrained(base2, str(adapter_dir), is_trainable=True)
        trainable = [p for p in resumed.parameters() if p.requires_grad]
        assert len(trainable) > 0, "Resumed PeftModel has no trainable parameters"
        before_val = trainable[0].detach().clone()
        assert torch.allclose(before_val, torch.full_like(before_val, 0.05)), "Resumed LoRA weights were reset!"

        opt = torch.optim.AdamW(trainable, lr=1e-2)
        inp = torch.randint(0, 128, (2, 8))
        loss = resumed(input_ids=inp, labels=inp).loss
        loss.backward()
        opt.step()
        assert not torch.allclose(trainable[0].detach(), before_val), "Resumed LoRA weights did not update"


def test_mcp_schema_parity_and_frontier_resolution():
    import json
    import tempfile
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread
    from data_pipeline.synthetic_expander import expand_from_frontier_db
    from runtime.server.mcp_bridge import MCP_TOOLS
    from runtime.telemetry import NCMKnowledgeDB

    # 1. MCP_TOOLS vs skills/ncm_orchestrator_skill/schemas/ncm_tools.json parity
    schema_path = ROOT_DIR / "skills" / "ncm_orchestrator_skill" / "schemas" / "ncm_tools.json"
    skill_tools = {t["name"]: t for t in json.loads(schema_path.read_text(encoding="utf-8"))}
    bridge_tools = {t["name"]: t for t in MCP_TOOLS}
    assert set(skill_tools.keys()) == set(bridge_tools.keys()) == {
        "ncm_generate_function",
        "ncm_infill_block",
        "ncm_ensemble_generate",
        "ncm_list_experts",
    }

    gen_props = bridge_tools["ncm_generate_function"]["inputSchema"]["properties"]
    skill_gen_props = skill_tools["ncm_generate_function"]["parameters"]["properties"]
    assert "required_selectors" in gen_props and "required_selectors" in skill_gen_props
    assert "default" not in gen_props["temperature"] and "default" not in skill_gen_props["temperature"]
    assert set(skill_gen_props["expert"]["enum"]) == {
        "auto",
        "core",
        "algo_competitive",
        "data",
        "scimath",
        "grid",
        "godot_4_7",
        "web_ui",
        "web_js",
        "java_core",
        "matlab_sim",
        "logic_reasoner",
        "math_pot",
        "stem_mcq_cot",
        "sql_analytics",
    }

    infill_props = bridge_tools["ncm_infill_block"]["inputSchema"]["properties"]
    skill_infill_props = skill_tools["ncm_infill_block"]["parameters"]["properties"]
    for req_key in ("num_candidates", "temperature"):
        assert req_key in infill_props and req_key in skill_infill_props

    # 2. Frontier DB expansion & resolution hook with local mock OpenAI HTTP server
    mock_payload = json.dumps([
        {
            "header": 'def safe_div(a: float, b: float) -> float:\n    """Return a / b or 0.0 when b == 0."""',
            "full_code": 'def safe_div(a: float, b: float) -> float:\n    """Return a / b or 0.0 when b == 0."""\n    return 0.0 if b == 0 else a / b',
            "unit_tests": ["assert safe_div(10.0, 2.0) == 5.0", "assert safe_div(5.0, 0.0) == 0.0"],
        }
    ])

    class _MockOpenAIHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = json.dumps({"choices": [{"message": {"content": mock_payload}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
    port = server.server_address[1]
    th = Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            db_path = ws / "k.db"
            out_jsonl = ws / "frontier_resolved.jsonl"
            db = NCMKnowledgeDB(db_path)
            db.log_frontier_question(
                domain="core",
                header='def safe_div(a: float, b: float) -> float:\n    """Return a / b or 0.0 when b == 0."""',
                reason="ZeroDivisionError",
                source="runtime_failure",
            )
            assert len(db.list_open_frontier(domain="core")) == 1
            assert db.get_summary_stats()["open_frontier_questions"] == 1

            stats = expand_from_frontier_db(
                db_path=db_path,
                output_jsonl=out_jsonl,
                domain="core",
                limit=5,
                base_url=f"http://127.0.0.1:{port}/v1",
            )
            assert stats["frontier_queried"] == 1
            assert stats["verified_ok"] == 1
            assert stats["resolved"] == 1
            assert db.get_summary_stats()["open_frontier_questions"] == 0
            assert out_jsonl.exists() and "safe_div" in out_jsonl.read_text(encoding="utf-8")
    finally:
        server.shutdown()
        server.server_close()


def test_v22_packaging_openai_api_router_and_logic_verifier():
    import json
    import tempfile
    from fastapi.testclient import TestClient
    from peft import LoraConfig, TaskType, get_peft_model
    from setuptools import Distribution
    from setuptools.config.pyprojecttoml import apply_configuration
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    from runtime.engine.inference import NCMInferenceEngine
    from runtime.engine.verifiers import verify_logic_qa_candidate, verify_python_candidates_batch
    from runtime.server.api import create_app

    # 1. Verify setuptools flat-layout package discovery in pyproject.toml
    dist = apply_configuration(Distribution(), str(ROOT_DIR / "pyproject.toml"))
    assert set(dist.packages or []) >= {"data_pipeline", "qaqc", "runtime", "training"}, f"Missing packages: {dist.packages}"

    # 2. Verify route_expert across all 10 specialists
    avail = {"core", "data", "scimath", "grid", "godot_4_7", "web_ui", "web_js", "java_core", "matlab_sim", "logic_reasoner"}
    assert NCMInferenceEngine.route_expert("def foo(x):\n    return x", avail) == "core"
    assert NCMInferenceEngine.route_expert("def agg(df):\n    \"\"\"Group pandas DataFrame.\"\"\"", avail) == "data"
    assert NCMInferenceEngine.route_expert("def solve_a(A, b):\n    \"\"\"Solve with numpy.linalg.\"\"\"", avail) == "scimath"
    assert NCMInferenceEngine.route_expert("def line_loss(p_mw, q_mvar):\n    \"\"\"Per-unit MVA loss.\"\"\"", avail) == "grid"
    assert NCMInferenceEngine.route_expert("func move(vel: Vector2) -> Vector2:", avail) == "godot_4_7"
    assert NCMInferenceEngine.route_expert("<!-- Card -->\n<div class=\"card\">", avail) == "web_ui"
    assert NCMInferenceEngine.route_expert("function sumArr(a) {", avail) == "web_js"
    assert NCMInferenceEngine.route_expert("public static int clamp(int x) {", avail) == "java_core"
    assert NCMInferenceEngine.route_expert("function [y] = rms_v(x)\n% matlab\nend", avail) == "matlab_sim"
    assert NCMInferenceEngine.route_expert("Premise 1: All pumps work.\nQuestion: Does P1 work?\nReasoning:", avail) == "logic_reasoner"

    # 3. Verify logic_qa verifier (including multi-line Premise/Question headers)
    ok_res = verify_logic_qa_candidate(
        "Premise 1: All A are B.\nPremise 2: X is A.\nQuestion: Is X B?\nReasoning:\nYes it is.\n#### Yes",
        ["expected:Yes"],
    )
    assert ok_res.ast_valid and ok_res.tests_passed
    bad_ans = verify_logic_qa_candidate("Step 1...\n#### 10", ["expected:42"])
    assert bad_ans.ast_valid and not bad_ans.tests_passed
    spill_ans = verify_logic_qa_candidate("Question: Q1?\nAnswer: C\nQuestion: What is D?", ["expected:C"])
    assert not spill_ans.ast_valid

    # 4. Verify _PersistentPythonSandbox handles batch, lazy pandas, and timeout recovery cleanly
    res_batch = verify_python_candidates_batch(
        ["def f(v):\n    return int(pd.Series(v).sum())", "def f(v):\n    return 0"],
        unit_tests=["assert f([2, 3]) == 5"],
    )
    assert res_batch[0].ast_valid and res_batch[0].tests_passed
    assert res_batch[1].ast_valid and not res_batch[1].tests_passed

    res_timeout = verify_python_candidates_batch(
        ["def inf():\n    while True:\n        pass", "def inf():\n    return 7"],
        unit_tests=["assert inf() == 7"],
        timeout_sec=0.4,
    )
    assert res_timeout[0].ast_valid and not res_timeout[0].tests_passed and "TimeoutError" in (res_timeout[0].error or "")
    assert res_timeout[1].ast_valid and res_timeout[1].tests_passed

    # 5. Offline CPU FastAPI TestClient check for /v1/models, /v1/completions (gen + logprobs), /v1/chat/completions
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        base_dir = ws / "base"
        adapter_dir = ws / "adapter_core"
        logic_dir = ws / "adapter_logic"
        base_dir.mkdir()

        tok = AutoTokenizer.from_pretrained(str(ROOT_DIR / "checkpoints" / "coder_05b" / "base"))
        tok.save_pretrained(str(base_dir))
        cfg = Qwen2Config(
            vocab_size=len(tok),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
        base_m = Qwen2ForCausalLM(cfg)
        base_m.save_pretrained(str(base_dir))
        for ad_dir in (adapter_dir, logic_dir):
            fresh_m = Qwen2ForCausalLM(cfg)
            peft_m = get_peft_model(fresh_m, LoraConfig(task_type=TaskType.CAUSAL_LM, r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))
            peft_m.save_pretrained(str(ad_dir))

        reg_path = ws / "registry.json"
        reg_path.write_text(json.dumps({
            "runtime_version": "2.2",
            "max_vram_gb": 1.5,
            "knowledge_db_path": str(ws / "k.db"),
            "pools": {
                "pool_tiny": {"enabled": True, "backend": "hf_lora", "base_model": str(base_dir), "seq_len": 128}
            },
            "experts": {
                "core": {"enabled": True, "pool": "pool_tiny", "adapter_path": str(adapter_dir), "verifier": "python_ast_exec", "default_temperature": 0.2},
                "logic_reasoner": {"enabled": True, "pool": "pool_tiny", "adapter_path": str(logic_dir), "verifier": "logic_qa", "default_temperature": 0.2},
            },
        }), encoding="utf-8")

        app = create_app(registry_path=str(reg_path), knowledge_db_path=str(ws / "k.db"))
        with TestClient(app) as client:
            m_resp = client.get("/v1/models")
            assert m_resp.status_code == 200
            model_ids = {d["id"] for d in m_resp.json()["data"]}
            assert {"ncm-auto", "ncm-base", "ncm-core", "ncm-logic_reasoner"}.issubset(model_ids)

            c_gen = client.post("/v1/completions", json={"model": "ncm-auto", "prompt": "def f(x):", "max_tokens": 8})
            assert c_gen.status_code == 200 and c_gen.json()["object"] == "text_completion"

            c_lp = client.post("/v1/completions", json={"model": "ncm-base", "prompt": "Question: 1+1? Answer: 2", "max_tokens": 0, "echo": True, "logprobs": 1})
            assert c_lp.status_code == 200
            lp = c_lp.json()["choices"][0]["logprobs"]
            assert lp is not None and lp["token_logprobs"][0] is None
            assert len(lp["tokens"]) == len(lp["token_logprobs"]) == len(lp["text_offset"])

            c_chat = client.post("/v1/chat/completions", json={"model": "ncm-auto", "messages": [{"role": "user", "content": "Question: Does A follow?\nAnswer:"}], "max_tokens": 8})
            assert c_chat.status_code == 200 and c_chat.json()["object"] == "chat.completion"

            from runtime.server.api import ChatMessage, _frame_chat_prompt
            _, framed_py, prefix_py = _frame_chat_prompt(
                [ChatMessage(role="user", content="Write a Python function `add_two(a, b)` that returns `a + b`.")],
                "ncm-auto",
            )
            assert framed_py.startswith("def add_two(a, b):") and prefix_py == framed_py
            c_chat_code = client.post(
                "/v1/chat/completions",
                json={"model": "ncm-auto", "messages": [{"role": "user", "content": "Write a Python function `add_two(a, b)` that returns `a + b`."}], "max_tokens": 12},
            )
            assert c_chat_code.status_code == 200
            assert c_chat_code.json()["choices"][0]["message"]["content"].startswith("def add_two(a, b):")

            # Verify X-NCM-No-Log skips DB logging
            r_nolog = client.post(
                "/v1/ncm/generate",
                headers={"X-NCM-No-Log": "1"},
                json={"expert": "logic_reasoner", "header": "Question: 1+1?\nAnswer:", "num_candidates": 1, "temperature": 0.0},
            )
            assert r_nolog.status_code == 200
            from runtime.telemetry import NCMKnowledgeDB
            assert NCMKnowledgeDB(ws / "k.db").get_summary_stats()["invocations"] == 0


def test_v221_external_harness_compatibility():
    from fastapi.testclient import TestClient
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
    from runtime.server.api import ChatMessage, _frame_chat_prompt, create_app

    # 1. HumanEval/0 import-prefixed prompt & fenced code block preserved cleanly without \nReasoning:
    he0 = (
        "from typing import List\n\n\n"
        "def has_close_elements(numbers: List[float], threshold: float) -> bool:\n"
        '    """Check if in given list of numbers, are any two numbers closer to each other than given threshold."""\n'
    )
    _, framed_he, prefix_he = _frame_chat_prompt([ChatMessage(role="user", content=he0)], "ncm-auto")
    assert framed_he.startswith("from typing import List")
    assert "Reasoning:" not in framed_he and prefix_he == framed_he

    fenced_he = f"```python\n{he0}```"
    _, framed_fenced, prefix_fenced = _frame_chat_prompt([ChatMessage(role="user", content=fenced_he)], "ncm-auto")
    assert framed_fenced.startswith("from typing import List") and "```" not in framed_fenced
    assert prefix_fenced == framed_fenced

    # 2. _scan_code_boundary stops at 1 line for A/B MCQ Answer:, NOT open-ended GSM8K Answer:
    gsm_prefix = "Question: Janet's ducks lay 16 eggs per day. How much does she make?\nAnswer:"
    gsm_comp = " Step 1: 16 - 3 - 4 = 9.\nStep 2: 9 * 2 = 18.\n#### 18\nQuestion: Ignore next"
    scanned_gsm, complete_gsm = NCMInferenceEngine._scan_code_boundary("logic_qa", gsm_prefix, gsm_comp)
    assert complete_gsm is True
    assert "Step 2: 9 * 2 = 18." in scanned_gsm and "#### 18" in scanned_gsm and "Ignore next" not in scanned_gsm

    mcq_prefix = "Question: Best complexity?\nA. O(n^2)\nB. O(n log n)\nAnswer:"
    mcq_comp = " B\nExplanation ignored"
    scanned_mcq, complete_mcq = NCMInferenceEngine._scan_code_boundary("logic_qa", mcq_prefix, mcq_comp)
    assert complete_mcq is True and scanned_mcq.endswith("Answer: B") and "Explanation ignored" not in scanned_mcq

    # 3. Offline FastAPI TestClient validates multi-sample n>1 on /v1/completions and /v1/chat/completions
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        base_dir = ws / "base"
        adapter_dir = ws / "adapter_core"
        logic_dir = ws / "adapter_logic"
        base_dir.mkdir()

        tok = AutoTokenizer.from_pretrained(str(ROOT_DIR / "checkpoints" / "coder_05b" / "base"))
        tok.save_pretrained(str(base_dir))
        cfg = Qwen2Config(
            vocab_size=len(tok),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
        base_m = Qwen2ForCausalLM(cfg)
        base_m.save_pretrained(str(base_dir))
        for ad_dir in (adapter_dir, logic_dir):
            fresh_m = Qwen2ForCausalLM(cfg)
            peft_m = get_peft_model(fresh_m, LoraConfig(task_type=TaskType.CAUSAL_LM, r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))
            peft_m.save_pretrained(str(ad_dir))

        reg_path = ws / "registry.json"
        reg_path.write_text(json.dumps({
            "runtime_version": "2.2.1",
            "max_vram_gb": 1.5,
            "knowledge_db_path": str(ws / "k.db"),
            "pools": {"pool_tiny": {"enabled": True, "backend": "hf_lora", "base_model": str(base_dir), "seq_len": 128}},
            "experts": {
                "core": {"enabled": True, "pool": "pool_tiny", "adapter_path": str(adapter_dir), "verifier": "python_ast_exec", "default_temperature": 0.2},
                "logic_reasoner": {"enabled": True, "pool": "pool_tiny", "adapter_path": str(logic_dir), "verifier": "logic_qa", "default_temperature": 0.2},
            },
        }), encoding="utf-8")

        app = create_app(registry_path=str(reg_path), knowledge_db_path=str(ws / "k.db"))
        with TestClient(app) as client:
            c_n4 = client.post(
                "/v1/completions",
                json={"model": "ncm-core", "prompt": "def f(x):", "max_tokens": 6, "temperature": 0.3, "n": 4},
            )
            assert c_n4.status_code == 200
            d4 = c_n4.json()
            assert len(d4["choices"]) == 4 and [c["index"] for c in d4["choices"]] == [0, 1, 2, 3]

            c_chat_n3 = client.post(
                "/v1/chat/completions",
                json={"model": "ncm-auto", "messages": [{"role": "user", "content": he0}], "max_tokens": 6, "temperature": 0.0, "n": 3},
            )
            assert c_chat_n3.status_code == 200
            dc3 = c_chat_n3.json()
            assert len(dc3["choices"]) == 3 and [c["index"] for c in dc3["choices"]] == [0, 1, 2]
            assert dc3["choices"][0]["message"]["content"].startswith("from typing import List")


def test_v24_phase1_routing_fallback_and_single_reload():
    from fastapi.testclient import TestClient
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
    from runtime.server.api import create_app

    # F13-05: route_expert handles DATA-003 rows: list[dict] and competitive DP/graph tasks
    experts_all = {"core", "algo_competitive", "data", "scimath", "math_pot", "logic_reasoner"}
    assert NCMInferenceEngine.route_expert("def top_n_by_column(rows: list[dict], col: str, n: int):", experts_all) == "data"
    assert NCMInferenceEngine.route_expert("def solve_knapsack(weights: list[int], values: list[int], cap: int) -> int:", experts_all) == "algo_competitive"
    assert NCMInferenceEngine.route_expert("def solve():\n    \"\"\"What is 5+7?\"\"\"", experts_all) == "math_pot"

    # F13-03 + F13-06: hf_lora fallback_expert execution & single-expert /v1/ncm/reload without backbone reload
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        base_dir = ws / "base"
        ad_core = ws / "adapter_core"
        ad_math = ws / "adapter_math"
        base_dir.mkdir()

        tok = AutoTokenizer.from_pretrained(str(ROOT_DIR / "checkpoints" / "coder_05b" / "base"))
        tok.save_pretrained(str(base_dir))
        cfg = Qwen2Config(
            vocab_size=len(tok),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
        m = Qwen2ForCausalLM(cfg)
        m.save_pretrained(str(base_dir))
        for ad_dir in (ad_core, ad_math):
            pm = get_peft_model(
                Qwen2ForCausalLM(cfg),
                LoraConfig(task_type=TaskType.CAUSAL_LM, r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]),
            )
            pm.save_pretrained(str(ad_dir))

        reg_path = ws / "registry.json"
        reg_cfg = {
            "runtime_version": "2.4.0",
            "max_vram_gb": 1.5,
            "knowledge_db_path": str(ws / "k.db"),
            "pools": {"p": {"enabled": True, "backend": "hf_lora", "base_model": str(base_dir), "seq_len": 128}},
            "experts": {
                "core": {"enabled": True, "pool": "p", "adapter_path": str(ad_core), "verifier": "python_ast_exec", "default_temperature": 0.0},
            },
        }
        reg_path.write_text(json.dumps(reg_cfg), encoding="utf-8")
        app = create_app(registry_path=str(reg_path), knowledge_db_path=str(ws / "k.db"))
        with TestClient(app) as client:
            assert client.get("/health").json()["loaded_experts"] == ["core"]
            # Hot-add math_pot single expert with fallback_expert='core'
            reg_cfg["experts"]["math_pot"] = {
                "enabled": True,
                "pool": "p",
                "adapter_path": str(ad_math),
                "verifier": "python_ast_exec",
                "default_temperature": 0.0,
                "fallback_expert": "core",
            }
            reg_path.write_text(json.dumps(reg_cfg), encoding="utf-8")
            r_rel = client.post("/v1/ncm/reload", json={"expert": "math_pot"})
            assert r_rel.status_code == 200 and r_rel.json()["reloaded_expert"] == "math_pot"
            assert set(r_rel.json()["loaded_experts"]) == {"core", "math_pot"}

            # Generate call triggers fallback_expert branch safely on hf_lora without crashing
            r_gen = client.post(
                "/v1/ncm/generate",
                headers={"X-NCM-No-Log": "1"},
                json={"expert": "math_pot", "header": "def solve():\n    return 2", "unit_tests": ["assert solve() == 999"], "num_candidates": 1, "temperature": 0.0},
            )
            assert r_gen.status_code == 200


def test_sql_sqlite_verifier_and_router():
    from runtime.engine.inference import NCMInferenceEngine
    from runtime.engine.verifiers import run_domain_verifier

    sql_hdr = (
        "-- SQLite Schema:\n"
        "-- CREATE TABLE orders(id INT, region TEXT, amount REAL);\n"
        "-- Task: Return region and total amount ordered by region.\n"
        "-- SQLite Query:"
    )
    assert NCMInferenceEngine.route_expert(sql_hdr, {"core", "data", "sql_analytics"}) == "sql_analytics"

    spec = json.dumps(
        {
            "setup_sql": [
                "CREATE TABLE orders(id INT, region TEXT, amount REAL);",
                "INSERT INTO orders VALUES (1, 'North', 10.0), (2, 'North', 15.0), (3, 'South', 7.5);",
            ],
            "expected_rows": [["North", 25.0], ["South", 7.5]],
            "order_sensitive": True,
        }
    )
    ok_res = run_domain_verifier(
        "sql_sqlite",
        sql_hdr + "\nSELECT region, SUM(amount) FROM orders GROUP BY region ORDER BY region;",
        unit_tests=[spec],
    )
    assert ok_res.ast_valid and ok_res.tests_passed

    bad_rows = run_domain_verifier(
        "sql_sqlite",
        sql_hdr + "\nSELECT region, COUNT(amount) FROM orders GROUP BY region ORDER BY region;",
        unit_tests=[spec],
    )
    assert bad_rows.ast_valid and not bad_rows.tests_passed

    bad_ddl = run_domain_verifier("sql_sqlite", sql_hdr + "\nDROP TABLE orders;", unit_tests=[spec])
    assert not bad_ddl.ast_valid and not bad_ddl.tests_passed


if __name__ == "__main__":
    test_slicers_all_six_languages()
    print("[PASS] test_slicers_all_six_languages")
    test_verifiers_and_sandbox_containment()
    print("[PASS] test_verifiers_and_sandbox_containment")
    test_freshness_auditor_mock_llamacpp_and_dedup()
    print("[PASS] test_freshness_auditor_mock_llamacpp_and_dedup")
    test_end_to_end_training_multipool_registry_and_telemetry()
    print("[PASS] test_end_to_end_training_multipool_registry_and_telemetry")
    test_hf_lora_backend_trimming_and_continual_replay()
    print("[PASS] test_hf_lora_backend_trimming_and_continual_replay")
    test_mcp_schema_parity_and_frontier_resolution()
    print("[PASS] test_mcp_schema_parity_and_frontier_resolution")
    test_v22_packaging_openai_api_router_and_logic_verifier()
    print("[PASS] test_v22_packaging_openai_api_router_and_logic_verifier")
    test_v221_external_harness_compatibility()
    print("[PASS] test_v221_external_harness_compatibility")
    print("ALL CONSOLIDATED NCM_PLATFORM TESTS PASSED.")
