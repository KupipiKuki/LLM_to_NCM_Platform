"""Offline and loopback-SSE tests for live Hybrid SSM mode and Step 1 Reference Comparison."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import threading
from typing import Any, Dict

from benchmarks.run_ext4_hybrid_ssm_screen import (
    VramSample,
    deterministic_tokenize,
    run_live_hybrid_screen,
    stream_openai_chat_completion,
)
from benchmarks.run_step1_reference_comparison import (
    main as step1_main,
    run_mock_step1_comparison,
)


class _LoopbackOpenAISSEHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}

        if self.path == "/tokenize":
            toks = list(range(len(deterministic_tokenize(str(body.get("content", ""))))))
            out = json.dumps({"tokens": toks}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
            return

        if self.path == "/v1/chat/completions":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunks = [
                "<think>routing to core</think>\n",
                '{"role": "ncm-delivery", "specialist": "core", ',
                '"tool": "ncm_generate_function", "arguments": {"expert": "core", "header": "def clamp_nonneg(x: int) -> int:"}}',
            ]
            for piece in chunks:
                evt = {"choices": [{"delta": {"content": piece}}]}
                self.wfile.write(f"data: {json.dumps(evt)}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        self.send_response(404)
        self.end_headers()


def _start_loopback_server() -> tuple[HTTPServer, str, threading.Thread]:
    server = HTTPServer(("127.0.0.1", 0), _LoopbackOpenAISSEHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, f"http://127.0.0.1:{port}", t


def test_live_hybrid_screen_loopback_sse_and_tokenize() -> None:
    server, url, _ = _start_loopback_server()
    try:
        stream_res = stream_openai_chat_completion(
            base_url=url,
            model="Falcon-H1R-7B",
            messages=[{"role": "user", "content": "route"}],
        )
        assert stream_res["think_chars"] > 0
        assert '"specialist": "core"' in stream_res["extracted_output"]
        ts = stream_res["timestamps"]
        assert ts.streaming_enabled is True
        assert ts.first_token_s is not None and ts.first_tool_call_s is not None
        assert ts.request_sent_s <= ts.first_token_s <= ts.first_tool_call_s <= ts.completion_s

        report = run_live_hybrid_screen(
            live_url=url,
            model_id="Falcon-H1R-7B",
            include_supplemental=False,
            vram_sampler=lambda: VramSample("2026-12-13T02:00:00Z", 6.2, 6.8, 16.0, "nvidia-smi"),
        )
        assert report["verdict"] == "PASS"
        assert report["mode"] == "live"
        assert report["tokenizer_source"] == "llama_server_tokenize"
        assert report["primary_summary"]["passed_count"] == 3
        assert report["resource_gate"]["passed"] is True
        assert set(report["vram_by_bucket"].keys()) == {"4096", "8192", "16384"}
    finally:
        server.shutdown()
        server.server_close()


def test_step1_reference_comparison_preregistration_and_separate_scores(tmp_path: Path) -> None:
    report = run_mock_step1_comparison()
    assert len(report["preregistration"]["preregistration_sha256"]) == 64
    assert report["same_hardware"] is False
    assert "separately" in report["latency_comparison_note"].lower()
    assert report["comparison"]["meets_memory_fraction_target"] is True

    # Single-attempt and verifier-assisted scores must be reported separately
    ncm_infill = report["ncm_system"]["suites"]["code_infilling"]
    assert ncm_infill["single_attempt"]["pass_rate_pct"] == 50.0
    assert ncm_infill["verifier_assisted"]["pass_rate_pct"] == 100.0

    out_path = tmp_path / "step1_report.json"
    assert step1_main(["--mock-mode", "--out", str(out_path)]) == 0
    loaded: Dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["preregistration"]["preregistration_sha256"] == report["preregistration"]["preregistration_sha256"]
