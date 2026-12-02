"""
Corpus & 60-Task Holdout Builder (`v2.6.0`) for Option A (r=16, 17 experts) vs Option B (r=16 + 5x r=8, 20 experts),
plus targeted `algo_competitive` and `web_js` polish datasets (`data/train_v6/`).

Every holdout task (`benchmarks/eval_v26_new_specialists_60.jsonl`) and every training row is
live-verified against the production verifier suite (`verify_bugfix_patch_candidate`,
`verify_shell_cli_candidate`, `verify_devops_config_candidate`, `verify_api_schema_candidate`,
`verify_security_sast_candidate`, `verify_structured_extract_candidate`, `verify_python_candidate`,
`verify_js_candidate`), checked for 100% auto-router match, constrained to <= 512 tokens, and
checked for 0% SHA-256 fingerprint overlap across all files in `benchmarks/*.jsonl`.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Set, Tuple

from tokenizers import Tokenizer

from runtime.engine.inference import NCMInferenceEngine
from runtime.engine.verifiers import (
    VerificationResult,
    verify_api_schema_candidate,
    verify_bugfix_patch_candidate,
    verify_devops_config_candidate,
    verify_js_candidate,
    verify_python_candidate,
    verify_security_sast_candidate,
    verify_shell_cli_candidate,
    verify_structured_extract_candidate,
)


ROOT_DIR = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT_DIR / "benchmarks"
TRAIN_V6_DIR = ROOT_DIR / "data" / "train_v6"
CLEAN_DIR = ROOT_DIR / "data" / "clean"
HOLDOUT_60_PATH = BENCH_DIR / "eval_v26_new_specialists_60.jsonl"
TOKENIZER_PATH = ROOT_DIR / "checkpoints" / "coder_05b_instruct" / "base" / "tokenizer.json"

ALL_20_EXPERTS: Set[str] = {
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
    "bugfix_diff_patch",
    "shell_cli_ops",
    "devops_config_yaml",
    "api_schema_contracts",
    "security_sast_hardening",
    "structured_data_extract",
}


def _fp(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", (text or "").strip()).encode("utf-8")).hexdigest()


def _collect_existing_benchmarks(exclude_paths: Optional[Set[Path]] = None) -> Set[str]:
    hashes: Set[str] = set()
    excl = {p.resolve() for p in (exclude_paths or set())}
    for bp in sorted(BENCH_DIR.glob("*.jsonl")):
        if bp.resolve() in excl:
            continue
        for line in bp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for k in ("reference_code", "full_code", "header"):
                if row.get(k):
                    hashes.add(_fp(row[k]))
    forbid_cache = CLEAN_DIR / "evalplus_forbidden_hashes.json"
    if forbid_cache.exists():
        hashes.update(json.loads(forbid_cache.read_text(encoding="utf-8")).get("code_hashes", []))
    return hashes


# ---------------------------------------------------------------------------
# 1. Disjoint 60-Task Holdout (`eval_v26_new_specialists_60.jsonl`)
# ---------------------------------------------------------------------------

def _build_holdout_specs() -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = [
        # --- bugfix_diff_patch (10) ---
        {
            "id": "BUGFIX-001",
            "domain": "bugfix_diff_patch",
            "header": (
                "# Bugfix: Fix the bug where default_append skips returning a fresh list per call (mutable default).\n"
                "def append_tag_safe(tag: str, bucket: list[str] | None = None) -> list[str]:\n"
                "    \"\"\"Append tag to a new list when bucket is None; otherwise append to bucket and return it.\"\"\""
            ),
            "ref_body": "    target = [] if bucket is None else bucket\n    target.append(tag)\n    return target",
            "unit_tests": ["a = append_tag_safe('x'); b = append_tag_safe('y'); assert a == ['x'] and b == ['y']"],
        },
        {
            "id": "BUGFIX-002",
            "domain": "bugfix_diff_patch",
            "header": (
                "# Bugfix: Fix integer truncation in weighted_pct so percentages keep floating-point precision and guard total==0.\n"
                "def safe_rate_pct(hits: int, total: int) -> float:\n"
                "    \"\"\"Return round(100.0 * hits / total, 2), or 0.0 when total <= 0.\"\"\""
            ),
            "ref_body": "    if total <= 0:\n        return 0.0\n    return round(100.0 * hits / total, 2)",
            "unit_tests": ["assert safe_rate_pct(1, 4) == 25.0 and safe_rate_pct(3, 0) == 0.0"],
        },
        {
            "id": "BUGFIX-003",
            "domain": "bugfix_diff_patch",
            "header": (
                "# Bugfix: Fix off-by-one slice boundary in window_tail_slice when size >= len(items).\n"
                "def safe_tail_slice(items: list[int], size: int) -> list[int]:\n"
                "    \"\"\"Return the last size elements of items; return [] if size <= 0.\"\"\""
            ),
            "ref_body": "    if size <= 0:\n        return []\n    return list(items[-size:])",
            "unit_tests": ["assert safe_tail_slice([1, 2, 3], 2) == [2, 3] and safe_tail_slice([1, 2], 0) == [] and safe_tail_slice([1, 2], 5) == [1, 2]"],
        },
        {
            "id": "BUGFIX-004",
            "domain": "bugfix_diff_patch",
            "header": (
                "# Bugfix: Mutating a dict during iteration raises RuntimeError; filter non-positive entries safely.\n"
                "def prune_non_positive(scores: dict[str, int]) -> dict[str, int]:\n"
                "    \"\"\"Return a new dict keeping only entries whose value > 0.\"\"\""
            ),
            "ref_body": "    return {k: v for k, v in scores.items() if v > 0}",
            "unit_tests": ["assert prune_non_positive({'a': 3, 'b': 0, 'c': -2}) == {'a': 3}"],
        },
        {
            "id": "BUGFIX-005",
            "domain": "bugfix_diff_patch",
            "header": (
                "# Bugfix: Case-insensitive deduplication preserved wrong order or kept duplicates.\n"
                "def dedup_preserve_case(names: list[str]) -> list[str]:\n"
                "    \"\"\"Return first occurrence of each name ignoring ASCII case, preserving input order.\"\"\""
            ),
            "ref_body": "    seen = set()\n    out = []\n    for name in names:\n        key = name.lower()\n        if key not in seen:\n            seen.add(key)\n            out.append(name)\n    return out",
            "unit_tests": ["assert dedup_preserve_case(['Alpha', 'alpha', 'Beta', 'BETA']) == ['Alpha', 'Beta']"],
        },
        {
            "id": "BUGFIX-006",
            "domain": "bugfix_diff_patch",
            "header": (
                "# Bugfix: Fix clamp_interval where min/max arguments were inverted instead of clamping into [lo, hi].\n"
                "def clamp_unit_interval(val: float, lo: float = 0.0, hi: float = 1.0) -> float:\n"
                "    \"\"\"Clamp val cleanly into inclusive [lo, hi].\"\"\""
            ),
            "ref_body": "    return max(lo, min(hi, val))",
            "unit_tests": ["assert clamp_unit_interval(-0.2) == 0.0 and clamp_unit_interval(1.7) == 1.0 and clamp_unit_interval(0.4) == 0.4"],
        },
        {
            "id": "BUGFIX-007",
            "domain": "bugfix_diff_patch",
            "header": (
                "# Bugfix: Shallow copy shared nested inner lists between rows of zero_matrix.\n"
                "def build_zero_grid(rows: int, cols: int) -> list[list[int]]:\n"
                "    \"\"\"Return independent rows x cols zero-initialized integer matrix.\"\"\""
            ),
            "ref_body": "    return [[0 for _ in range(cols)] for _ in range(rows)]",
            "unit_tests": ["g = build_zero_grid(2, 3); g[0][0] = 9; assert g[1][0] == 0"],
        },
        {
            "id": "BUGFIX-008",
            "domain": "bugfix_diff_patch",
            "header": (
                "# Bugfix: str.strip('pre_') removed characters rather than exact prefix.\n"
                "def trim_exact_prefix(text: str, prefix: str) -> str:\n"
                "    \"\"\"Strip exact leading prefix once if present.\"\"\""
            ),
            "ref_body": "    return text[len(prefix):] if prefix and text.startswith(prefix) else text",
            "unit_tests": ["assert trim_exact_prefix('v2_service', 'v2_') == 'service' and trim_exact_prefix('pre_v2', 'v2_') == 'pre_v2'"],
        },
        {
            "id": "BUGFIX-009",
            "domain": "bugfix_diff_patch",
            "header": (
                "# Bugfix: Floating equality check failed on 0.1 + 0.2 == 0.3.\n"
                "def floats_close(a: float, b: float, tol: float = 1e-6) -> bool:\n"
                "    \"\"\"Return True when |a - b| <= tol.\"\"\""
            ),
            "ref_body": "    return abs(a - b) <= tol",
            "unit_tests": ["assert floats_close(0.1 + 0.2, 0.3) is True and floats_close(1.0, 1.1) is False"],
        },
        {
            "id": "BUGFIX-010",
            "domain": "bugfix_diff_patch",
            "header": (
                "# Bugfix: Fix Traceback KeyError when nested key is missing in payload dictionary.\n"
                "def get_nested_port(cfg: dict, default_port: int = 8080) -> int:\n"
                "    \"\"\"Safely read cfg['server']['port'] or return default_port if missing or None.\"\"\""
            ),
            "ref_body": "    srv = cfg.get('server')\n    if not isinstance(srv, dict) or srv.get('port') is None:\n        return default_port\n    return int(srv['port'])",
            "unit_tests": ["assert get_nested_port({'server': {'port': 9000}}) == 9000 and get_nested_port({}) == 8080"],
        },

        # --- shell_cli_ops (10: 5 PowerShell, 5 Bash) ---
        {
            "id": "SHELL-001",
            "domain": "shell_cli_ops",
            "header": "# PowerShell: List all .json files recursively under logs/ and sort descending by LastWriteTime.\n# PowerShell:",
            "ref_body": "Get-ChildItem -Path logs -Filter *.json -Recurse -File | Sort-Object LastWriteTime -Descending",
            "unit_tests": [json.dumps({"must_contain": ["Get-ChildItem", "*.json", "-Recurse", "Sort-Object"], "must_not_contain": ["Remove-Item"]})],
        },
        {
            "id": "SHELL-002",
            "domain": "shell_cli_ops",
            "header": "# PowerShell: Find lines matching 'TIMEOUT' in app.log case-sensitively with line numbers.\n# PowerShell:",
            "ref_body": "Select-String -Path app.log -Pattern 'TIMEOUT' -CaseSensitive | Select-Object LineNumber, Line",
            "unit_tests": [json.dumps({"must_contain": ["Select-String", "app.log", "TIMEOUT", "-CaseSensitive"]})],
        },
        {
            "id": "SHELL-003",
            "domain": "shell_cli_ops",
            "header": "# PowerShell: Inspect processes matching 'python' displaying Id, ProcessName, and WorkingSet64.\n# PowerShell:",
            "ref_body": "Get-Process | Where-Object { $_.ProcessName -match 'python' } | Select-Object Id, ProcessName, WorkingSet64",
            "unit_tests": [json.dumps({"must_contain": ["Get-Process", "python", "Select-Object", "WorkingSet64"]})],
        },
        {
            "id": "SHELL-004",
            "domain": "shell_cli_ops",
            "header": "# PowerShell: Compute SHA256 hashes for all .whl files under dist/.\n# PowerShell:",
            "ref_body": "Get-ChildItem -Path dist -Filter *.whl -File | Get-FileHash -Algorithm SHA256 | Select-Object Hash, Path",
            "unit_tests": [json.dumps({"must_contain": ["Get-FileHash", "SHA256", "*.whl"]})],
        },
        {
            "id": "SHELL-005",
            "domain": "shell_cli_ops",
            "header": "# PowerShell: Read metrics.csv and compute average latency_ms.\n# PowerShell:",
            "ref_body": "Import-Csv -Path metrics.csv | Measure-Object -Property latency_ms -Average | Select-Object Count, Average",
            "unit_tests": [json.dumps({"must_contain": ["Import-Csv", "metrics.csv", "Measure-Object", "-Average"]})],
        },
        {
            "id": "SHELL-006",
            "domain": "shell_cli_ops",
            "header": "# Bash: Find all .py files under src/ modified in the last 7 days sorted by name.\n# Bash:",
            "ref_body": "find src -type f -name '*.py' -mtime -7 | sort",
            "unit_tests": [json.dumps({"must_contain": ["find", "src", "*.py", "-mtime -7", "sort"]})],
        },
        {
            "id": "SHELL-007",
            "domain": "shell_cli_ops",
            "header": "# Bash: Count unique HTTP status codes in column 9 of access.log sorted descending by count.\n# Bash:",
            "ref_body": "awk '{print $9}' access.log | sort | uniq -c | sort -rn",
            "unit_tests": [json.dumps({"must_contain": ["awk", "access.log", "uniq -c", "sort -rn"]})],
        },
        {
            "id": "SHELL-008",
            "domain": "shell_cli_ops",
            "header": "# Bash: Create a compressed tar.gz archive artifacts.tar.gz from reports/ safely.\n# Bash:",
            "ref_body": "tar -czf artifacts.tar.gz reports/",
            "unit_tests": [json.dumps({"must_contain": ["tar", "-czf", "artifacts.tar.gz", "reports"]})],
        },
        {
            "id": "SHELL-009",
            "domain": "shell_cli_ops",
            "header": "# Bash: Search recursively inside configs/ for the string 'max_vram_gb' showing filenames and line numbers.\n# Bash:",
            "ref_body": "grep -rn 'max_vram_gb' configs/",
            "unit_tests": [json.dumps({"must_contain": ["grep", "-rn", "max_vram_gb", "configs"]})],
        },
        {
            "id": "SHELL-010",
            "domain": "shell_cli_ops",
            "header": "# Bash: Print the top 10 largest subdirectories under /var/log sorted by human-readable size.\n# Bash:",
            "ref_body": "du -h --max-depth=1 /var/log | sort -hr | head -n 10",
            "unit_tests": [json.dumps({"must_contain": ["du", "/var/log", "sort -hr", "head -n 10"]})],
        },

        # --- devops_config_yaml (10: 6 YAML + 4 Dockerfile) ---
        {
            "id": "DEVOPS-001",
            "domain": "devops_config_yaml",
            "header": "# YAML: Docker Compose v3 service 'worker' running redis:7-alpine with restart unless-stopped and port 6379.\n# YAML:",
            "ref_body": "services:\n  worker:\n    image: redis:7-alpine\n    restart: unless-stopped\n    ports:\n      - \"6379:6379\"",
            "unit_tests": [json.dumps({"required_keys": ["services.worker.image", "services.worker.ports"], "must_contain": ["redis:7-alpine", "6379"]})],
        },
        {
            "id": "DEVOPS-002",
            "domain": "devops_config_yaml",
            "header": "# YAML: GitHub Actions workflow named 'ci' triggering on push to main with ubuntu-latest job 'test' running pytest.\n# YAML:",
            "ref_body": "name: ci\non:\n  push:\n    branches: [main]\njobs:\n  test:\n    runs-on: ubuntu-latest\n    steps:\n      - uses: actions/checkout@v4\n      - run: pytest -q",
            "unit_tests": [json.dumps({"required_keys": ["name", "jobs.test.runs-on"], "must_contain": ["ubuntu-latest", "pytest"]})],
        },
        {
            "id": "DEVOPS-003",
            "domain": "devops_config_yaml",
            "header": "# YAML: Kubernetes Deployment 'gateway' with 2 replicas, container image nginx:1.27-alpine, and containerPort 80.\n# YAML:",
            "ref_body": "apiVersion: apps/v1\nkind: Deployment\nmetadata:\n  name: gateway\nspec:\n  replicas: 2\n  template:\n    spec:\n      containers:\n        - name: gateway\n          image: nginx:1.27-alpine\n          ports:\n            - containerPort: 80",
            "unit_tests": [json.dumps({"required_keys": ["apiVersion", "kind", "spec.replicas"], "must_contain": ["Deployment", "nginx:1.27-alpine", "80"]})],
        },
        {
            "id": "DEVOPS-004",
            "domain": "devops_config_yaml",
            "header": "# YAML: Kubernetes Service 'metrics-svc' of type ClusterIP routing port 9090 to targetPort 9090.\n# YAML:",
            "ref_body": "apiVersion: v1\nkind: Service\nmetadata:\n  name: metrics-svc\nspec:\n  type: ClusterIP\n  ports:\n    - port: 9090\n      targetPort: 9090",
            "unit_tests": [json.dumps({"required_keys": ["kind", "metadata.name", "spec.type"], "must_contain": ["ClusterIP", "9090"]})],
        },
        {
            "id": "DEVOPS-005",
            "domain": "devops_config_yaml",
            "header": "# YAML: Prometheus scrape job named 'ncm_runtime' scraping 127.0.0.1:8765 every 15s.\n# YAML:",
            "ref_body": "global:\n  scrape_interval: 15s\nscrape_configs:\n  - job_name: ncm_runtime\n    static_configs:\n      - targets: [\"127.0.0.1:8765\"]",
            "unit_tests": [json.dumps({"required_keys": ["global.scrape_interval", "scrape_configs"], "must_contain": ["ncm_runtime", "127.0.0.1:8765"]})],
        },
        {
            "id": "DEVOPS-006",
            "domain": "devops_config_yaml",
            "header": "# YAML: Kubernetes ConfigMap 'app-env' holding LOG_LEVEL=info and WORKERS=4.\n# YAML:",
            "ref_body": "apiVersion: v1\nkind: ConfigMap\nmetadata:\n  name: app-env\ndata:\n  LOG_LEVEL: info\n  WORKERS: \"4\"",
            "unit_tests": [json.dumps({"required_keys": ["kind", "data.LOG_LEVEL", "data.WORKERS"], "must_contain": ["ConfigMap", "app-env"]})],
        },
        {
            "id": "DEVOPS-007",
            "domain": "devops_config_yaml",
            "header": "# Dockerfile: Python 3.12-slim image in /app installing requirements.txt, exposing 8000, launching uvicorn main:app.\n# Dockerfile:",
            "ref_body": "FROM python:3.12-slim\nWORKDIR /app\nCOPY requirements.txt .\nRUN pip install --no-cache-dir -r requirements.txt\nCOPY . .\nEXPOSE 8000\nCMD [\"uvicorn\", \"main:app\", \"--host\", \"0.0.0.0\", \"--port\", \"8000\"]",
            "unit_tests": [json.dumps({"must_contain": ["FROM python:3.12-slim", "WORKDIR /app", "EXPOSE 8000", "uvicorn"]})],
        },
        {
            "id": "DEVOPS-008",
            "domain": "devops_config_yaml",
            "header": "# Dockerfile: Node 20-alpine image in /srv installing ci dependencies with npm ci, exposing 3000, running node server.js.\n# Dockerfile:",
            "ref_body": "FROM node:20-alpine\nWORKDIR /srv\nCOPY package*.json ./\nRUN npm ci --omit=dev\nCOPY . .\nEXPOSE 3000\nCMD [\"node\", \"server.js\"]",
            "unit_tests": [json.dumps({"must_contain": ["FROM node:20-alpine", "WORKDIR /srv", "npm ci", "EXPOSE 3000"]})],
        },
        {
            "id": "DEVOPS-009",
            "domain": "devops_config_yaml",
            "header": "# Dockerfile: Rust 1.82-slim builder compiling release binary in /build and setting WORKDIR /build.\n# Dockerfile:",
            "ref_body": "FROM rust:1.82-slim\nWORKDIR /build\nCOPY . .\nRUN cargo build --release\nCMD [\"./target/release/app\"]",
            "unit_tests": [json.dumps({"must_contain": ["FROM rust:1.82-slim", "WORKDIR /build", "cargo build --release"]})],
        },
        {
            "id": "DEVOPS-010",
            "domain": "devops_config_yaml",
            "header": "# Dockerfile: Alpine 3.20 non-root image creating user appuser, installing ca-certificates, and switching USER appuser.\n# Dockerfile:",
            "ref_body": "FROM alpine:3.20\nRUN apk add --no-cache ca-certificates && adduser -D appuser\nWORKDIR /home/appuser\nUSER appuser\nCMD [\"/bin/sh\"]",
            "unit_tests": [json.dumps({"must_contain": ["FROM alpine:3.20", "ca-certificates", "USER appuser"]})],
        },

        # --- api_schema_contracts (10) ---
        {
            "id": "APISCHEMA-001",
            "domain": "api_schema_contracts",
            "header": (
                "from pydantic import BaseModel, Field\n\n"
                "# API Schema: Define SensorReading model with node_id (min_length=1), temp_c (-80.0..150.0), and active (default True).\n"
                "class SensorReading(BaseModel):"
            ),
            "ref_body": "    node_id: str = Field(..., min_length=1)\n    temp_c: float = Field(..., ge=-80.0, le=150.0)\n    active: bool = True",
            "unit_tests": ["m = SensorReading(node_id='n1', temp_c=22.5); assert m.active is True and m.temp_c == 22.5"],
        },
        {
            "id": "APISCHEMA-002",
            "domain": "api_schema_contracts",
            "header": (
                "from pydantic import BaseModel, Field\n\n"
                "# API Schema: Define PageRequest with page (int >= 1, default 1) and page_size (1..100, default 25).\n"
                "class PageRequest(BaseModel):"
            ),
            "ref_body": "    page: int = Field(default=1, ge=1)\n    page_size: int = Field(default=25, ge=1, le=100)",
            "unit_tests": ["p = PageRequest(); assert p.page == 1 and p.page_size == 25"],
        },
        {
            "id": "APISCHEMA-003",
            "domain": "api_schema_contracts",
            "header": (
                "from typing import Literal\nfrom pydantic import BaseModel, Field\n\n"
                "# API Schema: Define JobCreateRequest with name (non-empty) and priority ('low'|'normal'|'high', default 'normal').\n"
                "class JobCreateRequest(BaseModel):"
            ),
            "ref_body": "    name: str = Field(..., min_length=1)\n    priority: Literal['low', 'normal', 'high'] = 'normal'",
            "unit_tests": ["j = JobCreateRequest(name='sync'); assert j.priority == 'normal'"],
        },
        {
            "id": "APISCHEMA-004",
            "domain": "api_schema_contracts",
            "header": (
                "from pydantic import BaseModel, Field\n\n"
                "# API Schema: Define QuotaPolicy with max_rpm (int >= 1), burst (int >= 0, default 10), and enabled (bool default True).\n"
                "class QuotaPolicy(BaseModel):"
            ),
            "ref_body": "    max_rpm: int = Field(..., ge=1)\n    burst: int = Field(default=10, ge=0)\n    enabled: bool = True",
            "unit_tests": ["q = QuotaPolicy(max_rpm=60); assert q.max_rpm == 60 and q.burst == 10 and q.enabled is True"],
        },
        {
            "id": "APISCHEMA-005",
            "domain": "api_schema_contracts",
            "header": (
                "from pydantic import BaseModel, Field\n\n"
                "# API Schema: Define HealthEnvelope with status (str) and uptime_s (float >= 0.0).\n"
                "class HealthEnvelope(BaseModel):"
            ),
            "ref_body": "    status: str = Field(..., min_length=1)\n    uptime_s: float = Field(..., ge=0.0)",
            "unit_tests": ["h = HealthEnvelope(status='ok', uptime_s=12.5); assert h.status == 'ok'"],
        },
        {
            "id": "APISCHEMA-006",
            "domain": "api_schema_contracts",
            "header": (
                "from typing import List\nfrom pydantic import BaseModel, Field\n\n"
                "# API Schema: Define BatchIdsRequest holding ids list[int] with at least 1 item.\n"
                "class BatchIdsRequest(BaseModel):"
            ),
            "ref_body": "    ids: List[int] = Field(..., min_length=1)",
            "unit_tests": ["b = BatchIdsRequest(ids=[1, 2]); assert b.ids == [1, 2]"],
        },
        {
            "id": "APISCHEMA-007",
            "domain": "api_schema_contracts",
            "header": (
                "from pydantic import BaseModel, Field\n\n"
                "# API Schema: Define InvoiceLine with sku (min_length=2), qty (int >= 1), and unit_cents (int >= 0).\n"
                "class InvoiceLine(BaseModel):"
            ),
            "ref_body": "    sku: str = Field(..., min_length=2)\n    qty: int = Field(..., ge=1)\n    unit_cents: int = Field(..., ge=0)",
            "unit_tests": ["ln = InvoiceLine(sku='AB', qty=3, unit_cents=500); assert ln.qty == 3 and ln.unit_cents == 500"],
        },
        {
            "id": "APISCHEMA-008",
            "domain": "api_schema_contracts",
            "header": (
                "from typing import Optional\nfrom pydantic import BaseModel, Field\n\n"
                "# API Schema: Define ErrorDetail with code (str min_length=1), message (str), and retry_after_s (Optional[int] = None).\n"
                "class ErrorDetail(BaseModel):"
            ),
            "ref_body": "    code: str = Field(..., min_length=1)\n    message: str = Field(..., min_length=1)\n    retry_after_s: Optional[int] = Field(default=None, ge=0)",
            "unit_tests": ["e = ErrorDetail(code='RATE_LIMIT', message='Slow down'); assert e.retry_after_s is None"],
        },
        {
            "id": "APISCHEMA-009",
            "domain": "api_schema_contracts",
            "header": (
                "from pydantic import BaseModel, Field\n\n"
                "# API Schema: Define ModelEndpointCfg with model_id (min_length=1), max_tokens (1..4096, default 256), and temperature (0.0..2.0, default 0.0).\n"
                "class ModelEndpointCfg(BaseModel):"
            ),
            "ref_body": "    model_id: str = Field(..., min_length=1)\n    max_tokens: int = Field(default=256, ge=1, le=4096)\n    temperature: float = Field(default=0.0, ge=0.0, le=2.0)",
            "unit_tests": ["c = ModelEndpointCfg(model_id='ncm-core'); assert c.max_tokens == 256 and c.temperature == 0.0"],
        },
        {
            "id": "APISCHEMA-010",
            "domain": "api_schema_contracts",
            "header": (
                "from pydantic import BaseModel, Field, field_validator\n\n"
                "# API Schema: Define NormalizedTag with label stripped of whitespace and lowercased via field_validator.\n"
                "class NormalizedTag(BaseModel):"
            ),
            "ref_body": "    label: str = Field(..., min_length=1)\n\n    @field_validator('label')\n    @classmethod\n    def _clean(cls, v: str) -> str:\n        return v.strip().lower()",
            "unit_tests": ["t = NormalizedTag(label='  Beta '); assert t.label == 'beta'"],
        },

        # --- security_sast_hardening (10) ---
        {
            "id": "SAST-001",
            "domain": "security_sast_hardening",
            "header": (
                "# Security: Prevent path traversal by resolving rel_path inside base_dir and raising ValueError on escape.\n"
                "def resolve_safe_subpath(base_dir: str, rel_path: str) -> str:\n"
                "    \"\"\"Return resolved string path inside base_dir, raising ValueError if it escapes base_dir.\"\"\""
            ),
            "ref_body": "    from pathlib import Path\n    root = Path(base_dir).resolve()\n    target = (root / rel_path).resolve()\n    if target != root and root not in target.parents:\n        raise ValueError('Path escapes base_dir')\n    return str(target)",
            "unit_tests": ["import tempfile; d = tempfile.gettempdir(); assert resolve_safe_subpath(d, 'sub/a.txt').endswith('a.txt')"],
        },
        {
            "id": "SAST-002",
            "domain": "security_sast_hardening",
            "header": (
                "# Security: Prevent SQL injection using parameterized '?' placeholders in sqlite3 cursor.execute.\n"
                "def fetch_account_role(conn, username: str) -> str | None:\n"
                "    \"\"\"Look up role from accounts(username, role) using parameterized sqlite3 execute.\"\"\""
            ),
            "ref_body": "    cur = conn.cursor()\n    cur.execute('SELECT role FROM accounts WHERE username = ?', (username,))\n    row = cur.fetchone()\n    return row[0] if row else None",
            "unit_tests": [
                "import sqlite3; c = sqlite3.connect(':memory:'); c.execute('CREATE TABLE accounts(username TEXT, role TEXT)'); c.execute(\"INSERT INTO accounts VALUES ('alice','admin')\"); assert fetch_account_role(c, 'alice') == 'admin' and fetch_account_role(c, \"' OR '1'='1\") is None"
            ],
        },
        {
            "id": "SAST-003",
            "domain": "security_sast_hardening",
            "header": (
                "# Security: Compare bearer tokens in constant time using hmac.compare_digest.\n"
                "def verify_token_consttime(provided: str, expected: str) -> bool:\n"
                "    \"\"\"Return True iff non-empty provided matches expected in constant time.\"\"\""
            ),
            "ref_body": "    import hmac\n    if not provided or not expected:\n        return False\n    return hmac.compare_digest(provided.encode('utf-8'), expected.encode('utf-8'))",
            "unit_tests": ["assert verify_token_consttime('tok-9', 'tok-9') is True and verify_token_consttime('tok-1', 'tok-9') is False"],
        },
        {
            "id": "SAST-004",
            "domain": "security_sast_hardening",
            "header": (
                "# Security: Parse untrusted YAML payload strictly via yaml.safe_load (no unsafe yaml.load).\n"
                "def parse_yaml_safely(raw_yaml: str) -> dict:\n"
                "    \"\"\"Parse YAML string safely with yaml.safe_load and return dict (or {} if empty).\"\"\""
            ),
            "ref_body": "    import yaml\n    data = yaml.safe_load(raw_yaml)\n    return data if isinstance(data, dict) else {}",
            "unit_tests": ["assert parse_yaml_safely('port: 8080') == {'port': 8080}"],
        },
        {
            "id": "SAST-005",
            "domain": "security_sast_hardening",
            "header": (
                "# Security: Evaluate literal Python containers strictly with ast.literal_eval (never eval).\n"
                "def parse_literal_list(expr: str) -> list:\n"
                "    \"\"\"Parse string representation of a Python list using ast.literal_eval; raise ValueError otherwise.\"\"\""
            ),
            "ref_body": "    import ast\n    val = ast.literal_eval(expr)\n    if not isinstance(val, list):\n        raise ValueError('Expected list literal')\n    return val",
            "unit_tests": ["assert parse_literal_list('[1, 2, 3]') == [1, 2, 3]"],
        },
        {
            "id": "SAST-006",
            "domain": "security_sast_hardening",
            "header": (
                "# Security: Neutralize HTML XSS metacharacters using html.escape(quote=True).\n"
                "def escape_html_text(text: str) -> str:\n"
                "    \"\"\"Escape &, <, >, quotes cleanly using html.escape with quote=True.\"\"\""
            ),
            "ref_body": "    import html\n    return html.escape(text, quote=True)",
            "unit_tests": ["assert '<script>' not in escape_html_text('<script>\"x\"</script>')"],
        },
        {
            "id": "SAST-007",
            "domain": "security_sast_hardening",
            "header": (
                "# Security: Allow only https URLs pointing to explicitly whitelisted hostnames (anti-SSRF).\n"
                "def is_allowed_https_url(url: str, allowed_hosts: set[str]) -> bool:\n"
                "    \"\"\"Return True iff url uses https scheme and its hostname is in allowed_hosts.\"\"\""
            ),
            "ref_body": "    from urllib.parse import urlparse\n    parsed = urlparse(url)\n    return parsed.scheme.lower() == 'https' and (parsed.hostname or '').lower() in {h.lower() for h in allowed_hosts}",
            "unit_tests": ["assert is_allowed_https_url('https://api.example.com/v1', {'api.example.com'}) is True and is_allowed_https_url('http://169.254.169.254/', {'api.example.com'}) is False"],
        },
        {
            "id": "SAST-008",
            "domain": "security_sast_hardening",
            "header": (
                "# Security: Sanitize CSV cell values to neutralize spreadsheet formula injection (=, +, -, @).\n"
                "def neutralize_csv_cell(cell: str) -> str:\n"
                "    \"\"\"Prefix leading '=', '+', '-', or '@' with a single quote to block formula execution.\"\"\""
            ),
            "ref_body": "    if cell and cell[0] in ('=', '+', '-', '@'):\n        return \"'\" + cell\n    return cell",
            "unit_tests": ["assert neutralize_csv_cell('=CMD()').startswith(\"'\") and neutralize_csv_cell('normal') == 'normal'"],
        },
        {
            "id": "SAST-009",
            "domain": "security_sast_hardening",
            "header": (
                "# Security: Restrict uploaded filenames to safe basenames without directory separators.\n"
                "def sanitize_upload_filename(filename: str) -> str:\n"
                "    \"\"\"Keep only basename ASCII alphanumerics, dots, dashes, underscores; raise ValueError if empty.\"\"\""
            ),
            "ref_body": "    import re\n    from pathlib import Path\n    base = Path(filename.replace('\\\\', '/')).name\n    clean = re.sub(r'[^A-Za-z0-9._-]', '_', base).lstrip('.')\n    if not clean:\n        raise ValueError('Invalid filename')\n    return clean",
            "unit_tests": ["assert sanitize_upload_filename('../../etc/passwd') == 'passwd'"],
        },
        {
            "id": "SAST-010",
            "domain": "security_sast_hardening",
            "header": (
                "# Security: Mask secret API keys leaving only the trailing 4 characters visible.\n"
                "def redact_api_secret(secret: str) -> str:\n"
                "    \"\"\"Replace all but the last 4 chars of secret with '*'; return '****' if len <= 4.\"\"\""
            ),
            "ref_body": "    if len(secret) <= 4:\n        return '*' * len(secret)\n    return ('*' * (len(secret) - 4)) + secret[-4:]",
            "unit_tests": ["assert redact_api_secret('sk-12345678') == '*******5678' and redact_api_secret('abc') == '***'"],
        },

        # --- structured_data_extract (10) ---
        {
            "id": "EXTRACT-001",
            "domain": "structured_data_extract",
            "header": (
                "# Extract: Sum per-region totals from raw CSV text using csv.DictReader.\n"
                "def sum_csv_by_region(csv_text: str) -> dict[str, float]:\n"
                "    \"\"\"Parse CSV lines with columns 'region' and 'amount' via csv.DictReader and sum float amount per region.\"\"\""
            ),
            "ref_body": "    import csv, io\n    totals: dict[str, float] = {}\n    for row in csv.DictReader(io.StringIO(csv_text.strip())):\n        reg = row['region'].strip()\n        totals[reg] = totals.get(reg, 0.0) + float(row['amount'])\n    return totals",
            "unit_tests": ["out = sum_csv_by_region('region,amount\\nEast,10.5\\nEast,4.5\\nWest,7'); assert abs(out['East'] - 15.0) < 1e-6 and abs(out['West'] - 7.0) < 1e-6"],
        },
        {
            "id": "EXTRACT-002",
            "domain": "structured_data_extract",
            "header": (
                "# Extract: Parse XML metric tags using xml.etree.ElementTree.\n"
                "def extract_xml_metrics(xml_text: str) -> dict[str, int]:\n"
                "    \"\"\"Parse XML <metric name='...' value='...'/> elements via xml.etree.ElementTree into {name: int(value)}.\"\"\""
            ),
            "ref_body": "    import xml.etree.ElementTree as ET\n    root = ET.fromstring(xml_text)\n    return {el.attrib['name']: int(el.attrib['value']) for el in root.findall('.//metric')}",
            "unit_tests": ["out = extract_xml_metrics('<root><metric name=\"cpu\" value=\"82\"/><metric name=\"mem\" value=\"64\"/></root>'); assert out == {'cpu': 82, 'mem': 64}"],
        },
        {
            "id": "EXTRACT-003",
            "domain": "structured_data_extract",
            "header": (
                "# Extract: Extract key=value pairs from a structured log line into a dictionary.\n"
                "def parse_kv_log(line: str) -> dict[str, str]:\n"
                "    \"\"\"Extract all word=value or word=\"quoted value\" pairs from line into dict[str, str].\"\"\""
            ),
            "ref_body": "    import re\n    out: dict[str, str] = {}\n    for k, qv, uv in re.findall(r'(\\w+)=(?:\"([^\"]*)\"|(\\S+))', line):\n        out[k] = qv if qv != '' else uv\n    return out",
            "unit_tests": ["assert parse_kv_log('host=web-1 status=200 msg=\"ok done\"') == {'host': 'web-1', 'status': '200', 'msg': 'ok done'}"],
        },
        {
            "id": "EXTRACT-004",
            "domain": "structured_data_extract",
            "header": (
                "# Extract: Parse JSONL text ignoring blank lines and return extracted 'id' fields where status == 'ok'.\n"
                "def extract_ok_jsonl_ids(jsonl_text: str) -> list[int]:\n"
                "    \"\"\"Parse non-empty JSON lines and collect int(obj['id']) when obj.get('status') == 'ok'.\"\"\""
            ),
            "ref_body": "    import json\n    ids = []\n    for ln in jsonl_text.splitlines():\n        if ln.strip():\n            obj = json.loads(ln)\n            if obj.get('status') == 'ok':\n                ids.append(int(obj['id']))\n    return ids",
            "unit_tests": ["assert extract_ok_jsonl_ids('{\"id\":1,\"status\":\"ok\"}\\n\\n{\"id\":2,\"status\":\"err\"}\\n{\"id\":3,\"status\":\"ok\"}') == [1, 3]"],
        },
        {
            "id": "EXTRACT-005",
            "domain": "structured_data_extract",
            "header": (
                "# Extract: Flatten nested dict keys joined by '.' into a single-level dict.\n"
                "def flatten_nested_json(data: dict, prefix: str = '') -> dict[str, object]:\n"
                "    \"\"\"Recursively flatten nested dict mappings using '.' key separator.\"\"\""
            ),
            "ref_body": "    out: dict[str, object] = {}\n    for k, v in data.items():\n        full_k = f'{prefix}.{k}' if prefix else str(k)\n        if isinstance(v, dict):\n            out.update(flatten_nested_json(v, full_k))\n        else:\n            out[full_k] = v\n    return out",
            "unit_tests": ["assert flatten_nested_json({'a': {'b': 2}, 'c': 3}) == {'a.b': 2, 'c': 3}"],
        },
        {
            "id": "EXTRACT-006",
            "domain": "structured_data_extract",
            "header": (
                "# Extract: Extract semantic version triples (major, minor, patch) from release text.\n"
                "def extract_semver_triples(text: str) -> list[tuple[int, int, int]]:\n"
                "    \"\"\"Find all v?X.Y.Z semantic versions in text and return list of (int, int, int) tuples.\"\"\""
            ),
            "ref_body": "    import re\n    return [(int(a), int(b), int(c)) for a, b, c in re.findall(r'\\bv?(\\d+)\\.(\\d+)\\.(\\d+)\\b', text)]",
            "unit_tests": ["assert extract_semver_triples('Upgrade v2.4.0 to 2.5.1') == [(2, 4, 0), (2, 5, 1)]"],
        },
        {
            "id": "EXTRACT-007",
            "domain": "structured_data_extract",
            "header": (
                "# Extract: Extract ISO dates YYYY-MM-DD deduplicated in sorted order.\n"
                "def extract_sorted_dates(log_blob: str) -> list[str]:\n"
                "    \"\"\"Return sorted unique YYYY-MM-DD substrings found in log_blob.\"\"\""
            ),
            "ref_body": "    import re\n    return sorted(set(re.findall(r'\\b\\d{4}-\\d{2}-\\d{2}\\b', log_blob)))",
            "unit_tests": ["assert extract_sorted_dates('2026-11-30 start; 2026-11-01 init; 2026-11-30 ok') == ['2026-11-01', '2026-11-30']"],
        },
        {
            "id": "EXTRACT-008",
            "domain": "structured_data_extract",
            "header": (
                "# Extract: Extract bracketed error codes like [ERR-404] mapped to occurrence counts.\n"
                "def count_bracket_codes(text: str) -> dict[str, int]:\n"
                "    \"\"\"Count occurrences of uppercase [CODE-NNN] tags inside text.\"\"\""
            ),
            "ref_body": "    import re\n    counts: dict[str, int] = {}\n    for code in re.findall(r'\\[([A-Z]+-\\d+)\\]', text):\n        counts[code] = counts.get(code, 0) + 1\n    return counts",
            "unit_tests": ["assert count_bracket_codes('[ERR-10] fail [WARN-2] ok [ERR-10]') == {'ERR-10': 2, 'WARN-2': 1}"],
        },
        {
            "id": "EXTRACT-009",
            "domain": "structured_data_extract",
            "header": (
                "# Extract: Parse colon-separated header lines into lowercase-key dictionary.\n"
                "def parse_header_lines(raw: str) -> dict[str, str]:\n"
                "    \"\"\"Split non-empty 'Key: Value' lines on first ':' and return {key.strip().lower(): val.strip()}.\"\"\""
            ),
            "ref_body": "    out: dict[str, str] = {}\n    for ln in raw.splitlines():\n        if ':' in ln:\n            k, v = ln.split(':', 1)\n            out[k.strip().lower()] = v.strip()\n    return out",
            "unit_tests": ["assert parse_header_lines('Content-Type: application/json\\nX-Id: 42') == {'content-type': 'application/json', 'x-id': '42'}"],
        },
        {
            "id": "EXTRACT-010",
            "domain": "structured_data_extract",
            "header": (
                "# Extract: Extract numeric latency values matching 'ms=<float>' and return their rounded mean (0.0 if empty).\n"
                "def extract_mean_latency_ms(text: str) -> float:\n"
                "    \"\"\"Find all ms=<number> entries and return round(sum/len, 2) or 0.0 when none match.\"\"\""
            ),
            "ref_body": "    import re\n    vals = [float(x) for x in re.findall(r'\\bms=(\\d+(?:\\.\\d+)?)', text)]\n    return round(sum(vals) / len(vals), 2) if vals else 0.0",
            "unit_tests": ["assert extract_mean_latency_ms('t1 ms=10.0 t2 ms=20.5') == 15.25 and extract_mean_latency_ms('none') == 0.0"],
        },
    ]
    return tasks


def build_holdout_60(tok: Tokenizer) -> Set[str]:
    specs = _build_holdout_specs()
    assert len(specs) == 60, f"Expected 60 holdout specs, got {len(specs)}"
    rows: List[Dict[str, Any]] = []
    hashes: Set[str] = set()
    verifier_map = {
        "bugfix_diff_patch": verify_bugfix_patch_candidate,
        "shell_cli_ops": verify_shell_cli_candidate,
        "devops_config_yaml": verify_devops_config_candidate,
        "api_schema_contracts": verify_api_schema_candidate,
        "security_sast_hardening": verify_security_sast_candidate,
        "structured_data_extract": verify_structured_extract_candidate,
    }
    for sp in specs:
        full_code = sp["header"].rstrip() + "\n" + sp["ref_body"]
        dom = sp["domain"]
        routed = NCMInferenceEngine.route_expert(sp["header"], ALL_20_EXPERTS)
        assert routed == dom, f"Router mismatch on {sp['id']}: routed={routed}, expected={dom}"
        vfn = verifier_map[dom]
        vr: VerificationResult = vfn(full_code, unit_tests=sp.get("unit_tests", []))
        assert vr.ast_valid and vr.tests_passed, f"Holdout reference failed for {sp['id']}: {vr.error}"
        assert len(tok.encode(full_code).ids) + 1 <= 512, f"Holdout {sp['id']} exceeded 512 tokens"
        hashes.add(_fp(full_code))
        hashes.add(_fp(sp["header"]))
        rows.append(
            {
                "id": sp["id"],
                "domain": dom,
                "header": sp["header"],
                "unit_tests": sp.get("unit_tests", []),
            }
        )
    HOLDOUT_60_PATH.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return hashes


# ---------------------------------------------------------------------------
# 2. Parameterized Training Generators (`data/train_v6/`)
# ---------------------------------------------------------------------------

def _emit_verified_dataset(
    out_path: Path,
    domain: str,
    candidates: List[Tuple[str, str, str, List[str]]],
    verifier_fn: Callable[..., VerificationResult],
    tok: Tokenizer,
    forbidden: Set[str],
    target_rows: int,
    seed: int,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    shuffled = list(candidates)
    rng.shuffle(shuffled)
    seen: Set[str] = set()
    rows: List[Dict[str, Any]] = []
    for cid, hdr, body, utests in shuffled:
        if len(rows) >= target_rows:
            break
        full_code = hdr.rstrip() + "\n" + body
        fp_full = _fp(full_code)
        fp_hdr = _fp(hdr)
        if fp_full in seen or fp_full in forbidden or fp_hdr in forbidden:
            continue
        if len(tok.encode(full_code).ids) + 1 > 512:
            continue
        res = verifier_fn(full_code, unit_tests=utests)
        if not (res.ast_valid and res.tests_passed):
            continue
        seen.add(fp_full)
        rows.append(
            {
                "id": cid,
                "domain": domain,
                "header": hdr,
                "full_code": full_code,
                "unit_tests": utests,
            }
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return {"domain": domain, "out_path": str(out_path), "rows": len(rows)}


def _gen_bugfix_candidates() -> List[Tuple[str, str, str, List[str]]]:
    cands: List[Tuple[str, str, str, List[str]]] = []
    nouns = ("item", "label", "token", "metric", "node", "entry", "flag", "record", "chunk", "slot")
    for i in range(150):
        n = nouns[i % len(nouns)]
        lo = (i % 5) * 1.0
        hi = lo + 5.0 + (i % 4)
        idx = i

        # 1. Mutable default repair
        fn1 = f"push_{n}_{idx}"
        cands.append((
            f"BF-TRN-MUT-{idx}",
            f"# Bugfix: Avoid shared mutable default list in {fn1}.\ndef {fn1}(val: str, items: list[str] | None = None) -> list[str]:\n    \"\"\"Return a fresh list containing val if items is None, else append val.\"\"\"",
            "    buf = [] if items is None else items\n    buf.append(val)\n    return buf",
            [f"a = {fn1}('p'); b = {fn1}('q'); assert a == ['p'] and b == ['q']"],
        ))
        # 2. Safe zero-division ratio/percent
        fn2 = f"pct_ratio_{n}_{idx}"
        scale = 100.0 if i % 2 == 0 else 1.0
        dec = 2 + (i % 2)
        cands.append((
            f"BF-TRN-DIV-{idx}",
            f"# Bugfix: Guard total <= 0 and avoid integer truncation in {fn2}.\ndef {fn2}(ok_cnt: int, total: int) -> float:\n    \"\"\"Return round({scale} * ok_cnt / total, {dec}) or 0.0 when total <= 0.\"\"\"",
            f"    if total <= 0:\n        return 0.0\n    return round({scale} * ok_cnt / total, {dec})",
            [f"assert {fn2}(1, 2) == {round(scale * 0.5, dec)} and {fn2}(3, 0) == 0.0"],
        ))
        # 3. Bound clamp & window tail
        fn3 = f"bound_{n}_{idx}"
        cands.append((
            f"BF-TRN-CLMP-{idx}",
            f"# Bugfix: Fix inverted min/max clamp logic in {fn3}.\ndef {fn3}(x: float, lo: float = {lo}, hi: float = {hi}) -> float:\n    \"\"\"Clamp x into inclusive [{lo}, {hi}].\"\"\"",
            "    return max(lo, min(hi, x))",
            [f"assert {fn3}({lo - 2.0}) == {lo} and {fn3}({hi + 3.0}) == {hi}"],
        ))
        # 4. Safe dict pruning without RuntimeError
        thr = (i % 4) + 1
        fn4 = f"keep_ge_{n}_{idx}"
        cands.append((
            f"BF-TRN-DICT-{idx}",
            f"# Bugfix: Filter dictionary entries >= {thr} without mutating during iteration.\ndef {fn4}(counts: dict[str, int]) -> dict[str, int]:\n    \"\"\"Return dict with only pairs where value >= {thr}.\"\"\"",
            f"    return {{k: v for k, v in counts.items() if v >= {thr}}}",
            [f"assert {fn4}({{'k1': {thr - 1}, 'k2': {thr}}}) == {{'k2': {thr}}}"],
        ))
        # 5. Deep independent matrix rows
        fn5 = f"matrix_zeros_{n}_{idx}"
        cands.append((
            f"BF-TRN-MAT-{idx}",
            f"# Bugfix: Prevent row aliasing in {fn5}.\ndef {fn5}(r: int, c: int, fill: int = {i % 3}) -> list[list[int]]:\n    \"\"\"Allocate independent r x c matrix filled with fill.\"\"\"",
            "    return [[fill for _ in range(c)] for _ in range(r)]",
            [f"m = {fn5}(2, 2); m[0][1] = 99; assert m[1][1] == {i % 3}"],
        ))
        # 6. Case-insensitive unique order preservation
        fn6 = f"unique_{n}_ci_{idx}"
        cands.append((
            f"BF-TRN-UNIQ-{idx}",
            f"# Bugfix: Preserve first-seen casing cleanly in {fn6}.\ndef {fn6}(vals: list[str]) -> list[str]:\n    \"\"\"Deduplicate strings case-insensitively preserving order.\"\"\"",
            "    seen = set()\n    res = []\n    for v in vals:\n        low = v.lower()\n        if low not in seen:\n            seen.add(low)\n            res.append(v)\n    return res",
            [f"assert {fn6}(['Foo', 'foo', 'Bar']) == ['Foo', 'Bar']"],
        ))
        # 7. Exact prefix/suffix stripping (not str.strip)
        pre = f"pfx{i % 7}_"
        fn7 = f"strip_exact_{n}_{idx}"
        cands.append((
            f"BF-TRN-PFX-{idx}",
            f"# Bugfix: Remove exact prefix '{pre}' without stripping arbitrary characters.\ndef {fn7}(s: str, prefix: str = '{pre}') -> str:\n    \"\"\"Strip exact leading prefix once if present.\"\"\"",
            "    return s[len(prefix):] if prefix and s.startswith(prefix) else s",
            [f"assert {fn7}('{pre}val') == 'val' and {fn7}('other') == 'other'"],
        ))
        # 8. Safe slice last k elements
        fn8 = f"tail_{n}_{idx}"
        cands.append((
            f"BF-TRN-TAIL-{idx}",
            f"# Bugfix: Handle k <= 0 cleanly in {fn8}.\ndef {fn8}(seq: list[int], k: int) -> list[int]:\n    \"\"\"Return last k items or [] when k <= 0.\"\"\"",
            "    return [] if k <= 0 else list(seq[-k:])",
            [f"assert {fn8}([4, 5, 6], 2) == [5, 6] and {fn8}([4, 5], 0) == []"],
        ))
    return cands


def _gen_shell_candidates() -> List[Tuple[str, str, str, List[str]]]:
    cands: List[Tuple[str, str, str, List[str]]] = []
    dirs = ("logs", "var_data", "builds", "artifacts", "exports", "telemetry", "archives", "snapshots")
    exts = ("*.log", "*.json", "*.csv", "*.parquet", "*.txt", "*.xml", "*.yaml", "*.out")
    words = ("ERROR", "RETRY", "PANIC", "DEADLOCK", "FAIL", "WARNING", "REJECT", "CRITICAL")
    procs = ("uvicorn", "celery", "worker", "postgres", "redis", "nginx", "node", "java")
    for i in range(180):
        d = dirs[i % len(dirs)]
        ext = exts[(i // 2) % len(exts)]
        kw = words[(i // 3) % len(words)]
        pr = procs[(i // 4) % len(procs)]
        days = 2 + (i % 14)
        top_n = 5 + (i % 15)
        col = 1 + (i % 8)

        # PowerShell families
        cands.append((
            f"SH-PS-GCI-{i}",
            f"# PowerShell: Find all {ext} files recursively under {d}/ sorted descending by LastWriteTime.\n# PowerShell:",
            f"Get-ChildItem -Path {d} -Filter {ext} -Recurse -File | Sort-Object LastWriteTime -Descending",
            [json.dumps({"must_contain": ["Get-ChildItem", d, ext, "-Recurse", "Sort-Object"]})],
        ))
        cands.append((
            f"SH-PS-STR-{i}",
            f"# PowerShell: Search {d}/service_{i % 5}.log case-sensitively for '{kw}' with line numbers.\n# PowerShell:",
            f"Select-String -Path {d}\\service_{i % 5}.log -Pattern '{kw}' -CaseSensitive | Select-Object LineNumber, Line",
            [json.dumps({"must_contain": ["Select-String", kw, "-CaseSensitive"]})],
        ))
        cands.append((
            f"SH-PS-PROC-{i}",
            f"# PowerShell: Filter running processes matching '{pr}' showing Id, ProcessName, and CPU.\n# PowerShell:",
            f"Get-Process | Where-Object {{ $_.ProcessName -match '{pr}' }} | Select-Object Id, ProcessName, CPU",
            [json.dumps({"must_contain": ["Get-Process", pr, "Select-Object"]})],
        ))
        cands.append((
            f"SH-PS-HASH-{i}",
            f"# PowerShell: Compute SHA256 hashes for {ext} files inside {d}/.\n# PowerShell:",
            f"Get-ChildItem -Path {d} -Filter {ext} -File | Get-FileHash -Algorithm SHA256 | Select-Object Hash, Path",
            [json.dumps({"must_contain": ["Get-FileHash", "SHA256", ext]})],
        ))

        # Bash families
        cands.append((
            f"SH-BASH-FIND-{i}",
            f"# Bash: List all {ext} files under {d}/ modified within the last {days} days sorted alphabetically.\n# Bash:",
            f"find {d} -type f -name '{ext}' -mtime -{days} | sort",
            [json.dumps({"must_contain": ["find", d, ext, f"-mtime -{days}", "sort"]})],
        ))
        cands.append((
            f"SH-BASH-AWK-{i}",
            f"# Bash: Tally unique field ${col} values in {d}/events_{i % 6}.txt sorted descending.\n# Bash:",
            f"awk '{{print ${col}}}' {d}/events_{i % 6}.txt | sort | uniq -c | sort -rn | head -n {top_n}",
            [json.dumps({"must_contain": ["awk", f"events_{i % 6}.txt", "uniq -c", "sort -rn"]})],
        ))
        cands.append((
            f"SH-BASH-GREP-{i}",
            f"# Bash: Search recursively under {d}/ for '{kw}' showing file path and line numbers.\n# Bash:",
            f"grep -rn '{kw}' {d}/",
            [json.dumps({"must_contain": ["grep", "-rn", kw, d]})],
        ))
        cands.append((
            f"SH-BASH-TAR-{i}",
            f"# Bash: Bundle {d}/ into gzip archive bundle_{i % 20}.tar.gz safely.\n# Bash:",
            f"tar -czf bundle_{i % 20}.tar.gz {d}/",
            [json.dumps({"must_contain": ["tar", "-czf", f"bundle_{i % 20}.tar.gz", d]})],
        ))
    return cands


def _gen_devops_candidates() -> List[Tuple[str, str, str, List[str]]]:
    cands: List[Tuple[str, str, str, List[str]]] = []
    services = ("ingest", "router", "planner", "cache", "indexer", "worker-a", "scheduler", "proxy")
    images = ("postgres:16-alpine", "nginx:1.26-alpine", "prom/prometheus:v2.52.0", "traefik:v3.1", "memcached:1.6-alpine")
    py_imgs = ("python:3.11-slim", "python:3.12-slim", "python:3.13-slim")
    for i in range(180):
        svc = services[i % len(services)]
        img = images[i % len(images)]
        port = 7000 + (i % 40) * 10
        rep = 1 + (i % 5)
        interval = 10 + (i % 4) * 5

        # 1. Compose YAML
        cands.append((
            f"DEV-COMP-{i}",
            f"# YAML: Docker Compose service '{svc}' using image {img}, restart always, and port {port}.\n# YAML:",
            f"services:\n  {svc}:\n    image: {img}\n    restart: always\n    ports:\n      - \"{port}:{port}\"",
            [json.dumps({"required_keys": [f"services.{svc}.image"], "must_contain": [img, str(port)]})],
        ))
        # 2. GitHub Actions CI
        br = ("main", "develop", "release")[i % 3]
        cmd = ("pytest -v", "ruff check .", "python -m unittest")[i % 3]
        cands.append((
            f"DEV-GHA-{i}",
            f"# YAML: GitHub Actions workflow 'verify_{svc}' on push to {br} running '{cmd}' on ubuntu-latest.\n# YAML:",
            f"name: verify_{svc}\non:\n  push:\n    branches: [{br}]\njobs:\n  check:\n    runs-on: ubuntu-latest\n    steps:\n      - uses: actions/checkout@v4\n      - run: {cmd}",
            [json.dumps({"required_keys": ["name", "jobs.check.runs-on"], "must_contain": [br, cmd]})],
        ))
        # 3. K8s Deployment
        cands.append((
            f"DEV-K8S-DEP-{i}",
            f"# YAML: Kubernetes Deployment '{svc}-dep' with {rep} replicas, image {img}, and containerPort {port}.\n# YAML:",
            f"apiVersion: apps/v1\nkind: Deployment\nmetadata:\n  name: {svc}-dep\nspec:\n  replicas: {rep}\n  template:\n    spec:\n      containers:\n        - name: {svc}\n          image: {img}\n          ports:\n            - containerPort: {port}",
            [json.dumps({"required_keys": ["kind", "spec.replicas"], "must_contain": ["Deployment", img, str(port)]})],
        ))
        # 4. K8s Service
        cands.append((
            f"DEV-K8S-SVC-{i}",
            f"# YAML: Kubernetes ClusterIP Service '{svc}-svc' mapping port {port} to targetPort {port}.\n# YAML:",
            f"apiVersion: v1\nkind: Service\nmetadata:\n  name: {svc}-svc\nspec:\n  type: ClusterIP\n  ports:\n    - port: {port}\n      targetPort: {port}",
            [json.dumps({"required_keys": ["kind", "spec.type"], "must_contain": ["ClusterIP", str(port)]})],
        ))
        # 5. Prometheus scrape
        cands.append((
            f"DEV-PROM-{i}",
            f"# YAML: Prometheus scrape job '{svc}_job' scraping 127.0.0.1:{port} every {interval}s.\n# YAML:",
            f"global:\n  scrape_interval: {interval}s\nscrape_configs:\n  - job_name: {svc}_job\n    static_configs:\n      - targets: [\"127.0.0.1:{port}\"]",
            [json.dumps({"required_keys": ["global.scrape_interval", "scrape_configs"], "must_contain": [f"{svc}_job", str(port)]})],
        ))
        # 6. Python Dockerfile
        pimg = py_imgs[i % len(py_imgs)]
        wdir = f"/srv/{svc}"
        cands.append((
            f"DEV-DOCK-PY-{i}",
            f"# Dockerfile: {pimg} image in WORKDIR {wdir} installing requirements.txt, exposing {port}, running python app.py.\n# Dockerfile:",
            f"FROM {pimg}\nWORKDIR {wdir}\nCOPY requirements.txt .\nRUN pip install --no-cache-dir -r requirements.txt\nCOPY . .\nEXPOSE {port}\nCMD [\"python\", \"app.py\"]",
            [json.dumps({"must_contain": [f"FROM {pimg}", f"WORKDIR {wdir}", f"EXPOSE {port}"]})],
        ))
        # 7. Go / Alpine Dockerfile
        cands.append((
            f"DEV-DOCK-GO-{i}",
            f"# Dockerfile: golang:1.23-alpine building ./cmd/{svc} inside /src and exposing {port}.\n# Dockerfile:",
            f"FROM golang:1.23-alpine\nWORKDIR /src\nCOPY . .\nRUN go build -o /bin/{svc} ./cmd/{svc}\nEXPOSE {port}\nCMD [\"/bin/{svc}\"]",
            [json.dumps({"must_contain": ["FROM golang:1.23-alpine", f"./cmd/{svc}", f"EXPOSE {port}"]})],
        ))
    return cands


def _gen_api_schema_candidates() -> List[Tuple[str, str, str, List[str]]]:
    cands: List[Tuple[str, str, str, List[str]]] = []
    domains = ("Order", "Telemetry", "Device", "Cluster", "Audit", "Route", "Cache", "Queue", "Bucket", "Worker")
    for i in range(180):
        dom = domains[i % len(domains)]
        cls1 = f"{dom}CreateV{i}"
        min_v = (i % 5) + 1
        max_v = 100 + (i % 5) * 50
        cands.append((
            f"API-BASE-{i}",
            f"from pydantic import BaseModel, Field\n\n# API Schema: Define {cls1} with key (min_length=2), limit ({min_v}..{max_v}, default {min_v}), and active (default True).\nclass {cls1}(BaseModel):",
            f"    key: str = Field(..., min_length=2)\n    limit: int = Field(default={min_v}, ge={min_v}, le={max_v})\n    active: bool = True",
            [f"x = {cls1}(key='k1'); assert x.limit == {min_v} and x.active is True"],
        ))

        cls2 = f"{dom}MetricsV{i}"
        cands.append((
            f"API-FLT-{i}",
            f"from pydantic import BaseModel, Field\n\n# API Schema: Define {cls2} with source_id (min_length=1), score (0.0..1.0), and sample_count (int >= 0, default 0).\nclass {cls2}(BaseModel):",
            "    source_id: str = Field(..., min_length=1)\n    score: float = Field(..., ge=0.0, le=1.0)\n    sample_count: int = Field(default=0, ge=0)",
            [f"m = {cls2}(source_id='s1', score=0.75); assert m.sample_count == 0"],
        ))

        cls3 = f"{dom}ModeCfgV{i}"
        cands.append((
            f"API-LIT-{i}",
            f"from typing import Literal\nfrom pydantic import BaseModel, Field\n\n# API Schema: Define {cls3} with name (min_length=1) and mode ('fast'|'balanced'|'strict', default 'balanced').\nclass {cls3}(BaseModel):",
            "    name: str = Field(..., min_length=1)\n    mode: Literal['fast', 'balanced', 'strict'] = 'balanced'",
            [f"c = {cls3}(name='n'); assert c.mode == 'balanced'"],
        ))

        cls4 = f"{dom}PageQueryV{i}"
        cands.append((
            f"API-OPT-{i}",
            f"from typing import Optional\nfrom pydantic import BaseModel, Field\n\n# API Schema: Define {cls4} with offset (int >= 0, default 0) and cursor (Optional[str] = None).\nclass {cls4}(BaseModel):",
            "    offset: int = Field(default=0, ge=0)\n    cursor: Optional[str] = None",
            [f"p = {cls4}(); assert p.offset == 0 and p.cursor is None"],
        ))

        cls5 = f"{dom}SlugInputV{i}"
        cands.append((
            f"API-VAL-{i}",
            f"from pydantic import BaseModel, Field, field_validator\n\n# API Schema: Define {cls5} normalizing slug with strip().lower() via field_validator.\nclass {cls5}(BaseModel):",
            "    slug: str = Field(..., min_length=1)\n\n    @field_validator('slug')\n    @classmethod\n    def _norm(cls, val: str) -> str:\n        return val.strip().lower()",
            [f"s = {cls5}(slug='  Demo '); assert s.slug == 'demo'"],
        ))

        cls6 = f"{dom}BatchKeysV{i}"
        cands.append((
            f"API-LST-{i}",
            f"from typing import List\nfrom pydantic import BaseModel, Field\n\n# API Schema: Define {cls6} requiring non-empty keys list[str].\nclass {cls6}(BaseModel):",
            "    keys: List[str] = Field(..., min_length=1)",
            [f"b = {cls6}(keys=['a']); assert b.keys == ['a']"],
        ))
    return cands


def _gen_security_sast_candidates() -> List[Tuple[str, str, str, List[str]]]:
    cands: List[Tuple[str, str, str, List[str]]] = []
    tbls = ("users_tbl", "orders_tbl", "tokens_tbl", "devices_tbl", "assets_tbl")
    for i in range(180):
        tbl = tbls[i % len(tbls)]
        # 1. Path containment
        fn1 = f"safe_join_file_{i}"
        cands.append((
            f"SAST-PATH-{i}",
            f"# Security: Prevent path traversal in {fn1} by verifying target resolves inside base_dir.\ndef {fn1}(base_dir: str, rel: str) -> str:\n    \"\"\"Return safe resolved child path inside base_dir or raise ValueError.\"\"\"",
            "    from pathlib import Path\n    root = Path(base_dir).resolve()\n    cand = (root / rel).resolve()\n    if cand != root and root not in cand.parents:\n        raise ValueError('Traversal blocked')\n    return str(cand)",
            [f"import tempfile; d = tempfile.gettempdir(); assert {fn1}(d, 'ok.txt').endswith('ok.txt')"],
        ))
        # 2. Parameterized SQLite query
        fn2 = f"lookup_item_param_{i}"
        cands.append((
            f"SAST-SQLI-{i}",
            f"# Security: Prevent SQL injection in {fn2} via parameterized sqlite3 query.\ndef {fn2}(conn, key: str) -> str | None:\n    \"\"\"Query label column from {tbl}(k, label) using '?' parameter.\"\"\"",
            f"    cur = conn.cursor()\n    cur.execute('SELECT label FROM {tbl} WHERE k = ?', (key,))\n    row = cur.fetchone()\n    return row[0] if row else None",
            [f"import sqlite3; c = sqlite3.connect(':memory:'); c.execute('CREATE TABLE {tbl}(k TEXT, label TEXT)'); c.execute(\"INSERT INTO {tbl} VALUES ('x','ok')\"); assert {fn2}(c, 'x') == 'ok'"],
        ))
        # 3. Constant-time HMAC digest check
        fn3 = f"check_hmac_sig_{i}"
        cands.append((
            f"SAST-HMAC-{i}",
            f"# Security: Use constant-time hmac.compare_digest in {fn3}.\ndef {fn3}(given: str, expected: str) -> bool:\n    \"\"\"Verify non-empty given equals expected in constant time.\"\"\"",
            "    import hmac\n    if not given or not expected:\n        return False\n    return hmac.compare_digest(given.encode('utf-8'), expected.encode('utf-8'))",
            [f"assert {fn3}('abc', 'abc') is True and {fn3}('abc', 'abd') is False"],
        ))
        # 4. Safe YAML load
        fn4 = f"load_safe_yaml_{i}"
        cands.append((
            f"SAST-YAML-{i}",
            f"# Security: Parse YAML strictly via yaml.safe_load in {fn4}.\ndef {fn4}(text: str) -> dict:\n    \"\"\"Return dict parsed by yaml.safe_load or empty dict.\"\"\"",
            "    import yaml\n    obj = yaml.safe_load(text)\n    return obj if isinstance(obj, dict) else {}",
            [f"assert {fn4}('k: 7') == {{'k': 7}}"],
        ))
        # 5. Safe ast.literal_eval
        fn5 = f"eval_dict_literal_{i}"
        cands.append((
            f"SAST-LIT-{i}",
            f"# Security: Parse dict literal with ast.literal_eval (never eval) in {fn5}.\ndef {fn5}(raw: str) -> dict:\n    \"\"\"Safely evaluate dictionary literal string using ast.literal_eval.\"\"\"",
            "    import ast\n    val = ast.literal_eval(raw)\n    if not isinstance(val, dict):\n        raise ValueError('Expected dict literal')\n    return val",
            [f"assert {fn5}(\"{{'a': 1}}\") == {{'a': 1}}"],
        ))
        # 6. HTML XSS + CSV formula escaping
        fn6 = f"escape_markup_{i}"
        cands.append((
            f"SAST-XSS-{i}",
            f"# Security: Escape HTML XSS characters in {fn6} with html.escape.\ndef {fn6}(raw: str) -> str:\n    \"\"\"Return html.escape(raw, quote=True).\"\"\"",
            "    import html\n    return html.escape(raw, quote=True)",
            [f"assert '<' not in {fn6}('<b>hi</b>')"],
        ))
        fn7 = f"guard_csv_formula_{i}"
        cands.append((
            f"SAST-CSV-{i}",
            f"# Security: Guard CSV formula prefix characters in {fn7}.\ndef {fn7}(val: str) -> str:\n    \"\"\"Prefix leading =, +, -, or @ with single quote.\"\"\"",
            "    return (\"'\" + val) if val and val[0] in ('=', '+', '-', '@') else val",
            [f"assert {fn7}('+SUM(A1)').startswith(\"'\") and {fn7}('ok') == 'ok'"],
        ))
    return cands


def _gen_structured_extract_candidates() -> List[Tuple[str, str, str, List[str]]]:
    cands: List[Tuple[str, str, str, List[str]]] = []
    tags = ("node", "metric", "sensor", "entry", "item")
    for i in range(180):
        tg = tags[i % len(tags)]
        # 1. CSV DictReader grouping
        fn1 = f"csv_sum_group_{i}"
        cands.append((
            f"EXT-CSV-{i}",
            f"# Extract: Sum CSV 'val' per 'grp' using csv.DictReader.\ndef {fn1}(csv_text: str) -> dict[str, float]:\n    \"\"\"Parse CSV string and aggregate float val summed per grp.\"\"\"",
            "    import csv, io\n    out: dict[str, float] = {}\n    for r in csv.DictReader(io.StringIO(csv_text.strip())):\n        g = r['grp'].strip()\n        out[g] = out.get(g, 0.0) + float(r['val'])\n    return out",
            [f"assert {fn1}('grp,val\\na,2.5\\na,1.5\\nb,3') == {{'a': 4.0, 'b': 3.0}}"],
        ))
        # 2. XML ElementTree
        fn2 = f"xml_read_attrs_{i}"
        cands.append((
            f"EXT-XML-{i}",
            f"# Extract: Extract {tg} attributes via xml.etree.ElementTree.\ndef {fn2}(xml_str: str) -> dict[str, int]:\n    \"\"\"Return {{id: int(count)}} for each <{tg} id='...' count='...'/> element.\"\"\"",
            f"    import xml.etree.ElementTree as ET\n    root = ET.fromstring(xml_str)\n    return {{el.attrib['id']: int(el.attrib['count']) for el in root.findall('.//{tg}')}}",
            [f"assert {fn2}('<root><{tg} id=\"k\" count=\"5\"/></root>') == {{'k': 5}}"],
        ))
        # 3. KV regex log parsing
        fn3 = f"regex_kv_{i}"
        cands.append((
            f"EXT-KV-{i}",
            f"# Extract: Parse key=val pairs from structured log string in {fn3}.\ndef {fn3}(line: str) -> dict[str, str]:\n    \"\"\"Extract word=value pairs with optional double quotes into dict[str, str].\"\"\"",
            "    import re\n    res: dict[str, str] = {}\n    for k, qv, uv in re.findall(r'(\\w+)=(?:\"([^\"]*)\"|(\\S+))', line):\n        res[k] = qv if qv != '' else uv\n    return res",
            [f"assert {fn3}('env=prod tag=\"v1\"') == {{'env': 'prod', 'tag': 'v1'}}"],
        ))
        # 4. JSONL filter extraction
        fn4 = f"jsonl_filter_names_{i}"
        cands.append((
            f"EXT-JSONL-{i}",
            f"# Extract: Extract 'name' strings from JSONL rows where active is True.\ndef {fn4}(blob: str) -> list[str]:\n    \"\"\"Parse non-empty JSON lines and collect obj['name'] when obj.get('active') is True.\"\"\"",
            "    import json\n    out = []\n    for ln in blob.splitlines():\n        if ln.strip():\n            obj = json.loads(ln)\n            if obj.get('active') is True:\n                out.append(str(obj['name']))\n    return out",
            [f"assert {fn4}('{{\"name\":\"a\",\"active\":true}}\\n{{\"name\":\"b\",\"active\":false}}') == ['a']"],
        ))
        # 5. Bracket error code count + header colon parse
        fn5 = f"extract_headers_{i}"
        cands.append((
            f"EXT-HDR-{i}",
            f"# Extract: Parse 'Key: Value' header lines into lowercased key dict.\ndef {fn5}(raw: str) -> dict[str, str]:\n    \"\"\"Parse colon headers ignoring lines without ':'.\"\"\"",
            "    out: dict[str, str] = {}\n    for ln in raw.splitlines():\n        if ':' in ln:\n            k, v = ln.split(':', 1)\n            out[k.strip().lower()] = v.strip()\n    return out",
            [f"assert {fn5}('X-Mode: strict') == {{'x-mode': 'strict'}}"],
        ))
        fn6 = f"extract_codes_map_{i}"
        cands.append((
            f"EXT-CODE-{i}",
            f"# Extract: Count [TAG-NUM] codes inside log text.\ndef {fn6}(text: str) -> dict[str, int]:\n    \"\"\"Count uppercase [TAG-123] codes into dict[str, int].\"\"\"",
            "    import re\n    cnt: dict[str, int] = {}\n    for c in re.findall(r'\\[([A-Z]+-\\d+)\\]', text):\n        cnt[c] = cnt.get(c, 0) + 1\n    return cnt",
            [f"assert {fn6}('[E-1] x [E-1] [W-2]') == {{'E-1': 2, 'W-2': 1}}"],
        ))
    return cands


def _gen_algo_polish_candidates() -> List[Tuple[str, str, str, List[str]]]:
    cands: List[Tuple[str, str, str, List[str]]] = []
    for i in range(60):
        # 1. 0/1 Knapsack DP
        fn_k = f"dp_knapsack_budget_{i}"
        cands.append((
            f"ALGO-KNAP-{i}",
            f"def {fn_k}(costs: list[int], gains: list[int], budget: int) -> int:\n    \"\"\"Compute maximum dynamic_programming 0/1 knapsack value within capacity budget.\"\"\"",
            "    dp = [0] * (budget + 1)\n    for c, g in zip(costs, gains):\n        for w in range(budget, c - 1, -1):\n            dp[w] = max(dp[w], dp[w - c] + g)\n    return dp[budget]",
            [f"assert {fn_k}([2, 3, 4], [4, 5, 6], 5) == 9 and {fn_k}([], [], 3) == 0"],
        ))
        # 2. Dijkstra shortest path
        fn_d = f"dijkstra_min_dist_{i}"
        cands.append((
            f"ALGO-DIJK-{i}",
            f"def {fn_d}(n: int, arcs: list[tuple[int, int, int]], start: int) -> list[int]:\n    \"\"\"Compute single-source Dijkstra shortest_path distances; -1 when unreachable.\"\"\"",
            "    import heapq\n    adj = [[] for _ in range(n)]\n    for u, v, w in arcs:\n        adj[u].append((v, w))\n    dist = [-1] * n\n    dist[start] = 0\n    pq = [(0, start)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist[u]:\n            continue\n        for v, w in adj[u]:\n            nd = d + w\n            if dist[v] == -1 or nd < dist[v]:\n                dist[v] = nd\n                heapq.heappush(pq, (nd, v))\n    return dist",
            [f"assert {fn_d}(4, [(0, 1, 2), (1, 2, 3), (0, 2, 10)], 0) == [0, 2, 5, -1]"],
        ))
        # 3. Kahn lexicographic topological sort
        fn_t = f"lex_topo_sort_{i}"
        cands.append((
            f"ALGO-TOPO-{i}",
            f"def {fn_t}(n: int, deps: list[tuple[int, int]]) -> list[int]:\n    \"\"\"Return smallest-id-first topological order of n nodes; [] on cycle.\"\"\"",
            "    import heapq\n    adj = [[] for _ in range(n)]\n    indeg = [0] * n\n    for u, v in deps:\n        adj[u].append(v)\n        indeg[v] += 1\n    pq = [idx for idx in range(n) if indeg[idx] == 0]\n    heapq.heapify(pq)\n    order = []\n    while pq:\n        u = heapq.heappop(pq)\n        order.append(u)\n        for v in adj[u]:\n            indeg[v] -= 1\n            if indeg[v] == 0:\n                heapq.heappush(pq, v)\n    return order if len(order) == n else []",
            [f"assert {fn_t}(3, [(0, 2), (0, 1)]) == [0, 1, 2] and {fn_t}(2, [(0, 1), (1, 0)]) == []"],
        ))
        # 4. Monotonic deque sliding window max
        fn_w = f"window_deque_max_{i}"
        cands.append((
            f"ALGO-WIN-{i}",
            f"def {fn_w}(arr: list[int], width: int) -> list[int]:\n    \"\"\"Return sliding_window maximum over window width in O(n) using collections.deque.\"\"\"",
            "    from collections import deque\n    if not arr or width <= 0:\n        return []\n    dq: deque[int] = deque()\n    res = []\n    for idx, x in enumerate(arr):\n        while dq and dq[0] <= idx - width:\n            dq.popleft()\n        while dq and arr[dq[-1]] <= x:\n            dq.pop()\n        dq.append(idx)\n        if idx >= width - 1:\n            res.append(arr[dq[0]])\n    return res",
            [f"assert {fn_w}([1, 3, -1, 5, 2], 3) == [3, 5, 5]"],
        ))
        # 5. Levenshtein DP
        fn_e = f"levenshtein_dp_{i}"
        cands.append((
            f"ALGO-EDIT-{i}",
            f"def {fn_e}(s1: str, s2: str) -> int:\n    \"\"\"Compute Levenshtein edit_distance between s1 and s2 using dynamic programming.\"\"\"",
            "    m, n = len(s1), len(s2)\n    dp = list(range(n + 1))\n    for i_idx in range(1, m + 1):\n        prev = dp[0]\n        dp[0] = i_idx\n        for j_idx in range(1, n + 1):\n            cur = dp[j_idx]\n            if s1[i_idx - 1] == s2[j_idx - 1]:\n                dp[j_idx] = prev\n            else:\n                dp[j_idx] = 1 + min(prev, dp[j_idx], dp[j_idx - 1])\n            prev = cur\n    return dp[n]",
            [f"assert {fn_e}('cat', 'cut') == 1 and {fn_e}('', 'ab') == 2"],
        ))
        # 6. Patience LIS + Binary search + Union-Find + Prefix-sum
        fn_l = f"patience_lis_len_{i}"
        cands.append((
            f"ALGO-LIS-{i}",
            f"def {fn_l}(seq: list[int]) -> int:\n    \"\"\"Return length of longest strictly increasing subsequence via bisect_left.\"\"\"",
            "    from bisect import bisect_left\n    tails = []\n    for x in seq:\n        pos = bisect_left(tails, x)\n        if pos == len(tails):\n            tails.append(x)\n        else:\n            tails[pos] = x\n    return len(tails)",
            [f"assert {fn_l}([10, 9, 2, 5, 3, 7, 101]) == 4 and {fn_l}([]) == 0"],
        ))
        fn_u = f"dsu_count_groups_{i}"
        cands.append((
            f"ALGO-DSU-{i}",
            f"def {fn_u}(n: int, pairs: list[tuple[int, int]]) -> int:\n    \"\"\"Count connected components using union_find path compression.\"\"\"",
            "    parent = list(range(n))\n    def find(x: int) -> int:\n        while parent[x] != x:\n            parent[x] = parent[parent[x]]\n            x = parent[x]\n        return x\n    groups = n\n    for a, b in pairs:\n        ra, rb = find(a), find(b)\n        if ra != rb:\n            parent[rb] = ra\n            groups -= 1\n    return groups",
            [f"assert {fn_u}(4, [(0, 1), (1, 2)]) == 2"],
        ))
    return cands


def _gen_web_js_polish_candidates() -> List[Tuple[str, str, str, List[str]]]:
    cands: List[Tuple[str, str, str, List[str]]] = []
    for i in range(60):
        # 1. Format cents to USD
        fn1 = f"centsToUsd{i}"
        cands.append((
            f"JS-USD-{i}",
            f"/** Formats integer cents cleanly as USD string like '$12.05'. */\nfunction {fn1}(cents) {{",
            "  const neg = cents < 0 ? '-' : '';\n  const absVal = Math.abs(cents);\n  return neg + '$' + (absVal / 100).toFixed(2);\n}",
            [f"assert.strictEqual({fn1}(1205), '$12.05');", f"assert.strictEqual({fn1}(5), '$0.05');"],
        ))
        # 2. Chunk array
        fn2 = f"splitChunks{i}"
        cands.append((
            f"JS-CHK-{i}",
            f"/** Splits array items into slices of length step. */\nfunction {fn2}(arr, step) {{",
            "  const out = [];\n  for (let idx = 0; idx < arr.length; idx += step) {\n    out.push(arr.slice(idx, idx + step));\n  }\n  return out;\n}",
            [f"assert.deepStrictEqual({fn2}([1, 2, 3, 4, 5], 2), [[1, 2], [3, 4], [5]]);"],
        ))
        # 3. Unique sorted numbers
        fn3 = f"sortUniqueNums{i}"
        cands.append((
            f"JS-UNQ-{i}",
            f"/** Returns deduplicated numbers sorted numerically ascending. */\nfunction {fn3}(nums) {{",
            "  return Array.from(new Set(nums)).sort((a, b) => a - b);\n}",
            [f"assert.deepStrictEqual({fn3}([10, 2, 10, 1]), [1, 2, 10]);"],
        ))
        # 4. Priority threshold classifier
        fn4 = f"classifyLevel{i}"
        cands.append((
            f"JS-THR-{i}",
            f"/** Returns 'CRITICAL' if val >= hi, 'WARN' if val >= lo, else 'OK'. */\nfunction {fn4}(val, lo, hi) {{",
            "  if (val >= hi) return 'CRITICAL';\n  if (val >= lo) return 'WARN';\n  return 'OK';\n}",
            [f"assert.strictEqual({fn4}(95, 75, 90), 'CRITICAL');", f"assert.strictEqual({fn4}(80, 75, 90), 'WARN');", f"assert.strictEqual({fn4}(40, 75, 90), 'OK');"],
        ))
    return cands


def build_all_v26_corpora() -> Dict[str, Any]:
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    TRAIN_V6_DIR.mkdir(parents=True, exist_ok=True)
    holdout_hashes = build_holdout_60(tok)
    forbidden = _collect_existing_benchmarks(exclude_paths={HOLDOUT_60_PATH}) | holdout_hashes

    specs = [
        ("bugfix_diff_patch", TRAIN_V6_DIR / "v26_bugfix_diff_patch.jsonl", _gen_bugfix_candidates(), verify_bugfix_patch_candidate, 1050, 6101),
        ("shell_cli_ops", TRAIN_V6_DIR / "v26_shell_cli_ops.jsonl", _gen_shell_candidates(), verify_shell_cli_candidate, 1050, 6102),
        ("devops_config_yaml", TRAIN_V6_DIR / "v26_devops_config_yaml.jsonl", _gen_devops_candidates(), verify_devops_config_candidate, 1050, 6103),
        ("api_schema_contracts", TRAIN_V6_DIR / "v26_api_schema_contracts.jsonl", _gen_api_schema_candidates(), verify_api_schema_candidate, 1050, 6104),
        ("security_sast_hardening", TRAIN_V6_DIR / "v26_security_sast_hardening.jsonl", _gen_security_sast_candidates(), verify_security_sast_candidate, 1050, 6105),
        ("structured_data_extract", TRAIN_V6_DIR / "v26_structured_data_extract.jsonl", _gen_structured_extract_candidates(), verify_structured_extract_candidate, 1050, 6106),
        ("algo_competitive", TRAIN_V6_DIR / "v26_algo_v26_polish.jsonl", _gen_algo_polish_candidates(), verify_python_candidate, 400, 6107),
        ("web_js", TRAIN_V6_DIR / "v26_web_js_v26_polish.jsonl", _gen_web_js_polish_candidates(), verify_js_candidate, 200, 6108),
    ]

    results = []
    for dom, path, cands, vfn, target_n, seed in specs:
        res = _emit_verified_dataset(path, dom, cands, vfn, tok, forbidden, target_rows=target_n, seed=seed)
        results.append(res)
    summary = {
        "holdout_60_path": str(HOLDOUT_60_PATH),
        "holdout_60_tasks": 60,
        "train_v6_datasets": results,
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    build_all_v26_corpora()
