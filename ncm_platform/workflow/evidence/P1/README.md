# P1 Workflow and SysML Controls — Delivery Evidence

Phase **P1** (`EC-01`, `EC-02`, `EC-03` / `VC-01`, `VC-02`, `VC-03`) delivers the
durable Git handoff receiver, serialized-lock SQLite state ledger, handoff
schema/model-hash validator, pure-Python SysML v2 trace extractor, and role
isolation/write-scope enforcement.

* Delivery branch: `codex/ncm-p1-delivery`
* Source event branch: `codex/ncm-engineering-cycle`
* Acknowledged event: `P1-start-001` at commit `dc717ae3c478b53e53d29e12f1a2d32879523a9f`
* Event bytes SHA-256: `e6e4046b40561dd4cf872671de4ef005034168176491bf8a533cdc320efb62cd`
* Baseline commit: `0b5ebf3e5075e2e3f1c8bf185dfad9efd1b9edea`
* Canonical LF model SHA-256: `a44e403b58ea0f8c9159e2aba5bb9fa90e671b3c669accee914419238d1ba97c`
* Preceding acceptance: `P0-acceptance-001`

## Test results (offline, deterministic)

| Interpreter | jsonschema | Result |
| --- | --- | --- |
| System Python 3.14.6 / pytest 9.2.0 | 4.26.0 installed (accelerator path) | **21 passed**, 0 failed |
| `.venv` Python 3.12.14 / pytest 9.2.0 | not installed (pure-stdlib fallback) | **21 passed**, 0 failed |

Command: `python -m pytest ncm_platform/tests/test_workflow_p1_controls.py -v`

All temporary Git repositories, SQLite ledgers and lock files are created under
`tempfile.TemporaryDirectory()` and removed on exit.  The live dry-run against
this repository is read-only and leaves `git status --porcelain` unchanged.

## VC-02 live dry-run reconciliation

A disposable ledger reconciled the real `codex/ncm-engineering-cycle` history:

1. `P0-start-001` — `phase_start` — accepted
2. `P0-acceptance-001` — `phase_acceptance` — accepted
3. `P1-start-001` — `phase_start` — accepted

Cursor after: `dc717ae3c478b53e53d29e12f1a2d32879523a9f`; processed 3, blocked 0,
incidents 0.

## Honest tool disclosure

`sysmlv2tool` is **not installed** on this host (`sysmlv2tool_available: false`).
No OMG tool execution is claimed.  All SysML v2 parsing, EC/VC link extraction
and 100% requirement-to-task-to-check coverage results come from the pure-Python
standard-library parser in `ncm_platform/workflow/sysml_trace.py`.

## File index

| Path | Bytes | SHA-256 |
| --- | ---: | --- |
| `ncm_platform/workflow/__init__.py` | 1140 | `978a04d2a7560962b23e72f47b82af32db1802a50625ce9162f739579f9b2501` |
| `ncm_platform/workflow/schema_validator.py` | 27336 | `0dabfdc95c479cfec51ec0778a3b24a4d52f34ddb5a52772860eab6dcd6db48e` |
| `ncm_platform/workflow/sysml_trace.py` | 18132 | `c426f0660ddd65dcddfb6d3df487c53ffa9e91c484ef7203da22e3062ffd71cd` |
| `ncm_platform/workflow/ledger.py` | 47608 | `bf23f4a98a68aa41869505681e5cd98668eebafd16c3fa02e73dd68eab3a867d` |
| `ncm_platform/workflow/monitor.py` | 15590 | `4d9b49f827be877845f44c0dd14c2597f39acbd86309c37ea22f006a0436b89c` |
| `ncm_platform/tests/test_workflow_p1_controls.py` | 32562 | `58c238e516188d9e433f22f32b5ffdc32981132e675abd0578531aeba189193e` |
| `ncm_platform/pyproject.toml` | 1426 | `54c413be3c7b25a9486c9ee99f904f3566a79aafdaf1d68d44d4357d259878ae` |
| `ncm_platform/workflow/evidence/P1/acknowledgment.json` | 3608 | `f589e4c07d5b01a7b62c424449ba71d939f36e2b3b26cd6b4839223094130290` |
| `ncm_platform/workflow/evidence/P1/p1_delivery_manifest.json` | 11463 | `24eb55287de4ebd002ae44ec28ffcd1db6c2874c74c206e494986661dcfc14c6` |

`p1_delivery_manifest.json` contains the same hashes plus the full pytest
counts, VC-01 trace summary and dry-run receipts.  The manifest and this README
are excluded from their own hash tables to avoid a circular self-reference.

No `qa_report.json`, `audit_report.json`, `phase_acceptance` or `phase_rework`
is produced by delivery.