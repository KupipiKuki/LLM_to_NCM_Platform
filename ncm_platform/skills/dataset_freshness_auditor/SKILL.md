---
name: dataset_freshness_auditor
description: >
  Audits NCM training datasets (.jsonl / SQLite) against current release documentation
  and installed code, flags deprecated APIs, expands open frontier questions, and revises
  outdated records using local or hosted OpenAI-compatible models with strict sandbox verification.
version: 2.1.0
---

# Dataset Freshness Auditor & Release Migration Skill (`v2.1`)

## 1. When to Invoke
- Before **Stop Gate 1** whenever importing external corpora (`starcoderdata`, `the-stack-smol`, legacy tutorials) or upgrading a library version (e.g., Pandas 2.x -> 3.x, NumPy 1.x -> 2.x, Godot 4.3 -> 4.7).
- When `runtime/engine/verifiers.py` reports a spike in `DeprecationWarning`, `AttributeError`, or `TypeError` on previously valid seed records.
- When `ncm_knowledge.db` accumulates open `frontier_questions` requiring synthetic resolution.

## 2. Execution Workflow (Consolidated `ncm_platform` Modules)
1. **Build Release Manifest:** Run `python -m data_pipeline.release_spec_indexer --module <pkg> --out data/specs/release_spec_<pkg>.json` to extract active valid symbols and signatures from installed Python libraries or reference JSONs.
2. **Run Deterministic Audit Pass:** Execute `python -m data_pipeline.audit_and_revise --mode audit --domain <domain> ...` (backed by `data_pipeline/multilang_auditors.py` for non-Python targets) to classify every record as `FRESH`, `DEPRECATED`, or `BROKEN`.
3. **Route Flagged Records & Open Frontier Questions:**
   - Revise flagged records via `--mode revise` pointing `--base-url` to local `llama.cpp`/`Ollama` (`http://127.0.0.1:8080/v1`) or hosted endpoint (`LLM_API_KEY`).
   - Expand open telemetry failures from SQLite using `python -m data_pipeline.synthetic_expander --from-frontier-db ncm_knowledge.db --out data/clean/frontier_resolved.jsonl`, automatically marking passing items `resolved = 1`.
4. **Verify & Deduplicate:** Gate all revised/expanded records through `runtime/engine/verifiers.py` and run `python -m data_pipeline.dedup_and_validate` against `benchmarks/` before LoRA replay training (`training.run_continual_replay`).
