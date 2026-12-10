# P3 — Specialist generation, promotion and P2 remediation

Phase event: `P3-start-001` at commit `d111bd6ef683804274ed5547ff62c3eeb8ce810b` (LF blob
`166dc17e…b49685`). Role: delivery (`ncm-delivery`,
`alibaba-token-plan/deepseek-v4.1-flash`). Requirements `EC-03`, `EC-05`, `EC-06`;
verifications `VC-03`, `VC-05`, `VC-06`. Model `EngineeringCycle.sysml` LF SHA-256
`a44e403b…d1ba97c`, 7481 bytes.

This directory contains delivery evidence only. QA/QC (`qa_report.json`), workflow audit
(`audit_report.json`), `phase_acceptance` and `phase_rework` are not authored here.

## Deliverables

- `specialist_factory.py` — specialist request validation, Harvester pin/checksum/rights gate,
  zero-leakage corpus normalization/freeze and candidate→shadow→accepted→retired lifecycle helper.
- `run_continual_replay.py` — staged-only versioned training directories by default
  (`staged_only=True`); live reload requires explicit `--allow-live-reload`.
- `loader.py` / `api.py` — atomic registry reload with state restore and a registry-reload endpoint;
  proven live reload rollback.
- `mixture_orchestrator.py` + `verifiers.py` — deterministic single-function routing with safe fallback
  and a live `valid_experts` set for plan verification (fixes `OPEN-P2-AUTO-ROUTER`).
- `eval_p3_sme_blind_36.jsonl` — 36-case blind Project SME QA suite, 4 families × 9 cases with
  deterministic Python oracles (33 defect cases, 3 clean controls).
- `run_p3_specialist_qualification.py` — live qualification, shadow promotion and rollback harness.
- `test_p3_specialist_factory.py` — offline tests; `test_workflow_p1_controls.py` — remediated
  inbox-count drift (`OPEN-P2-P1-INBOX-COUNT-TEST`).

## Harvester and corpus provenance

Pinned Dataset-Harvester `ef998ce2d3fecc8a38c7456c8fe5418557f90284`, immutable release
`R-2026-12-05` (`7820d11`). 30/30 `SHA256SUMS` verified, zip SHA-256 verified, 35 allowed
`python` contributors and 0 blocked, `passthrough_freshness_caveat=false`
(“Non-passthrough freshness verified.”). Frozen corpus: `train=217`, `dev=59`,
`quarantine=10500`, `held_out_leakage_after_freeze=0`, `train_dev_overlap=0`, rights
`repo_owned_approved_oracle=36` + `harvester_release_R-2026-12-05=240`, manifest SHA-256
`50921a0a…f949a2c`.

Training: `project_sme_qa` v1.0.0 on `coder_15b_instruct`, 4-bit NF4, LoRA `r=16`, 2 epochs,
`final_loss=0.855`, `wall_s=70.79`, artifact SHA-256 `f597dd4b…e90e16`.

## Blind Project SME QA (36 cases)

| Stage | Pass | Rate | FP rate | Raw AST |
|---|---|---|---|---|
| Baseline `unit_test_synth` | 7/36 | 19.44% | 0.0% | 66.67% |
| Stage A retrieval-backed SME | 9/36 | 25.00% (+5.56pp) | 0.0% | 36.11% |
| Stage B fresh LoRA | 8/36 | 22.22% (+2.78pp vs baseline, −2.78pp vs retrieval) | 33.33% | 100.0% |

All paired confidence intervals cross zero. Family scores: baseline 33.33/44.44/0.0/0.0,
retrieval 22.22/44.44/11.11/22.22, LoRA 11.11/33.33/11.11/33.33 for contract /
defect-injection / provenance / regression families.

Incumbent Wave-2 70-task non-regression: baseline 56/70 = 80.0%, shadow 57/70 = 81.43%,
`delta_pp=+1.43`.

## Promotion decision and rollback proof

Honest verdict `evidence_based_retention`: `6/9` LoRA gates passed. `project_sme_qa` v1.0.0 is
retired from the shadow, and the immutable `registry_v32_15b_27experts.json`
(`f2829a9c…b943ac`) remains active. Live shadow loaded 28 experts with `ready=true` and
`memory_gib=2.0276` under the 2.5 GiB cap. Live reload rollback to the 27-expert registry was
verified: `candidate_removed=true`, `loaded_experts_count=27`, `memory_gib=1.9933`,
`post_rollback_probe_ok=true`.

## P2 remediations (non-destructive)

- `OPEN-P2-P1-INBOX-COUNT-TEST` (`QA-P2-01`/`AUD-P2-02`): `processed >= 3` in
  `test_workflow_p1_controls.py` line 699 (former drift line 698), with the P0/P1 prefix,
  40-hex cursor and all P1 receipt/hash checks preserved.
- `OPEN-P2-AUTO-ROUTER`: live auto-router 0.0% with 10 routing errors → 83.33% (10/12), matching
  oracle 10/12, 0 routing errors, +83.33pp.
- `QA-P2-02`/`AUD-P2-01` errata: `blind120` actually ran with `ctx_size=36864, parallel=2`;
  `dev24` ran with `ctx_size=16384, parallel=1`. Raw artifacts remain authoritative and no P2
  evidence was mutated.

Offline suites rerun by delivery: System Python **57/57** in 30.64 s; worktree `.venv`
**64/64** in 28.88 s. No GPU workload was run while authoring this evidence.

## P4 scope confirmation

Per `implementation_plan.md` line 38, P4 is sequenced as P4A/P4B for Architect approval at P3 exit:

- **P4A — Increment 1: Core API contract + hardened routing + baseline SME check.**
- **P4B — Increment 2: CLI/data pipeline extension + deliberate rework & monitor restart exercise
  + baseline vs NCM comparison.**

P4B starts only after audited acceptance of P4A; phase dispatch stays supervised.

## Open items

`OPEN-P0-CONTAINMENT` (loopback-only) and `OPEN-P2-SUPERVISED-ARCHITECT` (supervised fallback)
remain open; `OPEN-P3-SME-PILOT-RETENTION` records the retained-but-retired SME pilot.
`sysmlv2tool` is not available on this host (`sysmlv2tool_available=false`).

See `p3_qualification_manifest.json` for canonical LF SHA-256 hashes and byte sizes of every
in-scope file and protected raw artifact.