# P2 Architect and Specialist-Roster Qualification — Delivery Evidence

Phase **P2** (`EC-03`, `EC-04` / `VC-03`, `VC-04`) qualifies the local small
Architect and freezes the specialist runtime roster plus cluster topology.

* Delivery branch: `codex/ncm-p2-delivery`
* Source event branch: `codex/ncm-engineering-cycle`
* Acknowledged event: `P2-start-001` at commit `7bc5fed88d1f14d82ee4927b4a0e04f7a8b9574e`
* Event bytes SHA-256: `9d07c6d6e938fec4665e956906625eaa75594dca4d36d104e9c4ede2615ab709`
* Baseline commit: `0b5ebf3e5075e2e3f1c8bf185dfad9efd1b9edea`
* Canonical LF model SHA-256: `a44e403b58ea0f8c9159e2aba5bb9fa90e671b3c669accee914419238d1ba97c`
* Preceding acceptance: `P1-acceptance-001`
* Delivery ledger: `8c75f707-011b-4334-9964-f811036b9049`

## Architect qualification verdict

**`supervised_fallback`.** No local llama.cpp candidate passed all 12 blind
promotion gates in `benchmark_protocol.md` line 44. `Qwen3-4B-Instruct-2507`
is the strongest local assistant candidate (9/12 gates) but still fails
`phase_governance` 35.0%, `evidence_based_review` 75.0% and
`repository_delivery` 65.0%; `gemma-4-E2B-it` passes 6/12. Decisions remain
supervised with the deterministic controller retained and defects tracked.

### Dev-24 smoke (24 cases × 3 seeds = 72 evaluations/model)

| Model | Overall | RD | SE | RT | PG | ER | RP | First-pass | Repaired | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-4B-Instruct-2507 | **79.17%** | 100 | 100 | 100 | 25 | 75 | 75 | 100.0% | 100.0% | 5032 |
| gemma-4-E2B-it | 72.22% | 100 | 100 | 100 | 33.33 | 25 | 75 | 95.83% | 100.0% | 3559 |
| Qwen2.5-Coder-1.5B-Instruct | 54.17% | 75 | 100 | 50 | 0 | 50 | 50 | 100.0% | 100.0% | 1790 |
| Qwen3.5-4B | 12.5% | 0 | 0 | 50 | 25 | 0 | 0 | 16.67% | 16.67% | 3583 |
| Qwen3.5-2B | 0.0% | 0 | 0 | 0 | 0 | 0 | 0 | 0.0% | 0.0% | 2145 |

**Thinking-token collapse:** under `json_object` structured output without a
reasoning-budget cap, `Qwen3.5-2B` produced 72/72 invalid objects (median
11,647 reasoning chars, 0 content tokens, 72 repairs) and `Qwen3.5-4B`
produced 60/72 invalid objects (median 11,385.5 reasoning chars, 261 total
content tokens, 60 repairs).

### Blind-120 top-2 (120 cases × 3 seeds = 360 evaluations/model, live NCM co-residency)

| Model | RD | SE | RT | PG | ER | RP | Raw valid | Repaired | Critical recall | False alarms | Peak MiB | GPU occ. | p95 8K | Gates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-4B-Instruct-2507 | 100 | 100 | 100 | 35.0 | 75.0 | 65.0 | 100.0% | 100.0% | 100.0% | 0.0% | 8863 | 54.36% | 2.4428 s | **9/12** |
| gemma-4-E2B-it | 88.33 | 100 | 93.33 | 48.33 | 33.33 | 60.0 | 94.17% | 98.61% | 83.33% | 0.0% | 5856 | 35.92% | 6.838 s | 6/12 |

All six co-residency cells (4K/8K/16K × c=1,2) report `ncm_reachable: true`
for both models. Qwen3-4B fails `critical_controller_policy_conformance`,
`review_findings` and `repository_delivery`; gemma also fails
`first_pass_schema_validity`, `repaired_schema_validity` and
`critical_defect_recall`.

## Runtime roster decision

| Roster | Registry | Gate #2 | Peak resident | Peak CUDA reserved | Gate #3 |
| --- | --- | --- | ---: | ---: | --- |
| **preview_27_experts** (selected) | `registry_v32_15b_27experts.json` | 1000/1000 `gate_passed: true` | 1.9933 GiB | 2.1719 GiB | **PASS 9/9** |
| expanded_20_experts (rollback) | `registry_v31_15b_20experts.json` | 1000/1000 `gate_passed: true` | 1.7525 GiB | 1.9258 GiB | reference |
| compact_14_experts (baseline) | `registry_v30_15b_25gb.json` | 1000/1000 `gate_passed: true` | 1.5461 GiB | 1.7148 GiB | baseline |

All three stress reports record `total_non_200 == 0`, `total_wrong_adapter == 0`,
`total_outcome_failures == 0` and `zero_pollution == true`.

## Cluster topology decision

Live ablation over 12 projects (2 styles × 6): `architect_only` 75.0% (effort
372.76), `three_group` 83.33% (effort 392.76, +8.33pp), `four_group` 0.0%
(effort 1475.42). `preparation_group_necessary: false` and
`five_group_necessary: false`, so the selected topology is **three_group**
(combined delivery queue + independent QA/QC + independent Audit).

Routing attribution: `oracle_routed` 83.33% vs `auto_router` 0.0% (10 routing
errors = 83.33%, 2 execution errors = 16.67%; `routing_error_dominant: true`,
`oracle_success_lift_pp: +83.33pp`). `auto_router` remediation targets P3.

## Offline test results

| Interpreter | Command | Result |
| --- | --- | --- |
| System Python 3.14.6 / pytest 9.2.0 | `test_p2_qualification_harness.py` | **29 passed**, 0 failed (3.55 s) |
| `.venv` Python 3.12.14 / pytest 9.2.0 | `test_p2_qualification_harness.py` + `test_mixture_orchestrator.py` | **36 passed**, 0 failed (10.09 s) |

Tests are offline; no GPU endpoint, network call or repository mutation is
performed.

## Frozen manifests

### Architect GGUFs (Q4_K_M, llama.cpp `ctx_size 16384`, `cache_type_k/v q8_0`, `json_object`)

| Model | Bytes | SHA-256 |
| --- | ---: | --- |
| Qwen2.5-Coder-1.5B-Instruct | 986048032 | `5ecd6f45e137154099741291848db7415b5effa1ae69228f20dacea31dbf5ce4` |
| Qwen3.5-2B | 1280835840 | `aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223` |
| gemma-4-E2B-it | 3106738272 | `740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8` |
| Qwen3.5-4B | 2740937888 | `00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4` |
| Qwen3-4B-Instruct-2507 | 2497281120 | `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597` |

### NCM registries (canonical LF SHA-256)

| Roster | Bytes | Canonical LF SHA-256 |
| --- | ---: | --- |
| compact_14_experts | 5774 | `9ed300917af8ab2ff7fd8179e035e22d9a83628bf17bfdd3254cf8fff85cc204` |
| expanded_20_experts | 8199 | `156bd2495451c6718ddc322845a85ec068ec5284ab7de43f1e94f19f88696034` |
| preview_27_experts | 11083 | `f2829a9ce14faff67fc06c30559494250355b809d63f59ca4f88780327b943ac` |

## File index (canonical LF Git blob basis)

| Path | Bytes | SHA-256 |
| --- | ---: | --- |
| `ncm_platform/benchmarks/stress_concurrent_runtime.py` | 16203 | `c4864258ae70134e6a17ad33055cc38497cb969722fe5e461a7e40a467283689` |
| `ncm_platform/benchmarks/run_local_validation.py` | 55123 | `ea6ae1b5b482f1b8d44600b04e8b6345367dababf96b53414eee5e467940fefd` |
| `ncm_platform/runtime/engine/mixture_orchestrator.py` | 38397 | `3efbf758cbca295f34947c18cf3d7fd852f387c437d3d28f17fd7b6262a7f72f` |
| `ncm_platform/benchmarks/eval_p2_architect_dev_24.jsonl` | 68969 | `1c20562887a7228560a14207be00a80670df172c7ede1c1248fb50bf5995124b` |
| `ncm_platform/benchmarks/eval_p2_architect_blind_120.jsonl` | 357962 | `8161c53207cc3f7d2c45193558e569a3f41b21f0548cbb21be6bbe272da5bf20` |
| `ncm_platform/benchmarks/run_p2_architect_qualification.py` | 68549 | `329a999bc762fa762c7edac43a38dc452fdce2c98c607017bbcc2407f4de0f39` |
| `ncm_platform/benchmarks/run_p2_cluster_ablation.py` | 33342 | `4a071e33fdcda81516a38c15b6ccf2f82642b0fb0ceb1460db6bf99ece39d866` |
| `ncm_platform/tests/test_p2_qualification_harness.py` | 42137 | `54d3adb27883df7b1a3c8125777365b584abf3b131c2ebcce6897c0a2e3f71eb` |
| `ncm_platform/workflow/evidence/P2/acknowledgment.json` | 2405 | `95295c4a57da16cb1f977930a18c1eff58831fbfcb6813946d598b1b500098cb` |
| `ncm_platform/workflow/evidence/P2/p2_architecture_and_roster_decision.json` | 49800 | `678e02ac3dd290b55a9357899e072648b171409239ff037321049ea3a64a4b44` |
| `ncm_platform/workflow/evidence/P2/p2_qualification_manifest.json` | **8072** | **`42b675fb43aa9f56cc4734e72b02c59ba46e659d3fce0b0990885be8cbe8eed6`** |

`p2_qualification_manifest.json` also records the raw SHA-256 and byte sizes of
the seven gitignored live result JSONs in the `2.5gb-model` worktree
(`dev24_all5`, `blind120_top2`, `cluster_ablation_live`, `stress_compact14`,
`stress_expanded20`, `v321_concurrent_stress_report`, `v321_gate3_matched_comparison`).
Those raw artifacts are not copied or committed here. The manifest and this
README are excluded from self-hashing.

## Open items and disclosures

* `sysmlv2tool_available: false` — no OMG tool execution is claimed; the
  pure-Python stdlib parser supplied trace checks only.
* `OPEN-P0-CONTAINMENT` — non-loopback verifier containment remains open before
  shared/multi-user hosting (trusted loopback only).
* `OPEN-P2-SUPERVISED-ARCHITECT` — no candidate passed all 12 blind gates;
  decisions stay supervised, defects tracked, rerun on newly held-out families.
* `OPEN-P2-AUTO-ROUTER` — auto-router 0.0% vs oracle 83.33%; remediation
  targeted for P3.
* `OPEN-P2-P1-INBOX-COUNT-TEST` — `tests/test_workflow_p1_controls.py` line 698
  hardcodes `assert summary["processed"] == 3`; with the P2 start event the
  observed count is 5 (`assert 5 == 3`). The file is outside the P2 write_paths
  and was left untouched.

No `qa_report.json`, `audit_report.json`, `phase_acceptance` or `phase_rework`
is produced by delivery.
