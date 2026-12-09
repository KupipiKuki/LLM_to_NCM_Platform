# P0 Engineering Cycle Evidence Packet (`P0-start-001`)

- **Generated:** `2026-12-09T03:09:19Z` (`run_id`: `p0-intake-20261209T030919Z`)
- **Baseline Git SHA:** `0b5ebf3e5075e2e3f1c8bf185dfad9efd1b9edea`
- **SysML `model_sha256`:** `a44e403b58ea0f8c9159e2aba5bb9fa90e671b3c669accee914419238d1ba97c` (verified against Git LF blob)
- **Promoted Candidate Branch / Tag:** `2.5gb-model` (`93ec5fa16d34b73ffc57f7ce9ded0dc520064e29`, tag `v3.2.1-ref` @ `58d99ce9abd4eeab936d3b31df049a233bfa6644`), `main` @ `6bf81bc6a5949a35b2758cc2eab70f04466d7ff9`

## Key Verified Metrics

- **Gate #3 Matched Suite (`b64aef5`):** `PASS (9/9)` — `Existing-100 = 100/100`, `Wave1-60 = 54/60`, `Wave2-70 = 56/70` assisted / `48/70` blind, `Blinded DAG = 8/8`, `HE+ = 56.1%`, `MBPP+ = 57.33%`, `zero_pollution = true`.
- **Gate #2 Concurrent Stress (`b937bab`):** `PASS` — `1,000/1,000` OK across concurrency `1/2/4`, `total_wrong_adapter = 0`, `total_outcome_failures = 0`, peak CUDA reserved `2.1719 GiB <= 2.50 GiB`, `zero_pollution = true`.
- **Gate #4 & #5 Sign-Off (27-expert roster):** `PASS` — `1.9933 GB` VRAM, `29` OpenAI models, `100%` AST, `48/48` multi-domain, `28/30` Logic-30, `58`-artifact SHA-256 manifest complete.
- **Offline CI & Tests:** `68/68` `pytest` on `2.5gb-model`, `29/29` `pytest` on `main`, `.github/workflows/ci-cpu.yml` added on both branches.

## Evidence Packet Checksums

| File | Bytes | SHA-256 |
|---|---:|---|
| `acknowledgment.json` | 1482 | `5bdf80121c351eb20392ddecbfa7117eca2f8e1ceb2b9259d013e46c90433680` |
| `benchmark_intake_manifest.json` | 10073 | `870e5b72c474f744f9c2b92781589f22f0beac82cce7485a4c8a85bf8ed1ace4` |
| `stress_mismatch_characterization.json` | 4353 | `632d788585cdd7b528f923c6ba814b1f24c1edc87378210cd9b90d152c0e684f` |
| `measurement_inventory_and_findings.json` | 4772 | `17551714489e4498a9e29e17ac4aebe2f71a0835bc0ded5d0f806698e9278304` |

## Next Actions for P0 Acceptance & P1 Transition

1. **Workflow Acknowledgment (`VC-02`):** Reconcile this local intake receipt with the external Software Engineering Workflow bot run when triggered.
2. **Independent QA/QC & Workflow Audit (`EC-01`, `EC-04`):** Independently verify this packet and emit `qa_evidence_sha256` and `audit_evidence_sha256`.
3. **Architect Acceptance (`P0 -> P1`):** Once QA/QC and Audit receipts are published, Architect issues `phase_acceptance` under `ncm_platform/workflow/handoffs/inbox/` and opens `P1`.
