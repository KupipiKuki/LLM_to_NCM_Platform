# Architect review of the visual and runtime proposals

Reviewed December 6, 2026 against engineering-cycle handoff commit `dc284dbf3aed7b71cd4d9d77f14d15cf6e0af007`. This record captures recommendations for a subsequent baseline revision. Future scope and work authorization follow the baseline and handoff process. [Visual proposal](https://github.com/KupipiKuki/LLM_to_NCM_Platform/blob/08df73ea7787a26a01061807f96016025c435377/ncm_platform/docs/engineering_cycle/proposed_visual_specialist_extension.md) · [Runtime proposal](https://github.com/KupipiKuki/LLM_to_NCM_Platform/blob/0817ee5feaf9afa8d7ca6190d567944627a4b81d/ncm_platform/docs/engineering_cycle/proposed_runtime_extensions.md) · [Current phase inventory](phase_inventory.json)

## Decisions for baseline review

| Work | Disposition | Phase and existing verification anchors |
| --- | --- | --- |
| Visual foundations | Scope one CPU-first procedural PBR texture bundle and its application to an editable GLB. Use it to prove typed jobs and artifacts before adding model weights or a GPU worker. Keep the five capability clusters and 94 role IDs as portfolio candidates. | P1 fixture contract under EC-01/VC-01 and EC-02/VC-02. Profile and compatibility in P2 under EC-04/VC-04. Import lineage in P3 under EC-05/VC-05. A P4 pilot depends on those exits and normal project acceptance. |
| Lessons Learned Error-Infill | First P3 experiment. Build eligible offline repair pairs, then compare current PEFT infill against a retrieval or adaptation variant. Keep the retry path and automatic retraining subject to separate approval. | EC-05/VC-05 for paired verification and split lineage, EC-06/VC-06 for any later staged adapter update. |
| Two-Tier On-Demand Specialists | Second P3 experiment. Start with retrieval from approved pinned documentation. Let demand and quality signals produce an immutable capability-gap proposal for Architect review. | EC-05/VC-05 for source and proposal lineage, EC-06/VC-06 for any future registry update. |
| Hybrid SSM Architect | Admit one small hybrid challenger to the P2 development screen if the target runner supports its pinned model and template. Qualify it through the same held-out Architect cases and budgets as other candidates. | EC-04/VC-04. Treat 32K and 64K context as supplemental characterization. |
| Doc-to-LoRA, latent pruning, and custom distillation | Defer to research. Reopen Doc-to-LoRA when verified gain over retrieval can be measured with a trained, backbone-compatible hypernetwork. Reopen latent pruning when a supported backend can supply the required tensors. Reopen custom distillation when there is a reproducible student training and evaluation pipeline and a measured gap worth closing. | Separate future change request and evidence. |

Retain the four workflow groups and their decision rights. The visual work requires delivery specialists and independent domain QA/QC within those groups. Use P2's paired three-group versus four-group comparison to decide whether preparation warrants a separate queue.

## Required evidence for the proposed work

| Work | Fixture or measurement | Acceptance for the scoped experiment |
| --- | --- | --- |
| Visual job and artifact contracts | Submit one texture-to-GLB case through the same typed contract over REST and MCP. Run rejected-media, digest mismatch, replay, failed-dependency, cancellation, worker-exit and restart fixtures. Import the GLB with an independent checker. | With the profile off, incumbent discovery and text responses pass their compatibility suite. With it on, only verified artifacts satisfy dependencies. Duplicate submissions resolve to the same job and terminal artifact. A cancelled worker keeps its reservation until execution has ceased. A restart cannot publish a cancelled or superseded result. |
| Visual source intake | Acquire controlled procedural fixtures with a source revision, creator or generator identity, declared permitted uses, normalization lineage, grouped split and immutable hashes. Test rights, lineage and related-artifact grouping failures with negative fixtures. | A release manifest accounts for each artifact and constituent. Related textures, meshes, and derivatives stay together across splits. Verify channel/color-space metadata and importer structure separately from aesthetic or task rubrics. |
| Repair corpus and replay | Start from a platform-shaped database fixture. Record normalized failure family, exact unmodified context, before/after spans, versions, source/use disposition and independently authored tests. Feed one evaluation-assigned record through the real replay export path. | Require the original code to fail and the repaired code to pass the same executed checks. A skipped or empty test list cannot verify repair. Freeze group membership, keep held-out families out of replay, and confirm exact prefix/suffix preservation. Use the platform verifier and its actual result type. |
| Retrieval and promotion lifecycle | Pin documentation and project scope. Test updated-source invalidation, concurrent requests, duplicate demand events and failure at each promotion boundary using fixture artifacts. | Stable receipts for repeated requests. No mixed adapter selection. One atomic visibility decision for a staged and validated registry. Preserve the previous version for rollback and require independent approval for promotion. |
| Hybrid Architect | Exercise tokenizer-measured 4K, 8K and 16K contexts with fixed artifacts, tool schema, context policy and budget. Include wrong routing, malformed calls and missing telemetry as negative fixtures. | Score raw schema validity, expected or allowed specialist identity and verified execution independently. Require VRAM samples for resource decisions. Report co-resident peak occupancy and p95 decision latency. Use streaming timestamps if claiming time to first token or time to tool call. |

### Starter evidence and integration constraints

- **Repair.** A representative platform-schema frontier record was skipped because it lacks a verified before/after pair. Targeted probes also accepted an empty-test syntax repair and exposed an evaluation-assigned lesson through replay. The original CPU suite failed during Windows database cleanup. It passed 1/1 when an isolated test shim closed SQLite connections at context exit.
- **Two tier.** Targeted probes reproduced a stale adapter hit after a documentation change, simultaneous application of two mounted adapter updates, an identical digest for distinct weights, and a registry entry left behind after later promotion failed. The original CPU suite passed 1/3, with two Windows database cleanup failures. It passed 3/3 with the same test-only closure shim.
- **Hybrid.** The CPU suite passed 4/4 with the local mock server allowed to use Windows loopback. A separate mock passed the benchmark's gate with the wrong expert, no infill tests and no device-memory reading. The starter splits latent candidates row-wise and calibrates and reports on the same split. Any revived pruning study needs request-family-separated training, calibration and test sets, passing-candidate recall, request-level quality and measured wall-clock benefit. The distillation path is a synthetic dry run.
- **Architecture fit.** The expanded reference uses an NF4 Qwen2.5-Coder backbone and PEFT adapters. Scope new runtime work to current interfaces. The legacy VQ-VAE prototypes and the slide deck provide design context, while their latency and memory estimates still need measurements on the deployment configuration. The supporting bundle contained three runtime starter archives and no executable visual worker. [Expanded registry](../../config/registry_v31_15b_20experts.json)

| Reviewed starter input | SHA-256 |
| --- | --- |
| lessons_learned_ncm_repair_phase0.zip | 4565ed590e8fcbce14617317ead3a59dbe6dcf22af6742ebba15792608723f97 |
| two_tier_ncm_specialist_starter.zip | 205ba66ed4863d6ebe332eaedb12c41d541c2bece9ddcacc3700ac1a1dba68dd |
| ncm_hybrid_ssm_latent_judge_starter.zip | 6d922bcb448b7ef9033bf886dd070d52e1d397d2bc07c093cf388191d51fa696 |

## P0 Architect readiness check

The published start event is [P0-start-001](../../workflow/handoffs/inbox/P0/start-001.json), issued against baseline `0b5ebf3e5075e2e3f1c8bf185dfad9efd1b9edea`. The project owner confirmed that the branch and Software Engineering Workflow were initialized and the first official workflow run is still pending. The branch contains the start event, and GitHub Actions showed no run for the start push. The first run should reconcile the existing event and return its authenticated receipt.

| P0 check | Observed evidence | Status for acceptance |
| --- | --- | --- |
| EC-01 / VC-01 trace and evidence index | Exact start event, original phase inventory and pinned SysML are available. Local artifact fingerprints are recorded below. | Await the workflow's immutable intake manifest and evidence index. |
| EC-02 / VC-02 workflow acknowledgment | GitHub contains the start commit and event bytes. | Await an authenticated acknowledgment tied to P0-start-001, the push SHA, workflow version and run ID. |
| EC-04 / VC-04 revised benchmark intake | Saved reports identify separate runtime revisions. The matched run failed Gate 3 and the stress checker still admits a malformed successful outcome. | Await workflow classification, revised measurement inventory and independent QA/QC and Auditor findings. P0 intake can record failed or pending runtime gates. |

### Runtime evidence located during intake

| Report | Runtime commit | Architect interpretation | SHA-256 |
| --- | --- | --- | --- |
| v321_concurrent_stress_report.json | 4adfcd5 | Reported 1,000/1,000 and zero identity errors. An offline response with a failed step and wrong expert still counted as OK. Require actual per-step executed identity and separate outcome assertions before using it for promotion. | eaacf6e856b7f7a4bfb5aca24fb3de33b05ec14b528729277537cf82f605568d |
| v321_gate3_matched_comparison.json | e9f0c34 | Preview-27 passed 48/70 blind Wave-2 versus 15/70 for expanded-20, with tied strict coding scores. Gate 3 failed on the 7/8 DAG result. | 06d5349ba6fcaef05a6fbaec5f60eca7fb6c0a4bbde9f753a8da635f61c0cf87 |
| v321_blinded_dag_eval.json | 0e6653c | The separate 7/8 rerun again failed DAG-003 on the review verdict. The saved route reconstruction included OrderItem in OpenAPI. Run the hidden integration and reviewer checks independently to adjudicate the finding. | 53b9acd8b104a2d5d34b2d2956a97222d74fddce7c55a691e8cff3c8686e661b |

These fingerprints identify local source evidence for intake. Use the [handoff protocol](handoff_protocol.md) for the authenticated workflow receipt, independent evidence and Architect acceptance. The controlling P0 state remains pending. Stage any approved proposal scope in a later baseline revision and resolve its phase-specific checks before issuing a start event.
