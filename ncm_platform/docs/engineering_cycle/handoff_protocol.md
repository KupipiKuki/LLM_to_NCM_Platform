# Software Engineering Workflow handoffs

The project branch is codex/ncm-engineering-cycle. The Architect publishes immutable, schema-validated JSON control events under ncm_platform/workflow/handoffs/inbox/. The [event schema](handoff.schema.json) covers phase start, phase acceptance, rework and project completion. The Software Engineering Workflow owns work dispatch, QA/QC, workflow audit, evidence publication and acknowledgments. Configure the monitor to ignore Git events from other branches and informational changes outside its control and evidence folders.

## Delivery and recovery

1. Authenticate the Git actor and allowed publisher for a handoff, fetch the pushed commit, and resolve the committed event bytes and referenced objects. Accept a new path only. Reconcile the branch on restart or webhook loss by scanning event commits since the last durable cursor, including multiple commits in one push. Reject history rewrites and resolve state under one serialized project lock. A Git event is a wake-up signal. The durable ledger records transition, event ID, Git SHA, content hash, active phase, revision and acknowledgment outcome.
2. Validate schema, phase, actor, scope, dependencies, requirement and verification IDs, and locked model reference. Resolve full hashes and each path against the expected commit. Validate normalized paths and relative scopes before resolving worktrees or artifacts. Trust policy and pass thresholds from the pinned baseline. Use event ID and digest to make duplicate deliveries idempotent. A reused ID with different bytes or ambiguous order blocks dispatch and opens an incident. Persist acknowledged work items in the same transaction as transition or via a durable outbox. Retrying an acknowledged event returns its original receipt.
3. On phase_start, require the prior accepted phase and exact acceptance event ID, with a single bootstrap exception for P0. Acknowledge by recording accepted or rejected, event/commit binding, workflow version, active worktree and immutable run identifier. Then assign preparation, implementation, QA/QC and audit. Subsequent pushes under worker scopes can update work evidence, but cannot start a phase or change its exit controls.
4. Publish evidence using a manifest of path or artifact URI, SHA-256, source commit, check ID, issuer identity, result and reproducible invocation. Pin acceptance to the exact candidate work commit and its evidence. QA/QC signs independent test evidence. The workflow Auditor signs policy, scope and SysML findings. The Architect reviews those sources and current candidate diffs, then signs the end-of-phase outcome. A stale, missing or contradictory evidence item fails acceptance until corrected.
5. On phase_rework record blocking findings, a bounded correction scope, and the required rerun checks. Continue monitoring. Resume the same logical phase only through an authenticated, acknowledged Architect start with the prior rework ID, a new event ID and incremented attempt. Evidence from older attempts stays addressable. On phase_acceptance close the active phase and record its acceptance ID. A successor phase may start after the acceptance is durable.
6. On project_complete require the currently applicable final phase acceptance, all required phase decisions and a closeout manifest. Verify no active work items, no unresolved critical findings, trace and rollback evidence, and completion identity. Write the durable terminal acknowledgment before releasing the monitor. Replayed closeout events return that receipt without re-opening the project.

Record acknowledgments and phase evidence in the workflow ledger and publish summaries under ncm_platform/workflow/evidence/<phase-id>/. If the Software Engineering Workflow uses GitHub Actions, use a push receiver or an explicit dispatch path for bot-generated follow-up work. GitHub suppresses most workflow-triggered push cascades from GITHUB_TOKEN. Prefer a durable external receiver for accepting pushes if an existing workflow owns orchestration. [GitHub trigger behavior](https://docs.github.com/en/actions/concepts/security/github_token)

## Model and evidence bindings

The Architect stores approved SysML source and the phase inventory in the baseline commit. The workflow resolves the commit and model digest before acknowledging work. Extract the requirement and verification link graph with the qualified SysML tooling. Gate changes to the phase inventory, check ID mapping, baseline and scope through Architect approval with independent Auditor review. Bind completed work to the identifiers below. For each case record an actual candidate source SHA, acceptance status, runner, artifact digests and review disposition.

| Requirement | Verification | First evidence by phase |
| --- | --- | --- |
| EC-01 | VC-01 CheckTrace | P0 requirement scope and evidence index, P1 complete trace on fixtures |
| EC-02 | VC-02 CheckEvents | P0 initial start receipt, P1 replay and transition checks |
| EC-03 | VC-03 CheckSeparation | P1 conflicting identity and missing signoff denial; live enforcement on pilot |
| EC-04 | VC-04 CheckBlindBenchmarks | P0 benchmark intake; P2 locked per-case and capacity results |
| EC-05 | VC-05 CheckCorpusAndAdapterLineage | P3 eligible immutable corpus, trace and verifier evidence |
| EC-06 | VC-06 CheckPromotionAndRollback | P3 candidate decision, registry record and rollback drill |
| EC-07 | VC-07 CheckPilotClosure | P4A/P4B phase decisions, recovery report and terminal receipt |

## Architect acceptance record

For each phase use a single evidence checklist with the exact event ID, expected phase exit gates, candidate SHA and model digest. Recompute checksums and trace coverage, and review evidence recency, sample denominators, failed checks and audit dispositions. Review scope changes against the baseline. Run deterministic acceptance checks against available evidence without changing the work under review. Record decision, findings, binding hashes and signoff identities in the control event. Use phase_rework for incomplete or failed evidence and publish actionable check IDs and correction paths. Publish phase_acceptance only when all mandatory checks pass. Publish the project's completion event after the final accepted phase and closeout check. Absence of a workflow acknowledgment leaves the start or completion pending.
