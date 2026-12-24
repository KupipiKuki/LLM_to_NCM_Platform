# NCM lessons learned implementation and remediation plan

## Target behavior

Make lesson recording and lookup a platform capability available to every NCM expert and cluster. A user should be able to ask what worked, what failed, how the result was verified, and whether a lesson still applies to their installed model and tools. The history must survive restarts and adapter upgrades. A short lesson can guide a later request while the original outcome remains available for inspection.

Use local evidence first. A user can inspect and approve a portable contribution for the maintainer repository. Maintainers can merge approved lessons into a versioned release catalog and qualify any separate adapter update against the same evidence.

## What needs remediation

| Existing path | Current behavior | Remediation |
| --- | --- | --- |
| Runtime knowledge database | Records ordinary invocations and verified samples and supports frontier questions. The frozen `2.5gb-model` runtime has this store. | Preserve current callers and add stable links from final verification outcomes to an invocation and exact expert version. |
| Lessons Learned store on development | Verifies before/after repairs, tracks task families, filters by package compatibility, supports infill retrieval, and exports staged replay. | Reuse repair verification, family splits, quarantine and expiry. Add a shared outcome history and a normal serving path for reviewed lessons. |
| Expert Cluster benchmarks | Write private JSON reports. Benchmark mode suppresses operational telemetry and the hidden grader runs after the API response. | Add an explicit evaluation recorder that consumes the final grader verdict and writes a separate evaluation history. Keep the existing benchmark isolation. |
| Corpus Architect | Records harvest-attempt lessons and inspects candidate evidence. | Reuse its review and provenance process for release-bound training material. Link harvest outcomes to NCM reports by request ID and manifest digest. |

The current contracts are documented in the [runtime knowledge database](../runtime/telemetry/knowledge_db.py), [verified repair store](../runtime/telemetry/lessons_learned.py), [benchmark logging guide](NCM_OPERATIONS_AND_USER_GUIDE.md), and [engineering cycle](engineering_cycle/implementation_plan.md).

## Storage and identity

Use one local SQLite database per configured NCM installation or workspace. Add versioned tables through a migration of the configured knowledge database and reuse the existing repair tables. A shared database supports lookup across clusters and keeps a user's history together when an adapter moves or is retired. Give concurrent installations distinct database paths where the user wants isolated histories. Key records by model identity and expose per-expert and per-release views.

| Record | Required information |
| --- | --- |
| Outcome | Stable event ID, source and run ID, time, expert requested and executed, optional cluster and project ID, registry digest, base model reference and digest, adapter ID/version and digest, task family and source scope, verifier ID/version and pass/fail/unknown result, normalized failure reason, and artifact or evidence digest. Record generation cap, actual generated tokens and stopping reason when available. |
| Experiment finding | Versioned summary of a comparison, outcome IDs and evidence links, scope, and author or review status. A finding can describe a failed intervention or a configuration that helped. |
| Reusable lesson | Stable lesson ID and revision, linked outcomes, applicability and compatibility, concise guidance, evidence and provenance, local or release review state, release lineage, and any superseding lesson. A repair requires a failing original and a passing correction under the same verifier. A procedural or artifact lesson requires equivalent independent evidence for its modality. |
| Contribution or release | Bundle ID, schema version, export and content digests, source versions, permitted use and attribution, deduplication and review decisions, and release version or rejection disposition. |

Resolve model identity from the actual loaded registry and adapter metadata. Keep a stable expert ID across adapter revisions so history stays searchable. Record the exact version for every outcome and require an explicit compatibility decision before a lesson crosses a version boundary or applies to another expert. For a provider or external worker whose artifact digest is unavailable, retain the observed provider model ID and mark the identity detail unavailable.

Record summaries and references by default. Store prompts, generated code, project paths and raw artifacts only when the configured local capture scope permits them. Keep operational outcomes, project-local histories and evaluation evidence distinguishable by source. An idempotent event ID makes reimport safe. Use transactions for writes and migrations, and verify restart, backup/restore, concurrent writes and redaction. An unavailable recorder should surface a bounded warning while allowing generation to continue.

## Referencing lessons during work

- **Lookup.** Provide a local CLI or API that can list outcomes and show lesson evidence by cluster, expert, exact version, task family, package version and failure signature. Show the best applicable local or released lesson with its version, verification status, and source. Make an incompatible or expired lesson visible in history and ineligible for automatic retrieval.
- **Use.** Have the planner or recovery path retrieve a bounded number of applicable, verified lessons. Use task and tool contracts before similarity scoring. Keep hints within the existing prompt budget, record which lesson IDs were used, and run the normal verifier after generation. Add controlled comparison modes for lookup alone, hint use, and the incumbent with retrieval disabled.
- **Evaluate.** Have the benchmark harness record actual post-generation verifier outcomes directly. Store only summaries and digests for sealed suites in the evaluation history. Block their prompts, outputs, assertions, and task families from retrieval, training, and upstream contribution. A verified repair from a separately authored development family can become a local lesson.
- **Cover all expert types.** Start with Python Grid and Core and use the same outcome interface for Godot code, visual artifacts, and external host verifiers. Each verifier reports evidence appropriate to its modality. Static checks, host execution, and user confirmation carry distinct evidence levels, and an unavailable verifier reports an unknown outcome.

## Contribution and release

1. **Prepare an opt-in bundle.** The local CLI previews exact exported fields and produces a checksummed file for review. The user chooses which lessons to contribute and approves transmission. Preserve source and rights decisions while removing private paths, credentials, project identifiers, and unapproved code or assets. Include findings as evidence when helpful.
2. **Review in an intake queue.** Maintainers validate schema and digests, check permitted use and version scope, deduplicate, and replay the claimed verification with separate fixtures. Use Corpus Architect for suitability and split checks on training candidates. Preserve accepted, rejected, and superseded decisions and upstream attribution.
3. **Publish a versioned lesson catalog.** Release approved lessons as a separate, digest-pinned artifact alongside the compatible runtime or model release. Include compatibility metadata and a changelog. An upgrade merges the release catalog with local history and preserves local identities and decisions. Users can see which release supplied each hint and restore the previous catalog.
4. **Evaluate model updates separately.** Export verified, approved, family-split examples for staged replay if qualification shows a gap after retrieval. Compare the incumbent, the catalog update, and any staged adapter on a fresh held-out suite before registry promotion. Record behavioral quality, routing, latency, memory and rollback. Require explicit release approval before changing the served bundle.

## Delivery order and acceptance

| Phase | Deliverable | Acceptance evidence |
| --- | --- | --- |
| 1. Record and inspect | Add the schema migration, shared outcome interface, and local query commands. Connect the feeder grader first and import the existing cap and decomposition report summaries by digest. | Reruns do not duplicate outcomes. Both passing and failing records survive a restart. Queries distinguish the frozen Grid reference, staged Grid adapter, declared 160/256-token caps, and direct/decomposed evaluations. Benchmark replay has zero serving-database writes. |
| 2. Reuse a verified lesson | Use the existing repair recorder on an original development case. Add opt-in retrieval to one Grid recovery path, then verify a similar Core case uses its own compatible scope. | Original fails and repair passes under the same verifier. A related fresh case shows which lesson was used. An unrelated, expired, version-incompatible or evaluation-family lesson is excluded. Verify results with retrieval enabled and disabled and record budget and latency. |
| 3. Qualify shared coverage | Instrument supported generation, infill, ensemble, orchestration and artifact entry points through the common recorder. Add a Godot or visual verification example with external verifier evidence and test a missing verifier. | Each supported entry point emits one finalized outcome per logical result. Later checks append linked evidence. Records attribute fallbacks to the expert that actually ran and retain an unknown result when there is no verifier. |
| 4. Rehearse a release | Prepare an approved sample contribution, review it, build a candidate release catalog, install it in an isolated runtime, and roll it back. | Preview matches the exported bundle. Reject corrupted, duplicate, unauthorized, and held-out input. Install and rollback preserve local history, and replay resolves the selected release lesson by ID and digest. |

The first milestone is a persistent local timeline for the feeder pilot. Import the existing findings that the larger completion cap reduced truncation without adding verified passes and that the tested decomposition doubled generation time without improving end-to-end results. Keep both findings available for planning. Use a separate development fixture to demonstrate the first reusable repair, then use the same recording path for the next cluster pilot.

## Phase 1 operator commands

The feeder grader records the final verifier outcome after completing a report when `--outcome-db` and `--outcome-recorder` are supplied. The recorder runs separately from the frozen server. It uses a user-selected SQLite file outside the frozen worktree. Ordinary benchmark runs still produce JSON reports. If recording fails, the grader keeps the JSON and reports the recorder error.

From the NCM Platform checkout, use the following commands to inspect the local pilot history. Installed NCM environments can also use `ncm-outcomes`.

```powershell
$db = 'ncm_platform/checkpoints/cluster_eval/feeder_outcomes.sqlite3'
python -B ncm_platform/benchmarks/feeder_outcomes.py --db $db runs
python -B ncm_platform/benchmarks/feeder_outcomes.py --db $db lookup --expert grid --case dc-mesh --verdict fail
```

Use `lookup --adapter-sha256 <digest>` to distinguish outcomes for different adapter revisions. Cap and decomposition comparisons are summarized by run. This import path retains case IDs, verdicts, selected experts, normalized error classes, and provenance hashes. It excludes generated code, task prompts, and assertions. Imported evaluation evidence is ineligible for retrieval or training.

Older reports can be imported with `import --baseline <feeder_baseline.json> --ncm-root <frozen-worktree> <report.json>`. A report's canonical digest prevents duplicate imports. The original frozen baseline preserves aggregate counts because its original case-level JSON is unavailable.

## Phase 2 Grid recovery pilot

Set `NCM_GRID_LESSONS_DB` to the local lessons database in the development server. On `POST /v1/ncm/infill`, provide `lesson_failure`, `lesson_family_id`, and the verifier assertions to opt in. The server records the selected lesson in `X-NCM-Lesson-Id` and the input cost in `X-NCM-Lesson-Tokens`. Requests without an applicable lesson use their original prompt. A Grid hint stays in model conditioning and preserves the original source prefix and suffix. Generation with an applied Grid hint stays on Grid.

Only verified local development lessons with a matching base model ID and loaded Grid adapter digest qualify. The active package versions, lesson expiry, task family, output contract, and context budget further constrain selection. The pilot does not read the feeder evaluation files to derive prompts, tests, or corrections.

From the development checkout's `ncm_platform` directory, use the frozen worktree's Python to run the independent development demonstration. The worktree supplies only the verified model artifacts for this server.

```powershell
$frozen = 'C:/Git/LLM_to_NCM_Platform-worktrees/2.5gb-model'
$db = 'checkpoints/cluster_eval/feeder_outcomes.sqlite3'
$py = Join-Path $frozen 'ncm_platform/.venv/Scripts/python.exe'
& $py -B -m benchmarks.run_grid_lesson_recovery --reference-root $frozen --db $db --out grid-lesson-recovery.json
```
