# Proposed NCM visual specialist extension

Status: proposal. Engineering-cycle baseline reviewed at `dc284dbf3aed7b71cd4d9d77f14d15cf6e0af007`. This document captures the proposed scope for review. Applying the listed amendments and issuing workflow handoffs require a separate approved baseline revision.

## Scope and baseline

Deliver multimodal contracts, resource admission, independent verification, and a Dataset Harvester import and promotion path in the engineering cycle. Prove the infrastructure with fixtures and bounded pilots. Qualify trained specialists in later waves.

Preserve the four engineering workflow groups and existing decision rights. The five visual clusters are delivery capabilities. QA/QC owns independent tests, the Auditor owns workflow and trace findings, and the Architect signs phase and promotion decisions. Keep Architect model qualification independent.

Keep compact-14 at 1.50 GiB, expanded-20 at 2.50 GiB as the expanded reference, and preview-27 as evidence-dependent opt-in. Put visual dependencies, weights, registry entries, and workers in an opt-in profile. Exercise incumbent discovery, REST/MCP response compatibility, startup, steady state, and reload with that profile off. Freeze the cap metric before measurement and report allocated, reserved, and occupied GPU memory separately. Compact intake measured 1.4486 GiB allocated and 1.5137 GiB reserved.

## Portfolio

The 94 candidate IDs describe roles. Compatible roles can share backbones, encoders, adapters, and deterministic tools. Route to each version only after its capability and verification evidence is accepted.

| Cluster | Candidate IDs | Output and checks |
| --- | --- | --- |
| 3D textures and materials | TEX-01–TEX-18 (18) | PNG/EXR PBR bundles with channel semantics, color space, normal convention, resolution, and UV references. Check map pairing, ranges, and tile seams. |
| 3D geometry | GEO-01–GEO-20 (20) | Editable GLB with units, axes, material slots, and optional LOD/collision links. Check import, finite geometry, topology, UVs, and triangle budgets. |
| Animated characters | ANI-01–ANI-20 (20) | Skinned GLB and named clips with skeleton identity, timebase, root-motion policy, and retarget map where applicable. Check hierarchy, weights, clip bounds, and contact drift. |
| 2D gaming | SPR-01–SPR-18 (18) | PNG sprites, tiles, and atlases with JSON frame bounds, pivots, timing, and adjacency. Check alpha, clipping, alignment, and seams. |
| Graphic design | GFX-01–GFX-18 (18) | Editable SVG or layout JSON with PNG preview and pinned fonts. Check safe parsing, viewport, renderability, and task-specific layout criteria. |

## Backend, delegation, and artifacts

Wrap the text runtime behind a compatible backend interface. Register text, raster, geometry, vector/layout, and motion backends by operation, typed inputs and outputs, version, verifier, supported profiles, and capacity requirements. Support discovery, load/unload, execution, cancellation, and resource reporting. Record requested, resolved, and executed identities.

Use a shared versioned job contract for opt-in REST and MCP discovery, submission, status, cancellation, and artifact lookup. Include capability or specialist ID, typed input references, expected outputs and constraints, deadline, and idempotency key. Return structured unsupported-capability, capacity, deadline, execution, and verification outcomes. Preserve text and OpenAI-compatible APIs. DAG inputs require verified artifacts of the expected type. A failed dependency blocks its descendants while independent steps may finish.

Publish an immutable artifact manifest with ID, schema version, media type, byte count, SHA-256, authorized reference, producer and registry versions, input digests, seed where applicable, and verification disposition. Bundle related outputs through typed references. Stage and publish atomically after checking. Bound parsing and decoding, enforce path and external reference rules, and keep failed output out of downstream routing. Use deterministic container, structure, and import checks plus independent blind oracles or SME rubrics for semantic and aesthetic quality.

## Resource scheduling

Declare resident and peak working VRAM, host RAM, scratch storage, concurrency, and load latency per pool. Reserve capacity before loading or executing, accounting for reload overlap and any co-resident Architect. Start with one visual job per device and serialize operations on mutable shared pools. Bound queues, enforce deadlines and cancellation, and evict only idle unpinned pools. Defer or reject with a typed outcome when capacity is unavailable. A fallback must be profile-eligible and meet the output contract.

Record cold and warm load, queue delay, p50/p95 elapsed time, memory peaks, and verified throughput by profile. Exercise concurrency, cancellation, OOM recovery, and failed reload. Release reservations on every terminal path and preserve addressable versions for atomic rollback. Keep training and bulk harvesting outside serving budgets.

## Dataset Harvester integration

Harvester owns acquisition, source registry, rights qualification, normalization, quarantine, and immutable export. NCM owns validation, trainer mapping, independent evaluation, and promotion. Add a versioned visual manifest with binary asset references alongside the text export. Apply existing `--export-check` where applicable and require equivalent strict rights and integrity checks for visual bundles. See the [Dataset Harvester contract](https://github.com/KupipiKuki/Dataset-Harvester/blob/main/README.md).

Record upstream source and asset ID, revision, raw and normalized hashes, creator, attribution, rights evidence and permitted uses, transformation lineage, modality metadata, specialist mapping, split, and verifier result. Pin the Harvester commit, config, mapper model and endpoint, converters, and export digest. Quarantine unknown or restricted rights, broken lineage, and failed validation. Require explicit training, evaluation, and redistribution dispositions, including inherited terms.

Group material sets, meshes and renders, rigs and clips, sprite packs, design variants, and synthetic siblings before splitting. Audit exact and near duplicates across corpora and independent holdouts. Treat Harvester evaluation as development evidence until independently cleared. Start with procedural PBR, meshes and rigs, generated tiles, and editable layouts. Qualify ambientCG/Poly Haven, asset-filtered Objaverse, motion collections, Kenney packs, and icon/font sources at asset level before training use.

## Phased acceptance

| Phase | Additional evidence |
| --- | --- |
| P0 | Complete the observational intake. Keep the issued start, benchmark inputs, and active jobs pinned. Carry this proposal into the next baseline review. |
| P1 | Approve backend, job, artifact, and import contracts. Trace every added task to a requirement and executable check. Test legacy text, typed DAG dependencies, unsupported capability, invalid manifests, and replay. Retain zero SysML parser errors and 100% fixture trace coverage. |
| P2 | Finish incumbent matched reviews. Exercise opt-in discovery, admission, cancellation, contention, and failed reload with fixtures or a bounded worker. Freeze the visual host budget and workload before blind scoring. |
| P3 | Preserve the existing SME pilot and decision. Prove eligible import, rights/lineage/split-leakage rejection, shadow registration, and rollback. A trained candidate requires at least 30 blind cases across at least three families, ≥85% domain pass, ≥5 percentage points paired lift, zero critical or required verification failures, and ≤2 percentage points incumbent regression. |
| P4A/P4B | Subject to P3 exit approval, exercise texture-to-GLB first and rigged clip-to-sprite second, with rework and restart. Use fixtures for unqualified roles. Require verified import, immutable provenance, independent QA/QC and audit, rollback, and existing two-increment acceptance and closeout. |
| Later waves | Qualify texture and 2D pilots first, then geometry and graphic design, then animated characters. Freeze per-role quality, engine, and resource criteria before blind runs. Promote qualified versions individually by atomic registry update. |

Retain the 97/100 Existing-100 and 54/60 Wave-1 thresholds, paired Wave-2 lift, and ≤2 percentage points regression on each full strict coding suite for preview-27 versus expanded-20. Report blind and assisted scores separately. Retain 1,000 mixed requests per candidate at concurrency 1/2/4 and zero wrong identities, unexpected HTTP failures, OOMs, and benchmark telemetry writes. Keep the Architect qualification protocol in force.

## Existing documents proposed for amendment

All paths below are relative to `ncm_platform/docs/engineering_cycle/`.

| File | Proposed amendment |
| --- | --- |
| [implementation_plan.md](implementation_plan.md) | Add visual specialist scope, P1–P4B foundation work, and typed imports and evidence in the promotion lifecycle. |
| [EngineeringCycle.sysml](EngineeringCycle.sysml) | Add subordinate visual requirements and verification objectives under the existing trace, benchmark, lineage, rollback, and closeout requirements. Preserve the published EC-01–EC-07 and VC-01–VC-07 event IDs. |
| [phase_inventory.json](phase_inventory.json) | Revise the baseline with phase-specific visual evidence bindings. Preserve predecessor order and P4B as the final phase. |
| [handoff_protocol.md](handoff_protocol.md) | Describe baseline binding, checksummed visual evidence, independent signoffs, and rework under existing event IDs. |
| [benchmark_protocol.md](benchmark_protocol.md) | Add visual fixtures and blind suites, failed dependencies, profile-off compatibility, mixed capacity, and visual promotion evidence. |

Keep [handoff.schema.json](handoff.schema.json) at v1 using the existing parent event IDs and evidence manifests. Validate a revised baseline with pinned SysML tooling and replay the [issued P0 event](../../workflow/handoffs/inbox/P0/start-001.json) against its committed baseline before issuing later handoffs.
