# Proposed NCM runtime extensions

Status: proposal. Baseline: `codex/ncm-engineering-cycle` at `dc284db`. This plan evaluates three local design documents and their starter archives. The archives were reviewed by inspection. Their tests, performance estimates, and model claims have yet to be validated against the platform.

## P3 · Lessons Learned Error-Infill

Start with an offline pipeline for normalized failure signatures, scoped before/after spans, verified repair lineage, package-version expiry, and replay exports. Reuse the platform's current infill and verifier paths. The starter calls a private generator and permits a fallback verifier. A live repair trial requires the platform verifier, explicit prefix/suffix preservation, bounded attempts, and independent tests.

Compare verified repair rate, fallback rate, and p95 against current infill on held-out failure families. Keep near-duplicate repairs and variants together when splitting. Stage accepted lesson exports with provenance and version the candidate before review. Keep repair workers opt-in and subject to the existing memory and concurrency gates.

## P3 · Two-Tier On-Demand Specialists

Pilot retrieval from approved, versioned documentation and collect scoped demand and quality evidence. Let the watcher submit an immutable capability-gap proposal to the Architect. Route any accepted training request through the existing Dataset Harvester qualification and promotion workflow.

The starter writes the registry, skill, tool schema, and database in separate steps and then removes the ephemeral adapter. Reuse the staged registry promotion and rollback path, keeping previous versions addressable. Test retries, concurrent requests, partial failure, and rollback. Evaluate Doc-to-LoRA only when a trained hypernetwork compatible with the target backbone beats retrieval on blind tasks within the measured capacity budget.

## P2 · Hybrid SSM Architect comparison

Evaluate hybrid candidates as an optional comparison under the existing blind Architect protocol. Pin candidates, quantization, runner, and tool contracts. Compare schema adherence, routing, recovery, p95, and actual co-resident device occupancy. Treat 32K/64K as supplemental long-context tests. Retain the existing qualification decision and supervised fallback.

Defer coarse latent pruning until a backend actually exposes compatible intermediate tensors. The active Qwen/PEFT path does not expose the proposed VQ-VAE stages. Begin in shadow mode and measure passing-candidate recall, request-level quality, and wall-clock benefit against unpruned execution. Leave custom distillation as research until a training and evaluation pipeline exists. The starter currently demonstrates loss functions and a synthetic dry run.

## Common release and visual integration

Preserve P0's issued scope, phase order, independent QA/QC and audit, Architect acceptance, and the existing compact-14, expanded-20, and preview-27 gates. If approved, scope the P2 comparison and P3 experiments through the normal baseline and handoff process.

The [visual specialist proposal](https://github.com/KupipiKuki/LLM_to_NCM_Platform/blob/codex/proposed-visual-specialist/ncm_platform/docs/engineering_cycle/proposed_visual_specialist_extension.md) can reuse failure provenance, capability-gap reporting, and measured resource admission. Visual repairs require modality-specific artifact contracts and verifiers. Code-specific token packing and latent scoring belong within compatible backends.
