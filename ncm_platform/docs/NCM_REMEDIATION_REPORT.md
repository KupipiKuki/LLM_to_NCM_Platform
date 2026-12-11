# NCM Platform review and remediation report

Reviewed December 4, 2026 against compact `main` at `1691210`, GitHub `2.5gb-model` at `96b8acd`, and the local expanded implementation at `b027cc2`.

**Keep `main` as the compact tier, use the 20-specialist v3.1.0 release as the expanded reference, and keep the local 27-specialist build in preview.** Both local branch tips passed their full test suites once provisioned. The 27-specialist build adds domain coverage and served a small verified DAG on the GPU. Its release blockers are shared adapter state under concurrent requests, isolation of generated-code execution, and reproducible release evidence.

## Branch and release state

| Ref | Reviewed state | Recommended role |
|---|---|---|
| [`main` · `1691210`](https://github.com/KupipiKuki/LLM_to_NCM_Platform/commit/1691210e624e34ec00c710c86dde98ad9e3b807b) | Local and GitHub agreed. Qwen2.5-Coder 0.5B BF16 with 14 LoRA specialists. | Compact baseline and rollback tier |
| [GitHub `2.5gb-model` · `96b8acd`](https://github.com/KupipiKuki/LLM_to_NCM_Platform/commit/96b8acdefe35eff5c64e497cc7af69678fb6dce4) | `v3.1.0-ref`. Qwen2.5-Coder 1.5B NF4 with 20 specialists. | Expanded quality reference |
| Local `2.5gb-model` · `b027cc2` | Two implementation commits ahead of GitHub at review time. Adds the 27-specialist roster, `/v1/ncm/orchestrate`, and fast adapter switching. | Preview candidate |

Local `main` and `2.5gb-model` diverged by one and three commits at review time. A read-only merge preview found conflicts in the root README and the orchestrator skill. The branch name describes the memory budget. The tracked expanded tree was about **1.60 MiB**, and the ignored local 1.5B checkpoint tree occupied **4.75 GiB on disk**. The runtime loads and quantizes the backbone into GPU memory. [GitHub branch comparison](https://github.com/KupipiKuki/LLM_to_NCM_Platform/compare/main...2.5gb-model) · [Ignore rules](../../.gitignore) · [Expanded registry](../config/registry_v32_15b_27experts.json)

## Checks and benchmarks run for this review

### Test suites

| Branch | Clean Git snapshot with existing Python dependencies | With local model and data artifacts |
|---|---:|---:|
| `main` | **21/25 passed** | **25/25 passed** in 48.57 s |
| Local `2.5gb-model` | **46/53 passed** | **53/53 passed** in 49.52 s |

The expanded snapshot’s seven failures all came from ignored tokenizer or training-corpus files. The compact snapshot had three missing-tokenizer failures and one 400 ms verifier timeout. That timeout did not recur in the provisioned run. The test suites used CPU, offline model settings, and Windows loopback access for local HTTP fixtures. [Tokenizer-dependent tests](../tests/test_ncm_platform.py#L608) · [Corpus-dependent tests](../tests/test_v32_wave2_mixture.py#L271)

### GPU serving smoke test

Measured on Windows with an RTX 5080 Laptop GPU, driver 617.42, PyTorch 2.11.0+cu128, and existing local checkpoints. Both configurations served the same three single-candidate requests through FastAPI’s in-process test client.

| Metric | `main` · 14 experts | Local `2.5gb-model` · 27 experts |
|---|---:|---:|
| Adapters loaded | 14/14 | 27/27 |
| Registry model footprint | 1.3791 GiB | 1.9933 GiB |
| Startup peak CUDA allocation | 1.4195 GiB | 2.1062 GiB |
| Generation peak CUDA allocation / reservation | 1.4078 / 1.4805 GiB | 2.0485 / 2.1992 GiB |
| Verified requests | 3/3 | 3/3 |
| Median request latency | 1.83 s | 2.51 s |
| Startup including warmup, one run | 30.64 s | 74.12 s |

The 27-specialist build also completed a **two-step explicit DAG in 4.35 s** with supplied prompts and assertions. Both temporary telemetry databases recorded zero invocations, verified samples, and frontier questions. Automatic plan quality, sustained concurrency, and the full quality suites remain outside the fresh measurements. The runtime reports its static footprint in a field called `memory_gb`, although the calculation uses GiB. [Serving entry point](../runtime/server/api.py#L139) · [Orchestration route](../runtime/server/api_orchestrator_route.py#L36) · [Footprint calculation](../runtime/engine/loader.py#L426)

### Adapter switching

The checked-in profiler reproduced the **1.7525 GiB** and **1.9933 GiB** model footprints for the 20- and 27-specialist rosters. First switches took **15.90 ms** and **36.41 ms**, respectively. The next three switches had medians of **0.46 ms** and **1.22 ms**. Treat the tagged **0.4 ms** figure as a warm-path observation. The profiler derives throughput from re-tokenized returned text and end-to-end request time. Use actual generated token IDs and generation-only time before publishing generation tokens per second. [Adapter profiler](../benchmarks/profile_adapter_latency.py#L55)

## Historical quality benchmarks

These figures come from repository documentation and saved local benchmark artifacts. The review did not rerun the full EvalPlus, ARC, GSM8K, or Wave‑2 suites. The linked result artifacts are in the ignored `benchmarks/results/` directory and require the provisioned local workspace.

| Saved A/B benchmark | 20 experts | 27 experts |
|---|---:|---:|
| Existing-100 | 98/100 | 99/100 |
| Wave‑1-60 | 54/60 | 54/60 |
| Wave‑2-70 | 13/70 | 42/70 |
| HumanEval+ 50-task slice | 41/50 | 40/50 |
| MBPP+ 50-task slice | 30/50 | 27/50 |

The 27-specialist roster gained **29 Wave‑2 tasks** in the paired run at a cost of **0.2408 GiB** of model footprint. It lost one HumanEval+ task and three MBPP+ tasks. A later 27-expert run reports **58/70** with a **7.41 s** median. Keep that result separate until both rosters are rerun with the same code, model and dataset hashes, seeds, and candidate settings. The 20-expert full reference reports **59.76% HumanEval+** and **55.33% MBPP+**. [Saved A/B comparison](../benchmarks/results/v320_wave2_comparison.md) · [Later Wave‑2 run](../benchmarks/results/v321_wave2_fast_eval.json) · [20-expert full reference](../benchmarks/results/v310_full_reference_validation.json)

## Remediation priorities

### P0 · Serialize shared adapter state and make reload recoverable

Generation, base-model scoring, and reload operate on the same PEFT model. Concurrent requests can interleave adapter selection and inference. Reload mutates the live registry and can leave partial state if loading fails.

Serialize model operations per pool from adapter activation through forward or generation. Stage and validate reloads before promotion and preserve the last known-good registry on failure. Add regression coverage for mixed adapter requests, base-model scoring, and requests during failed reloads. Compare the fast PEFT path against the standard adapter API on the pinned stack. [Inference](../runtime/engine/inference.py#L935) · [Loader](../runtime/engine/loader.py#L255)

### P0 before shared use · Isolate verifier execution

Verification executes generated code and caller-supplied assertions. Python isolated mode and process timeouts provide limited containment. The TypeScript verifier launches Node directly. Node’s type stripping permits runtime execution without strict type checking.

Keep the service on trusted loopback while moving execution to restricted workers with a clean environment, filesystem and network isolation, and resource limits. Restrict reload to administrators before shared deployment. Add a pinned `tsc --noEmit` check for the `typescript_strict` specialist. [Python verifier](../runtime/engine/verifiers.py#L171) · [TypeScript verifier](../runtime/engine/verifiers.py#L1341) · [Node.js documentation](https://nodejs.org/api/typescript.html#type-stripping)

### P1 · Make orchestrator success reflect verified results

Failed steps still supply output to dependents. A skipped test can count as a pass, and the optional final review does not affect overall success. The saved API showcase returned `success: true` with `final_review: null`.

Block descendants of failed steps while allowing independent steps to proceed. Report syntax, executed tests, and review verdict separately. Bound DAG size and total runtime. Require an integration test for claims that several generated components work together. [Orchestrator](../runtime/engine/mixture_orchestrator.py#L403) · [Saved showcase](../benchmarks/results/v321_autonomous_demo_output.json)

### P1 · Make a fresh checkout reproducible

The dependency lists omit `bitsandbytes` and `PyYAML` as explicit requirements. Missing configured adapters can still appear in the expert roster. Package, API, and MCP versions still report `2.5.0` on the expanded implementation.

Pin tested CPU, CUDA, and benchmark environments. Publish a checksummed artifact manifest and a provisioning command. Fail readiness when a required adapter is missing. Include small tokenizer fixtures in the checkout or generate them during tests. Run clean-clone CI and an artifact-backed GPU job. Align published versions and onboarding with the active registry. [Packaging](../pyproject.toml#L5) · [Adapter loading](../runtime/engine/loader.py#L281) · [API version](../runtime/server/api.py#L173) · [MCP version](../runtime/server/mcp_bridge.py#L148)

### P1 · Rebuild release evidence from matched runs

Wave‑2 supplies suite assertions during candidate selection and reuses them for scoring. The dataset audit checks normalized exact matches. The local `v250` and `v310` Pareto JSON files are byte-identical and both identify the 20-expert registry. The tracked Gate 4/5 report covers that same older roster.

Publish verifier-assisted and blind scores separately. Use independent final assertions and check near-duplicates by template family. Attach commit, registry, dataset and checkpoint hashes, toolchain versions, seeds, sample counts, and candidate settings to each run. Record requested, routed, and actually executed experts. Reissue the compact and expanded scorecards from matched runs. [Benchmark runner](../benchmarks/run_local_validation.py#L244) · [Corpus audit](../data_pipeline/build_v32_wave2_corpora.py#L650) · [Tracked sign-off](../qaqc/reports/gate4_gate5_signoff_report.json)

## Next steps and promotion benchmarks

1. **Start with shared adapter state and rollback.** On `2.5gb-model`, reproduce the existing provisioned test baseline, then implement pool serialization and staged reload with focused regression tests. Bring applicable fixes to compact `main` through a separate change. Resolve the root README and skill conflicts when integrating branches. Require green clean-clone CPU CI and a provisioned smoke test that verifies every configured adapter and exercises rollback after a failed reload.
2. **Harden and stress the expanded preview.** Run **1,000 mixed-adapter requests** across generation, infill, OpenAI-compatible serving, and orchestration at concurrency 1, 2, and 4. Proposed gates are **zero wrong-adapter results, unexpected 5xx responses, OOMs, and benchmark telemetry writes**. Measure startup, steady-state, and reload memory peaks against the **1.50 GiB compact** and **2.50 GiB expanded** budgets. Report cold and warm switch timings separately, along with p50 and p95 request latency.
3. **Run one matched quality comparison before promotion.** Compare compact-14, expanded-20, and preview-27 on the same full HumanEval+/MBPP+ sets, Existing-100, Wave‑1-60, and Wave‑2-70. Add a blinded DAG suite with workspace-level integration assertions and failed-dependency cases. Proposed gates are **at least 97/100** on Existing-100 and **at least 54/60** on Wave‑1, a paired improvement on Wave‑2, and **at most a 2 percentage-point regression** on each full strict coding suite versus the 20-expert reference. Publish per-task results.

The review itself used local artifacts, temporary databases, and read-only Git checks. It did not change source code or remote branches.
