# NCM qualification handoff and GPU queue

Use this handoff to coordinate backbone qualification and Expert Cluster work on the shared RTX 5080. Status here refers to the Gemini handoff and the research worktree at `research/us-specialist-backbone@6db2340`. The detailed matrix is `ncm_platform/docs/engineering_cycle/full_roster_qualification_status.md` in that worktree. Its Wave 2a evaluation used `f0ccff1`. The table below records the proposed closeout for Sol's review.

The [Sol serving-promotion history](<C:/Users/jmc53/OneDrive/Documents/ChatGPT/LLM_to_NCM_Platform/serving-promotion-handoff>) contains the Wave 1b decision and the full-roster qualification protocol. Gemini owns the research runs and remediation. GLM 5.3 Flash owns independent QA/QC and fresh hidden fixtures. Mistral 4 audits the evidence. Sol owns role closure and serving promotion. [Wave 1b decision and Wave 2 handoff](<C:/Users/jmc53/OneDrive/Documents/ChatGPT/LLM_to_NCM_Platform/serving-promotion-handoff/sol-wave1b-review-and-wave2-handoff.md>) · [Full-roster protocol](<C:/Users/jmc53/OneDrive/Documents/ChatGPT/LLM_to_NCM_Platform/serving-promotion-handoff/gemini-27-specialist-qualification-handoff.md>)

The approved serving profile is `v1.1-serving-promoted` at `fdfd78f`. Keep its Qwen3.5-4B controller fixed for the research comparisons and use separate scratch registries, loopback ports, and telemetry. The recorded promoted specialist-registry SHA-256 matches the local frozen registry. The feeder pilot tests the specialist runtime directly. A role pass is evidence for the candidate roster, and serving promotion also requires full-roster integration, resource soak, and rollback review. [Sol serving sign-off](<C:/Users/jmc53/OneDrive/Documents/ChatGPT/LLM_to_NCM_Platform/serving-promotion-handoff/sol-serving-promotion-review-v3.md>)

## Completed evidence and open gates

| Work | Evidence recorded in the matrix | Closeout or remaining gate |
| --- | --- | --- |
| Ministral 3 3B `scimath` | Under `NCM_BWRAP_VERIFY=1`, `34/60` held against Qwen `35/60`, a change of −1.67 points. Direct verification was `60/60` and `reload_ok=True`. The archived NumPy, SciPy, and SymPy preflight passed. | Close the candidate's production-verifier gate from the existing run. Retain the Qwen control's Core-anchor reload caveat. |
| Wave 2a `logic_reasoner` and `sql_analytics` | Gemma and Ministral passed on their recorded criteria and passed reload. Qwen's SQL control stopped after two tokens. | Record both logic passes and both SQL passes. Keep the SQL control observation with the absolute SQLite execution results. |
| Wave 2a `structured_data_extract` | Gemma passed. Ministral returned `2/60`, a change of −18.33 points relative to the Qwen control. | Keep Ministral in remediation. |
| Wave 2b | Gemini reported passes on both backbones for `stem_mcq_cot`, `bugfix_diff_patch`, and `unit_test_synth`. Gemma also passed `api_schema_contracts`. | Record the reported passes and keep Ministral `api_schema_contracts` in remediation. |
| Scoped `grid` | Ministral passed the NumPy/SciPy pilot. Gemma passed quality and the target role's pre/post-reload checks. The Core anchor failed under Bubblewrap. | Close the scoped Ministral pilot. Keep Gemma anchor reload, pandapower and PyPSA qualification open. |
| Expert Cluster feeder and lessons | The frozen Qwen feeder benchmark, package-aware routing, staged Grid adapter, token-cap and decomposition comparisons, and the development lesson and I/O experiments are recorded separately. | Keep their original provenance and use the same scoped reports for regression. Apply the shared I/O standard when curating new package examples. |

## Shared queue

The user confirmed that Gemini finished the current batch and released the GPU. The frozen Grid package comparison took the next slot and is complete. Keep the research follow-ups below queued and run one GPU job at a time.

1. **Frozen Grid package comparison.** Finished in separate Bubblewrap profiles. Both the frozen and pinned-skill arms scored 0/6 on pandapower and 0/7 on PyPSA hidden tests. A compact replay applied skill context to the five cases that exceeded the standard prompt budget and yielded no hidden passes. Package model quality remains open. [GPU comparison report](../checkpoints/cluster_eval/grid_package_qualification/gpu-20261220-193817/REPORT.md)
2. **Gemma remediation.** Queue `algo_competitive` quality and the reported 94.03 s p95 latency diagnosis, `scimath`, and the targeted `grid` Core-anchor Bubblewrap reload check.
3. **Ministral remediation.** Queue `structured_data_extract` and `api_schema_contracts`.
4. **Wave 3.** Gemini reports five ready roles: `godot_4_7` with headless preflight, `web_ui`, `web_js`, `typescript_strict`, and `fastapi_backend`. Keep `java_core` and `matlab_sim` queued behind isolated JDK and Octave provisioning. The Windows CPU controls below are recorded separately.

As a job starts or finishes, record its ownership and state in the research status matrix or its linked evidence. Check runtime occupancy before starting or resuming a local GPU run. Parallel work here means verifier setup, corpus review, tests that use CPU, or work on separately available hardware.

## Wave 3 verifier preflight receipt

All nine functional controls matched their expected results. Java compiled and ran the fixture, rejected an incorrect result, and rejected a return-type error. Octave ran its numeric assertion and rejected an incorrect result. Godot accepted valid typed GDScript, rejected a compiler-only type error in headless mode, and failed closed when the executable was missing. The static-only countercontrol accepted the type-error fixture, confirming the headless path provided the additional check. [Local preflight receipt](../checkpoints/cluster_eval/wave3_tools/wave3-preflight-dc26869bb7774cc7b45eeb9b0b46afa1.json)

The research Octave verifier reports a shutdown message over the underlying assertion error. The development verifier filters that exact message and the fix was verified with the installed Octave. The research verdict still rejects the bad result. [Development diagnostic fix](../runtime/engine/verifiers.py)

Set these paths in the isolated Windows verifier process before starting Wave 3. The portable Java and Octave archives were checked against published SHA-256 digests. [Temurin release assets](https://github.com/adoptium/temurin25-binaries/releases/expanded_assets/jdk-25.0.5.1%2B2) · [GNU Octave release assets](https://github.com/gnu-octave/octave/releases/expanded_assets/release-11-3-0)

```powershell
$wave3Tools = 'C:/Git/LLM_to_NCM_Platform/ncm_platform/checkpoints/cluster_eval/wave3_tools'
$jdkBin = Join-Path $wave3Tools 'jdk-25.0.5.1+2/bin'
$octaveBin = Join-Path $wave3Tools 'octave-11.3.0-w64/mingw64/bin'
$env:Path = (@($jdkBin, $octaveBin, $env:Path) -join [IO.Path]::PathSeparator)
$env:NCM_GODOT_HEADLESS = '1'
$env:NCM_GODOT_BIN = 'C:/Git/Godot_Engine/Godot_v4.7.2-stable_win64_console.exe'
```

The [CPU preflight runner](../benchmarks/run_wave3_toolchain_preflight.py) records the verifier and executable digests, expected verdicts, and diagnostic checks. Model quality qualification runs separately.

## Integration boundary

The CPU development checks for pandapower 3.5.6 and PyPSA 1.4.0 passed 7/7 skill examples, 4/4 numerical baselines, and all 391 obligations across 14 I/O contracts. The two isolated WSL Bubblewrap package toolchains accepted their suites, rejected both wrong-unit controls, and passed containment checks on CPython 3.14.4. The verified skill records and receipts are in the Power Systems skill checkout. Package model qualification and serving adoption remain open. [CPU verification record](C:/Git/Power_Systems_Coding_Assist/docs/validation/ncm_io_contract_cpu.md)

The first package comparison used skill revision `d2eddd5cb9c520633519f9a4ca1763de550cda2b`. The package holdout has six original pandapower cases and seven original PyPSA cases. Dataset Harvester screened the local rows and Corpus Architect inspected nineteen pinned references. Bubblewrap accepted all public and hidden reference checks and caught all thirteen seeded defects on CPU. [Dataset handoff](../checkpoints/cluster_eval/grid_package_qualification/ready/README.md)

The current development pin is `88e39a281f3836645dd39b3444f0a763f7861349`. The source-derived catalogs cover 776 documented callable symbols, and the scoped I/O checks now cover 17 contracts. The unchanged Grid rerun delivered usage notes to all 13 prompts. Public passes rose from 1 to 4 and the hidden scores stayed at 0/6 for pandapower and 0/7 for PyPSA. [Expanded skill rerun](../checkpoints/cluster_eval/grid_api_catalog/gpu-expanded/REPORT.md)

The corrected Bubblewrap grader separates candidate and fixture globals. It accepted all 13 reference implementations and rejected all 13 seeded defects. The fresh GPU rerun returned 0/6 and 0/7 hidden passes in both arms. The pinned-skill arm passed one public check for each package. Two prior pandapower public passes relied on the fixture's `pp` import. [Isolated grader rerun](../checkpoints/cluster_eval/grid_isolated_grader/gpu-comparison/REPORT.md)

The import, API, and I/O remediation pilot admitted 12 training rows and four development rows from 16 independently verified examples. One staged Grid continuation improved the unchanged hidden suite from 0/13 to 2/13 with identical pinned skill context and the corrected grader. The candidate remains staged. [Remediation corpus and adapter comparison](../checkpoints/cluster_eval/grid_import_api_remediation/REPORT.md)

The second Grid continuation trained on 11 fresh verified rows and 12 prior training rows. It scored 0/13 hidden and 0/13 public with the same skill and corrected grader. It regressed on both previous hidden passes, pandapower topology and PyPSA optimization status. The earlier 2/13 result remains the best observed package qualification result. Both candidates remain staged. [Second corpus and three-way comparison](../checkpoints/cluster_eval/grid_import_api_remediation_v2/REPORT.md)

The matched development checkpoint trained replay-only and mixed-corpus continuations from the first staged adapter with twelve observed AdamW updates and identical learning-rate schedules. Both continuations scored 0/8 full contracts and 1/8 smoke on independent development cases. The parent scored 0/8 and 2/8. The mixed arm missed the development gate. The thirteen qualification cases stayed sealed. [Matched Grid development checkpoint](../checkpoints/cluster_eval/grid_matched_development/REPORT.md)

The research worktree owns Gemma and Ministral qualification and its frozen comparison evidence. The development worktree owns the [I/O contract standard](NCM_IO_CONTRACT_STANDARD.md), [Lessons Learned](NCM_LESSONS_LEARNED_IMPLEMENTATION_AND_REMEDIATION_PLAN.md), and [Expert Cluster pilot](NCM_EXPERT_CLUSTER_IMPLEMENTATION_PLAN.md). Use the NumPy/SciPy Grid result as scoped evidence. For new pandapower or PyPSA work, reuse the curated I/O contracts, pinned skill examples, and grading tools. Those package checks need their own installed verifier and fixtures. Integrate shared runtime changes as reviewed diffs after pinning the candidate and the superseded result.
