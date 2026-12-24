# NCM expert cluster implementation plan

## First delivery

Build a Python package-specialist cluster around a synthetic feeder-study calculator. The project pairs a scientific calculation kernel with a pinned power-flow case and a small HTML/CSS interface. It exercises automatic and explicit routing, skill retrieval, package-level verification, and a project-level test. The first delivery also freezes one approved corpus that combines original skill examples with a reviewed Dataset Harvester export through Corpus Architect.

Use the private [NCM Expert Clusters repository](https://github.com/KupipiKuki/NCM_Expert_Clusters) for original fixtures, blind evaluations, run manifests, and result summaries. Keep source fixes in the platform that owns the affected step. Store weights and large or restricted source artifacts in their existing storage and refer to them by digest.

## Baseline and available evidence

| Input | Evidence and planned use |
| --- | --- |
| Frozen NCM reference | `v3.2.1-ref` tag resolves to `58d99ce`. The GPU smoke ran on worktree commit `b7d2aa8` with the 27-expert registry. All 58 artifact hashes matched. Grid and Core passed six assertions with explicit routing. PyTorch peaked at 2.17 GiB reserved. Record both the artifact reference and the runtime commit in every comparison. |
| Python matrix | The private repository has the feeder fixture and mixed-package routing cases on `codex/grid-package-routing`. Replay those against the frozen GPU runtime and the current development router before choosing a candidate patch. |
| Power Systems skills | Power Systems Coding Assist 0.1.1 supplies pinned pandapower, PyPSA and MATPOWER workflows. Power Systems Simulation 0.1.0 supplies the owner-verified Simscape RC regression. OpenDSS/AltDSS v1.0.0 supplies snapshot and daily-profile goldens. Use released examples as regression or candidate-corpus material according to their intake disposition. |
| Godot | The private `codex/godot-glb-import` branch passed Godot 4.7.2 headless import of an NCM-generated GLB, including geometry and PBR channels. It supplies a project regression for a separate Godot coding pilot. |
| WindMil | The skill packet has been inspected as reference material. Host execution is scheduled for Monday on the user's other platform. |

## Implementation sequence

| Step | Work | Evidence to close the step |
| --- | --- | --- |
| 1. Freeze the pilot | Record the reference registry and verification manifest, runtime commit, test commit, seed and decoding settings, GPU and package environments. Pin the latest stable WinPython x64 package inventory and its lockfile digest for general Python. Pin dedicated environments for engineering packages and verify their compatibility independently. | One run manifest and a repeatable baseline command. |
| 2. Build the evaluation | Extend the feeder fixture with original cases in scientific calculations, solver-backed power studies, and integrated calculator delivery. Include invalid input, units, tolerances, convergence/islanding, mixed pandas and grid prompts, and the HTML/CSS form. Define expected outputs and routes before seeing candidate generations. Hold out whole project and derivation families. | At least 30 private blind cases, independently checked expected outputs, and a separate regression set available to implementers. Freeze case IDs, hashes and split assignments before corpus assembly. |
| 3. Prove the three-platform handoff | Stage pinned skill selections. Inspect them in Corpus Architect. Open one focused Python harvest request for gaps in the selected families. Run its supported acquisition and export gate, then approve contributors and example families in Corpus Architect. Use the archived Python export to replay the handshake if live acquisition needs more time. | A live attempt record, export gate and contributor dispositions, reviewed skill packet, and a frozen NCM train/dev release with source lineage and a holdout overlap report. |
| 4. Compare baseline and retrieval | Run the frozen incumbent and the same incumbent with versioned skill retrieval on the identical blind suite. Exercise both explicit and automatic selection through the supported NCM API. Keep prompt budgets, decoding and test conditions fixed. Review any candidate routing fix on an isolated runtime candidate and exercise it through automatic selection. | Paired results by task and family, selected and executed experts, retrieval hits, behavioral failures, warm latency percentiles, and CUDA allocated/reserved peaks. |
| 5. Qualify one adapter where needed | If a recurring package-family gap survives retrieval and there is enough approved material, train one staged LoRA with the existing PEFT/QLoRA path. Compare it with the strongest eligible incumbent. Verify the trained adapter and compatible base hashes, memory during loading and switching, and recovery to the prior registry. | A reviewed decision to retain the incumbent, ship retrieval, or promote one adapter. For promotion, include the evaluation, rollback replay and versioned registry. |

### Routing and acceptance

- Start with `scimath` for NumPy, SciPy and SymPy calculations, `grid` for pandapower and PyPSA, `data` for incidental data transforms, and `web_ui` for the interface. Evaluate package-focused adapters after measuring these incumbents. Route explicit expert selections as requested. Test that package and artifact evidence beats incidental keywords in automatic mode. Verify the integrated project even when its steps pass individually.
- Report route accuracy and behavioral pass rate separately. Classify failures as routing, retrieval, generation, verifier, or integration failures. Run a locked incumbent regression set alongside the blind pilot. Record cold startup, warm request timing and peak CUDA allocation and reservation during loading, inference and registry switching.
- Apply the engineering cycle's initial promotion gates to an adapter: at least **30 blind cases across 3 families**, **85% verified success**, **5 percentage points of paired lift** over the eligible baseline, **no critical or required verifier failures**, and **no more than 2 points of incumbent regression**. Report pass counts and uncertainty. Expand an inconclusive suite before promotion. Confirm the candidate registry stays within its configured serving budget and document peak runtime headroom.

## Handoff and engineering scope

| Platform | Owns | Existing entry point |
| --- | --- | --- |
| Dataset Harvester | Acquisition, upstream revision and license evidence, canonical deduplication, split and export checks | `gemma_dataset_harvester.py` and its export gate |
| Corpus Architect | Request, approved license policy, suitability, contributor decisions and attempt record | `python -m corpus_architect validate --request <request.json>`, `run`, and `inspect-skill --packet <packet>` |
| NCM Platform | Git-pinned skill intake, corpus freeze, runtime routing, retrieval, training, qualification and rollback | [Skill intake](../data_pipeline/stage_skill_examples.py), [qualification harness](../benchmarks/run_p3_specialist_qualification.py) and [LoRA trainer](../training/train_lora_specialist.py) |

### Power Systems retrieval pilot

Set `NCM_POWER_SYSTEMS_SKILL_ROOT` to a local Power Systems Coding Assist checkout before starting the development NCM API. It reads selected Grid usage notes and I/O contracts from commit `88e39a281f3836645dd39b3444f0a763f7861349` and verifies the three retrieval catalog digests. The notes carry exact qualified calls within the model's prompt budget. Retrieval preserves the task's original function prefix and verifier input. Requests with no matching reference or insufficient prompt space use their original conditioning. Unset the variable to run with routing alone. Historical feeder runs retain their original skill pin.

The [private evaluation runner](https://github.com/KupipiKuki/NCM_Expert_Clusters/tree/codex/python-feeder-blind-suite/evaluation) applies the shared policy in process against the frozen runtime. It records the candidate policy digest and actual retrieved record IDs. Keep the suite JSON frozen for paired comparisons.

Preserve source repository or dataset ID, revision, file or row identity, content hash, use and rights disposition, package target, verifier evidence, project family, and split role through the handoff. Import only approved training contributors into the freeze. Keep reference-only material out of training, and block unreviewed records, digest mismatches and holdout-family overlap. Compare manifests on replay.

Use the Coding Assistant Skill Framework plus existing Git-pinned selections as the interim skill builder. Add a converter or validator only when the live pilot demonstrates a missing field, unsupported input shape or manual handoff that cannot be reproduced. The existing Python snippet intake can run first. Native Godot projects and WindMil packages need intact fixtures and their own verifier profiles before admission.

Use the [Mistral CLI bridge](MISTRAL_CLI_BRIDGE.md) and local Qwen for bounded implementation and review after verifying the configured model identities. Prefer local helpers for private skill material. Send cloud helpers self-contained synthetic tasks and approved references. Keep blind inputs and expected outputs with independent QA. Require a command, exit status and evidence digest for each delegated check. Model output does not grant corpus admission or approve promotion.

## Parallel pilots and rollout

| Workload | Next deliverable |
| --- | --- |
| Godot and assets | Add one original Godot project and a blind GDScript edit with headless scene/gameplay assertions. Reuse the GLB import fixture for the asset handoff. Evaluate appearance separately. Use this pilot to settle how project bundles and asset licenses travel through the handoff. |
| WindMil | On Monday, build the test package for the actual installed build. Include an original synthetic feeder, a read-only Lua lookup, expected output, run commands and a result record. Use returned host evidence to set the supported skill scope. |
| MATLAB, Octave and distribution tools | Use the Simscape RC waveform and OpenDSS/AltDSS goldens as locked regressions. Add a different circuit for blind evaluation. Record MATLAB/Simscape, Octave/MATPOWER and OpenDSS engine verification separately. |
| Later clusters | Expand Python into data/reporting and general applications, then qualify Java, HTML/CSS and pinned build workers for C, C++, C#, Go and Rust. Follow with Common Lisp and host-specific AutoLISP, Blender and 2D/3D assets, CAD and LEGO/LDraw. Qualify Unity, Unreal, AutoCAD/BricsCAD and Fusion 360 against their own installed host versions. |

Close the first delivery when the three-platform release can be replayed from its manifest, the Python candidate has a recorded acceptance decision, and another developer can reproduce the private benchmark from the pinned inputs. A retrieval-backed cluster meets this milestone when it satisfies the measured workload.

See the [feasibility assessment](NCM_EXPERT_CLUSTER_FEASIBILITY.md), [skill-to-dataset workflow](SKILL_TO_DATASET_WORKFLOW.md), and [engineering cycle](engineering_cycle/implementation_plan.md) for source coverage and existing promotion procedures. The [Lessons Learned remediation plan](NCM_LESSONS_LEARNED_IMPLEMENTATION_AND_REMEDIATION_PLAN.md) covers local persistence, retrieval, and user-approved contributions to model releases.

Apply the [NCM I/O Contract Standard](NCM_IO_CONTRACT_STANDARD.md) when defining cluster interfaces and qualifying library, dataset, or asset inputs for a new build.

Use the [qualification handoff and GPU queue](NCM_QUALIFICATION_HANDOFF.md) to coordinate GPU work with backbone qualification and share verifier provisioning.
