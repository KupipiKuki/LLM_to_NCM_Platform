# Skill libraries and dataset intake

New library selections and dataset releases follow the [NCM I/O Contract Standard](NCM_IO_CONTRACT_STANDARD.md). Add versioned contracts and executable evidence during curation, carry them through Corpus Architect review, then use corpus admission to qualify new training inputs.

The Coding Assistant Skill Framework already supplies the authoring process, evidence labels, version scope, retrieval checks and validation levels. Use that framework for new Python package families and the existing libraries as evidence sources. Add a reviewed selection when examples are ready for corpus review. The selection supplies the missing handoff fields: source commit, raw byte digest, example path or JSON pointer, declared use, rights disposition, project family and execution status. [Framework template](https://github.com/KupipiKuki/coding_assistant_framework_skill/blob/25feceea8490f42c4b7079b1e8a3a62b4523d80d/Coding_Assistant_Skill_Framework_Template.md)

| Library | What it contributes | First validation |
| --- | --- | --- |
| Godot | Version-specific JSON catalogs, subsystem lookup, golden GDScript, and project tests. The example selection stages one 2D controller as a candidate. Keep 4.7 pinned for this pilot. Godot's archive lists 4.8 stable, so qualify upgrades separately. | Build an original 2D scene and test movement, jump and landing headlessly on the pinned editor. Use separate source projects for evaluation. [Godot library](https://github.com/KupipiKuki/Godot_AI_Coder_Reference/tree/6af8ba108702b9f08e5eaf3865c52d7b136f0d99) · [Release archive](https://godotengine.org/download/archive/) |
| WindMil | Source-labeled Lua function, field, script and export catalogs, plus `.std` and `.mpt` example files. The example selection inventories the instructions as reference material. | Establish the installed WindMil build and confirm training rights per source artifact. Test a read-only catalog-backed Lua task first. Treat the subdivision export as provisional until a host import check with the matching equipment data. [WindMil library](https://github.com/KupipiKuki/milsoft_windmil_lua_coding_assist/tree/4faa35c3ad7a829233a47492f55e79148803ae00) |
| Power Systems | The skill records 11 validated examples for MATPOWER, pandapower and PyPSA. The [selection](../config/skill_intake/power_systems.json) stages two Python power-flow examples as one family and inventories the updated regression baselines. | The pinned pandapower replay passed the two-bus voltage and island check and the time-series baseline. Replay PyPSA and Octave MATPOWER in their respective pinned environments. [Pandapower validation](https://github.com/KupipiKuki/Power_Systems_Coding_Assist/blob/7072c3177aaf11c7a4a77498709abb70345000db/docs/validation/p2_pandapower_two_bus.md) |
| OpenDSS and AltDSS | Owner-accepted v1.0.0 includes versioned API catalogs, 19 recorded runtime examples, two snapshot goldens and a daily-profile golden. The [selection](../config/skill_intake/opendss_altdss.json) stages a transformer example and inventories the fixture index. | Replay IEEE 13 snapshot on the pinned engine, then IEEE 34 and the IEEE 13 daily profile. Use the published goldens for regression and separate task families for blind evaluation. The release's wrapper comparison shares a single engine. [Release record](https://github.com/KupipiKuki/OpenDSS_AltDSS_Coding_Assist/blob/eb6d8c3ce120d2ee58e189093546128078caa313/docs/release/README.md) |
| Power Systems Simulation | The owner verified the corrected Simscape RC pilot in MATLAB R2026a Update 2. The saved 605-sample waveform independently passed the analytic comparison with 9.923 µV maximum error against a 20 mV tolerance. | The [selection](../config/skill_intake/power_systems_simulation.json) inventories the verified source and result record at the pushed revision. Replay the RC case as a regression fixture on a MATLAB/Simscape worker and reserve a different circuit family for blind cluster evaluation. [Simscape validation](https://github.com/KupipiKuki/Power_Systems_Simulation_Coding_assist/blob/71e9bf6f1854487e45bff6cd5cb7b7bfd8087c39/simulation_library/examples/simscape_rc/validation.json) |

## Stage and inspect

Run from the NCM Platform repository root. Use `--from-git` with a local checkout to read the exact blobs at the selected commit, independent of working-tree edits and line endings. Without that flag, use a directory containing the exact source file bytes. Use a fresh output directory for each packet.

```powershell
python -m ncm_platform.data_pipeline.stage_skill_examples --selection ncm_platform/config/skill_intake/godot_4_7.json --skill-root <godot-source-dir> --output <packet-dir> --legacy-replay
```

The Power Systems 0.1.1 and Simulation 0.1.0 selections currently pin local release branches. Use the cloned repositories that contain those commits. The Simulation selection preserves the completed solver validation records as reference evidence while NCM's host-specific simulation verifiers are being qualified.

Run from the Corpus Architect repository root using the same packet path.

```powershell
python -m corpus_architect inspect-skill --packet <packet-dir>
```

The intake command reads explicit file selections. A `reference` entry records provenance without exporting source text to JSONL. A `training_candidate` entry emits a trainer-shaped row with source revision, family and evidence. For a code string inside a JSON catalog, supply a `selector` such as `/artifacts/0/body` using the actual catalog path. The header must match complete leading lines and leave a completion. The source files, examples and tests remain external to the packet. Corpus Architect checks packet digests, candidate coverage and lineage, and reports the pending review. Keep pending rows out of training inputs.

## Three-platform proof

Use a Python calculator skill as the first integrated dataset pilot. It exercises the Harvester's supported Python acquisition path and lets the team reuse the existing NCM Python training and qualification path.

1. **NCM Platform.** Define the calculator task families, the pinned packages, a baseline specialist and independent test fixtures. Stage original skill examples with the intake command.
2. **Corpus Architect and Dataset Harvester.** Inspect the skill packet. Open a separate Corpus Architect harvest request for gaps in the package examples. Corpus Architect invokes Dataset Harvester for pinned upstream candidates, reviews its export evidence, and records suitability and approved contributors. Review skill examples against the same intended workload with separate provenance and rights evidence.
3. **NCM Platform.** Freeze the approved skill and harvested rows against a blind suite. Compare the incumbent, versioned skill retrieval and a staged adapter. Record group splits, correctness, routing and rollback evidence before accepting a specialist.

The Godot and WindMil packets exercise the skill branch of this workflow. The current Harvester and Corpus Architect harvest request contract has no Godot project or WindMil Lua source/verifier profile. Keep each native project and test fixture intact and add a targeted source path and host verifier before treating either as a full three-platform dataset proof. The Python-first pilot can proceed with the existing harvest contract. [Dataset Harvester](https://github.com/KupipiKuki/Dataset-Harvester) · [Corpus Architect handoff](https://github.com/KupipiKuki/Corpus-Architect/blob/main/docs/HARVEST_HANDOFF.md) · [NCM qualification harness](../benchmarks/run_p3_specialist_qualification.py)

## Offline proof results

- Verified the Git blob IDs and source SHA-256 values for the pinned Godot controller and WindMil instructions. Corpus Architect inspected one Godot candidate and one reference-only WindMil entry. Source modification and packet tampering were both rejected.
- Validated Corpus Architect request `REQ-2026-12-12-001` and passed its generated config to Dataset Harvester's real config validator.
- NCM independently verified the archived Harvester release zip and all 30 file checksums. Its corpus freezer accepted a disposable original Python calculator record from a skill packet alongside eight rows from allowed release contributors. This verifies the input format and freeze path. Behavioral qualification, a new live harvest, a blind comparison and model training were outside that offline run.
