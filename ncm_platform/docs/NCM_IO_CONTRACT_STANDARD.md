# NCM I/O Contract Standard

Use `ncm-io/1` for new or changed functions, service interfaces, files, and host or model handoffs. Apply it when qualifying a library, skill, code corpus, or visual dataset for a new NCM build. Specify the application policy separately from a library's observed behavior. A library default, a project choice, and an assumption awaiting verification carry different evidence.

## What to record

| Field | Requirement |
| --- | --- |
| `standard` and `interface` | Use `ncm-io/1` and name the operation, API, or artifact boundary. |
| `environment` | Give the target runtime or host version and the package or tool versions in `dependencies`. Use the empty map for standard-library-only code. Preserve the observed verification environment and revision with the evidence. |
| `inputs` and `outputs` | List named ports with `type`, `shape`, and `units`. State collection element types, length or dimension conventions, axis or field ordering, unit and sign conventions, and file formats where relevant. Use `scalar`, `unitless`, or `not_applicable` when accurate. Use an explicit no-value port for an interface without an argument or return value. |
| `handling` per port | Give separate `missing`, `empty`, `none`, and `nan` policies. Each has a `policy` of `accept`, `reject`, `normalize`, or `not_applicable` and a `behavior` specifying the outcome or reason. Cover omitted arguments or fields, zero-length values, explicit nulls, and numeric NaN independently. State element and container behavior separately in the description when they differ. |
| `errors` | Identify expected exceptions, validation outcomes, error/status results, or side effects that signal failure. State whether failure leaves outputs incomplete. |
| `verification` | Provide `status` of `planned` or `passed`, the verifier and its evidence reference, and named checks. Include `interface.normal` and applicable type, shape, unit, and edge-case checks per port. The same executable test may cover several obligations. Use reviewed passing evidence for training admission. |
| `prompt_contract` | For code training rows, supply a brief statement of the relevant obligations in the language and syntax of the source. Include that text in the model-visible `header` and keep `full_code` aligned with the header. Retain the full typed contract with the row. |

Each check uses `target`, `scenario`, and `test`. For example, `{"target":"inputs.samples","scenario":"empty","test":"test_no_samples_returns_zero"}` links an empty-input rule to a test. Document `not_applicable` with a reason where the type or boundary makes that case impossible. For a visual asset, a port can be an image, mesh, or project bundle. Specify dimensions or coordinate conventions, file/channel types, version, and missing or corrupt resource behavior.

The [relay function example](../config/relay_io_contract.example.json) shows a complete declaration with planned tests. Its planned status keeps it out of a training build until the checks pass and the evidence is recorded.

### Review and verification

Test the supported case, boundary types and shapes, relevant unit conversions, and the declared policy for every applicable edge case. Test output types and units as well as input validation. Confirm that the published version and the executing host match the recorded environment. A structured `passed` claim references execution evidence. The admission validator checks completeness and relationships and Corpus Architect reviews the underlying evidence, rights, and suitability.

Keep the compact obligation in generation context and the executable assertion in the verifier. A type annotation or API signature alone leaves application policy such as an empty-list default unspecified. Use separate reviewed source families for training and evaluation.

## Admission paths

1. **Libraries and skills.** Use skill selection `schema_version: 2`. Put an `io_contract` on every training candidate and callable or artifact reference. For background material with no interface, supply an `io_context_reason`. NCM intake pins source bytes and the contract digest. Corpus Architect exposes the contract and verifier evidence for approval.
2. **Harvested datasets.** Use Dataset Harvester for source acquisition and export checks. Join accepted candidates to their versioned contracts during curation and preserve source, release, license, and family evidence. Record any unknown policy as a review gap. Leave unresolved rows out of the new build. Pass Corpus Architect-approved contributor IDs and reviewed rows to corpus admission.
3. **Training.** Freeze approved code inputs with `python -m data_pipeline.admit_corpus` from `ncm_platform`. New corpus inputs and the shared LoRA and VQ training loader enforce passing contracts with an excerpt in the training header. New visual releases enforce the same I/O contract against their asset records. The validated records retain contract metadata and the new manifests identify the standard.

```powershell
python -m data_pipeline.admit_corpus --skill-rows reviewed-skill.jsonl --harvester-rows reviewed-harvest.jsonl --approved-source approved-dataset-id --holdout eval.jsonl --out frozen-corpus
```

Historical selections and pre-contract training inputs are available through the explicit legacy replay mode. Existing approved release artifacts retain their original digests. Add contracts when qualifying a new version of a previously approved library or dataset. The checked-in Power Systems catalog pins continue to resolve the existing source revision. Add typed entries to the next catalog revision, then repin the digest and qualify retrieval. The Grid formatter renders a contract when its retrieved record contains one.

The [shared validator](../runtime/io_contract.py), [skill intake](../data_pipeline/stage_skill_examples.py), and [corpus admission](../data_pipeline/admit_corpus.py) implement the mechanical checks.
