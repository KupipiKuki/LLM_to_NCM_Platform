# Specialist backbone replacement research

The first replacement target is the shared specialist backbone used by the 27 promoted adapters. Start from the finalized integration commit `5292ba8` and keep the promoted serving profile as the comparison control. The first milestone for this branch is a reproducible, verifier-graded comparison of two replacement backbones using two specialist roles.

## Candidate order

| Candidate | Role in the pilot |
| --- | --- |
| Qwen2.5-Coder-1.5B-Instruct | Compare against the promoted adapter for operational parity. Train a separate reference adapter on the pilot data to isolate the effect of changing the backbone where that use is permitted. |
| Ai2 OLMo 2 1B Instruct | First compact candidate. Its model card publishes its training lineage and lists Apache 2.0. Keep the corresponding OLMo 2 1B base as a follow-up if task-specific adaptation of the untuned checkpoint warrants a comparison. |
| Google Gemma 4 E2B IT | Second candidate. Compare actual co-resident memory and coding quality. The E2B designation describes effective size and the model card lists 5.1B including embeddings. |
| Mistral AI Ministral 3 3B Instruct BF16 | Include in the initial screen for customers whose approved model list permits Mistral. Compare stock and QLoRA-adapted quality on the same two specialists. |
| Microsoft Phi-4-mini-instruct | Reserve candidate if the initial models fail on verified coding quality and available memory permits another comparison. |

[OLMo Instruct](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct) · [OLMo base](https://huggingface.co/allenai/OLMo-2-0425-1B) · [Gemma E2B](https://huggingface.co/google/gemma-4-E2B-it) · [Ministral 3 3B Instruct BF16](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16) · [Ministral 3 3B Base](https://huggingface.co/mistralai/Ministral-3-3B-Base-2512) · [Phi-4-mini](https://huggingface.co/microsoft/Phi-4-mini-instruct)

Keep the policy split explicit. OLMo and Gemma remain the first-pass candidates for customers requiring a US-developed backbone. Evaluate Ministral alongside them when the customer permits Mistral. Use its BF16 Instruct checkpoint as the starting weights for QLoRA. Keep the Apache 2.0 Base checkpoint as a separate custom post-training comparison. Validate the native Transformers and PEFT load, adapter save/reload, and actual 4-bit serving footprint before comparing results.

## First experiment

1. Pick `regex_parsing` and `data`. Regex has an existing Step 3 corpus and verifier path to build on. Data transformations add a different task family and test whether two independently trained adapters can share and switch on one replacement backbone.
2. Use the dataset builder to record source and teacher lineage, usage rights, inputs, expected behavior, and executed verifier outcomes. Verify any existing records before reusing them. Split by contract or source family, deduplicate across splits, and keep independently authored hidden tests inaccessible during training and candidate selection. Maintain a separate training-data profile for customers whose policy also restricts teacher-model provenance.
3. Pin the official weight and tokenizer revisions, loader dependencies, precision, and prompt format. Start with ordinary header-to-body completion at the existing 512-token specialist limit. Check prompt/target boundaries after tokenization and validate candidate-specific LoRA target modules, EOS/PAD behavior, and save/reload. Existing LoRA training accepts a base-model argument, but the Step 3 regex trainer hardcodes the incumbent local base and both the general trainer and runtime use Qwen-style FIM tokens. Qualify infill separately behind a backbone-specific format after completion works.
4. Compare each stock candidate and its task-trained adapter on the same examples, rank, optimizer update budget, and candidate budget. Report results per role, alongside the existing promoted adapter and matched Qwen training reference when available. Use the same verifier and record pass@1, verified success with the production four-candidate budget, paired wins and regressions, p50/p95 latency, and peak GPU and host memory. Report uncertainty and the amount of training data actually consumed per arm.
5. Load both trained adapters on one candidate backbone in a scratch registry. Verify alternation between the two specialists, expert identity, backbone reuse, and a clean reload. Use the existing controller for integration parity where permitted, and a fixed dispatch harness for the backbone-only check. This phase qualifies specialist weights. The controller remains a separate replacement decision for customers whose policy covers the full stack.

## Decision on a custom model

Start with task-specific QLoRA on the best compact backbone. If the initial candidates show a repeatable failure across task families, compare a shared code-and-contract adaptation pass followed by separate specialist adapters against direct QLoRA on the same starting checkpoint. Consider a bespoke architecture or training from scratch only after the smaller experiment establishes a concrete quality, latency, or memory gap.

Before confirmation, freeze the holdout, resource budgets, and acceptable per-role quality margin against the promoted baseline. Advance beyond the pilot only after the two-adapter runtime test and independently verified quality comparison. Store weights and datasets outside Git, with revisions and hashes in the experiment records.
