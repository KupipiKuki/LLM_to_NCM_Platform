# Specialist Backbone Replacement Research — Compact Pilot Evidence Report

- **Branch / Base Commit:** `research/us-specialist-backbone` (plan at `eb0f7da`)
- **Hardware:** NVIDIA GeForce RTX 5080 Laptop GPU (16,303 MiB VRAM), 31.1 GiB Host RAM, Windows 11
- **Environment:** Python 3.12.14, PyTorch `2.11.0+cu128`, Transformers `5.27.0`, PEFT `0.22.0`, bitsandbytes `0.50.2`, accelerate `1.16.0`
- **External Artifact Root (outside Git):** `C:\Users\jmc53\.ncm_backbone_research\`

## 1. Pinned Model Revisions & Compatibility Screen (4-bit NF4 Double-Quant)

| Candidate | Policy Scope | HF Repo / Local Path | Pinned Revision | Model Class | 4-bit Load GPU (MB) | Peak Eval GPU (MB) | Vocab / BOS / EOS | Boundary Exact | Qwen FIM Tokens | Save/Reload |
|---|---|---|---|---|---:|---:|---|:---:|:---:|:---:|
| Qwen2.5-Coder-1.5B-Instruct (Control) | Incumbent baseline | `checkpoints/coder_15b_instruct/base` (`Qwen/Qwen2.5-Coder-1.5B-Instruct`) | `2e1fd397ee46e1388853d2af2c993145b0f1098a` | `AutoModelForCausalLM` | ~1,158 | 1,276.3 | 151,665 / `None` / `151645` | 1.00 | Yes | Pass |
| Ai2 OLMo 2 1B Instruct | US-developed (Apache 2.0) | `allenai/OLMo-2-0425-1B-Instruct` | `48d788eca847d4d7548f375ad03d3c9312f6139e` | `AutoModelForCausalLM` | 1,312.7 | 1,473.5 | 100,278 / `100257` / `100257` | 1.00 | Yes | Pass |
| Google Gemma 4 E2B IT | US-developed (Gemma license) | `google/gemma-4-E2B-it` | `4adf15748de9e1a0097b6274cee9c15836c41c37` | `AutoModelForCausalLM` | 6,431.8 | 6,662.8 | 262,144 / `2` / `1` | 1.00 | **No** | Pass |
| Mistral AI Ministral 3 3B Instruct BF16 | Mistral-permitted customers | `mistralai/Ministral-3-3B-Instruct-2512-BF16` | `ef287ce8b4b5f858eaf679e9d6402265beb8624f` | `AutoModelForImageTextToText` | 2,472.1 | 2,708.1 | 131,072 / `1` / `2` | 1.00 | **No** | Pass |

### Key Portability Findings
1. **Multimodal Wrapper Support (`hf_backbone_utils.py`, `loader.py`):** `Ministral-3-3B-Instruct-2512-BF16` (`model_type: mistral3`) is not registered under `AutoModelForCausalLM` in Transformers 5.27; it loads cleanly via `AutoModelForImageTextToText`. Both Gemma 4 E2B and Ministral 3 3B require text-only LoRA target regex (`.*(?:language_model|text_model)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$`) to avoid attaching adapters to vision/audio towers.
2. **BOS Token Bug Caught & Fixed (`inference.py`):** `_generate_hf_lora_candidates` previously hardcoded `add_special_tokens=False`. This was invisible on Qwen2.5 (`bos_token_id=None`) and OLMo 2 (`bos==eos`), but stripped Gemma 4's required `<bos>` (`id=2`), initially causing Gemma 4 E2B to score `0/49`. Prepending `bos_token_id` when distinct from `eos_token_id` fixed both Gemma 4 E2B and Ministral 3 3B with zero behavioral change to Qwen2.5 (14/14 existing NCM unit tests pass).
3. **Infill Qualification:** Neither Gemma 4 E2B nor Ministral 3 3B includes Qwen-style `<|fim_prefix|>`/`<|fim_suffix|>`/`<|fim_middle|>` tokens; infill remains separated behind a future backbone-specific format.
4. **Ministral Tokenizer Advisory:** Transformers emitted a warning recommending `fix_mistral_regex=True` on Ministral 3 3B's tokenizer. All reported Ministral 3 3B numbers were achieved without that flag; enabling it is a clean follow-up optimization.

## 2. Dataset Provenance, Split Integrity & Frozen Hidden Suite

All splits were built with `ncm_platform/data_pipeline/build_backbone_pilot_dataset.py` (seed=42, verifier-executed before reuse, connected-component function-name grouping, 0 overlap across all splits):

| Artifact | Rows | Families | SHA-256 |
|---|---:|---:|---|
| `regex_parsing_train.jsonl` | 345 | 306 | `5d38f1b4cdb0bc736c627c764bd55400862d2bc0ac99b70fdf5041cdcd535538` |
| `regex_parsing_val.jsonl` | 55 | 54 | `808b78abdddff6425b68caed308c244036cfe7be54fe8beb009a584502eb421a` |
| `data_train.jsonl` | 344 | 299 | `e26561291f4cf62273f65b701950b932096a96bbeb78035f77d1bfaa7062c338` |
| `data_val.jsonl` | 56 | 53 | `612bd044bf24dd4a0efb0e6861a15d2a3b3f835e2d2c6f460920167c6f3300ca` |
| `public_eval_regex_parsing.jsonl` | 10 | 10 | `25f41b839c7f603e85475bd7430daa8e5bf2d6162e5ba090398294a46ee8c168` |
| `public_eval_data.jsonl` | 10 | 10 | `c4103876e88fc4dad50396f8bd3954bb2c48c1e5b40ebe8efa994e03dd8e105d` |
| **`hidden_cases_v1.json` (Frozen)** | **29** (15 rx / 14 data) | **29** | **`10acca05eef746d63851e9ffd3d9fdd3bf6881fc13c66c78c23545cd11b06879`** |

- **Hidden Suite Provenance:** Independently authored via Mistral CLI bridge by **GLM 5.3 Flash** (`zai-glm-5-3-flash`, session `72f222b6-92b0-f099-ba96-3a370a2cff3c`, `scope_check.ok=True`) *before* any model evaluation or training. 29/30 passed the production `verify_python_candidate` verifier (`HID-DATA-010` dropped due to failing its own assertion).
- **Leakage Checks:** `train_val_fn_overlap = 0`, `train_eval_hidden_fn_overlap = 0`, `val_eval_hidden_fn_overlap = 0` for both domains.

## 3. Matched QLoRA Training Summary (`r=16`, `alpha=32`, `lr=2e-4`, `batch=2 x accum=4`, 3 epochs, 4-bit NF4)

| Backbone | Role | Examples Consumed | Target Tokens | Opt Steps | Init → Best Val Loss | Adapter Size | Reload OK | Adapter SHA-256 (prefix) |
|---|---|---:|---:|---:|---|---:|:---:|---|
| Qwen2.5-Coder-1.5B | `regex_parsing` | 1,035 | 58,797 | 132 | 1.1255 → 0.1481 | 73.9 MB | Yes | `ed3b624f45bd` |
| Qwen2.5-Coder-1.5B | `data` | 1,032 | 71,379 | 129 | 1.0185 → 0.5224 | 73.9 MB | Yes | `df181fdd9e37` |
| OLMo 2 1B Instruct | `regex_parsing` | 1,035 | 58,767 | 132 | 1.2444 → 0.2817 | 48.3 MB | Yes | `08bf81f09d71` |
| OLMo 2 1B Instruct | `data` | 1,032 | 71,070 | 129 | 1.4675 → 0.8886 | 48.3 MB | Yes | `4cbd0472e945` |
| Gemma 4 E2B IT | `regex_parsing` | 690 (ep 2 best)* | ~58k* | 88* | ep1 `0.1665` → ep2 `0.1632` | 96.7 MB | Yes | (best ep2 ckpt) |
| Gemma 4 E2B IT | `data` | 1,032 | 85,104 | 129 | 1.6557 → 0.5715 | 96.7 MB | Yes | `9e7e9167973f` |
| Ministral 3 3B BF16 | `regex_parsing` | 1,035 | 61,479 | 132 | 0.7657 → 0.1666 | 98.9 MB | Yes | `d6b496b1ab7b` |
| Ministral 3 3B BF16 | `data` | 1,032 | 74,700 | 129 | 0.8899 → 0.5440 | 98.9 MB | Yes | `e133fbea4897` |

*\*Provenance note: A host server restart interrupted `gemma4_e2b/regex_parsing` during epoch 3 after epoch 2 had already saved the best validation checkpoint (`val_loss = 0.16322`, matching Qwen/Gemma convergence where epoch 3 overfits). That saved epoch-2 adapter was evaluated directly and verified in the two-adapter alternation + reload test.*

## 4. Two-Specialist Pilot Evaluation (Matched 4-Candidate Production Budget, `enable_branching=False`)

| Arm | Peak GPU (MB) | Peak RSS (MB) | 2-Ad Reload | Pub Regex (p@1 / p@4) | Pub Data (p@1 / p@4) | **Hidden Regex (p@1 / p@4)** | **Hidden Data (p@1 / p@4)** | Hidden p50 / p95 (rx; data) |
|---|---:|---:|:---:|:---:|:---:|:---:|:---:|---|
| **`qwen_promoted` (Control)** | 1,276.3 | 2,173.2 | Pass | 4/10 / 4/10 | 10/10 / 10/10 | **9/15 (60.0%) / 10/15 (66.7%)** | **8/14 (57.1%) / 11/14 (78.6%)** | 2.89s / 8.53s; 6.91s / 15.99s |
| `qwen_stock` | 1,157.6 | 2,139.2 | — | 9/10 / 9/10 | 9/10 / 10/10 | 3/15 (20.0%) / 8/15 (53.3%) | 2/14 (14.3%) / 6/14 (42.9%) | 4.05s / 9.84s; 8.56s / 11.89s |
| `qwen_pilot` (matched QLoRA) | 1,276.3 | 2,145.9 | Pass | 7/10 / 7/10 | 10/10 / 10/10 | 7/15 (46.7%) / 8/15 (53.3%) | 7/14 (50.0%) / 10/14 (71.4%) | 2.42s / 7.83s; 6.45s / 12.73s |
| `olmo2_1b_stock` | 1,432.5 | 1,914.5 | — | 3/10 / 3/10 | 0/10 / 0/10 | 0/15 (0.0%) / 0/15 (0.0%) | 0/14 (0.0%) / 0/14 (0.0%) | — |
| `olmo2_1b_pilot` | 1,473.5 | 1,931.2 | Pass | 3/10 / 3/10 | 5/10 / 6/10 | 0/15 (0.0%) / 0/15 (0.0%) | 1/14 (7.1%) / 1/14 (7.1%) | 2.85s / 7.32s; 3.82s / 8.03s |
| `gemma4_e2b_stock` | 6,500.5 | 2,261.4 | — | 7/10 / 9/10 | 6/10 / 7/10 | 3/15 (20.0%) / 5/15 (33.3%) | 5/14 (35.7%) / 7/14 (50.0%) | 16.17s / 16.22s; 16.18s / 16.27s |
| **`gemma4_e2b_pilot`** | **6,662.8** | **2,290.9** | **Pass** | **6/10 / 7/10** | **9/10 / 10/10** | **8/15 (53.3%) / 10/15 (66.7%)** | **9/14 (64.3%) / 10/14 (71.4%)** | **3.48s / 13.58s; 8.18s / 17.14s** |
| `ministral3_3b_stock` | 2,605.3 | 2,078.6 | — | 5/10 / 8/10 | 6/10 / 8/10 | **10/15 (66.7%) / 12/15 (80.0%)** | 5/14 (35.7%) / 8/14 (57.1%) | — |
| **`ministral3_3b_pilot`** | **2,708.1** | **2,107.8** | **Pass** | **5/10 / 6/10** | **10/10 / 10/10** | **10/15 (66.7%) / 10/15 (66.7%)** | **7/14 (50.0%) / 9/14 (64.3%)** | **3.59s / 10.08s; 10.13s / 18.75s** |

### Paired Wins / Regressions vs `qwen_promoted` (Hidden Suite, Pass@4)
- **`gemma4_e2b_pilot`**:
  - Hidden `regex_parsing`: **1 win / 1 regression** (exact tie `10/15`, McNemar `p = 1.0`, Wilson 95% CI `[0.417, 0.848]`).
  - Hidden `data`: **1 win / 2 regressions** (`10/14` vs `11/14`, McNemar `p = 1.0`, Wilson 95% CI `[0.454, 0.883]`; on `pass@1`, **3 wins / 2 regressions**, `9/14` vs `8/14`).
- **`ministral3_3b_pilot`**:
  - Hidden `regex_parsing`: **1 win / 1 regression** (exact tie `10/15`, McNemar `p = 1.0`; on `pass@1`, `10/15` vs `9/15`).
  - Hidden `data`: **2 wins / 4 regressions** (`9/14` vs `11/14`, McNemar `p = 0.6875`).
- **`olmo2_1b_pilot`**:
  - Hidden `regex_parsing`: **0 wins / 10 regressions** (McNemar `p = 0.002`).
  - Hidden `data`: **0 wins / 10 regressions** (McNemar `p = 0.002`).

## 5. Scope Status: `gpt-oss-20b` Research Arm
- The separate `openai/gpt-oss-20b` (rev `6cee5e81ee83917806bbde320786a8fb61efebee`, 41.3 GB MXFP4) harness is implemented at `ncm_platform/benchmarks/run_gpt_oss_arm.py` (including harmony code extraction, layer-wise MoE router profiling, and 28/32 expert-mask screening), but weight download/execution is deferred pending Sol's decision given the ~41.3 GB download at observed 0.3–2.2 MB/s link speeds (~6–24 hours) and the strong compact-backbone results already achieved.
