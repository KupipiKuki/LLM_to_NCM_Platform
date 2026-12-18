# Specialist Backbone Replacement — Locked Confirmation Protocol

- **Authorized By:** Sol (`sol-backbone-pilot-review.md`)
- **Branch:** `research/us-specialist-backbone`
- **Serving Registry Policy:** Promoted 27-expert registry (`config/registry_v32_15b_27experts.json`) remains pinned and untouched. All confirmation runs use isolated scratch registries.

## 1. Arms Under Confirmation

| Arm | Policy Scope | Model Repo & Pinned Revision | Tokenizer Pin | Training Budget |
|---|---|---|---|---|
| `qwen_promoted` | Incumbent control | `Qwen/Qwen2.5-Coder-1.5B-Instruct` @ `2e1fd397ee46e1388853d2af2c993145b0f1098a` | default | Promoted adapters |
| `gemma4_e2b_pilot` | US-developed lead | `google/gemma-4-E2B-it` @ `4adf15748de9e1a0097b6274cee9c15836c41c37` | default (`<bos>` prepended) | 3 epochs (`132` regex / `129` data steps, `r=16`, 4-bit) |
| `ministral3_3b_stock` | Mistral-permitted stock | `mistralai/Ministral-3-3B-Instruct-2512-BF16` @ `ef287ce8b4b5f858eaf679e9d6402265beb8624f` | **`fix_mistral_regex=True`** | None (stock) |
| `ministral3_3b_pilot` | Mistral-permitted adapted | `mistralai/Ministral-3-3B-Instruct-2512-BF16` @ `ef287ce8b4b5f858eaf679e9d6402265beb8624f` | **`fix_mistral_regex=True`** | 3 epochs (`132` regex / `129` data steps, `r=16`, 4-bit) |

*(Closed: `OLMo 2 1B Instruct`. Deferred: `openai/gpt-oss-20b`.)*

## 2. Blind Evaluation & Multi-Seed Protocol

1. **Fresh Blind Suite (`blind_confirmation_v2.json`):** Independently authored and frozen by **GLM 5.3 Flash (`ncm-qaqc`)** prior to confirmation evaluation. Target size: **40 verified cases** (`20 regex_parsing`, `20 data`), zero function-name and zero semantic-contract-family overlap with `pilot_v1` train/val/public/v1-hidden.
2. **Strict Post-Selection Hidden Grading:** Each case carries:
   - `public_unit_tests`: 1 visible smoke assertion passed to `NCMInferenceEngine.generate_candidates` (`num_candidates=4`, `enable_branching=False`) for candidate selection.
   - `hidden_unit_tests`: 2–4 independent hidden assertions executed **strictly post-selection** on the single chosen artifact (`resp.code`). Hidden assertions NEVER enter generation or candidate selection.
3. **Multi-Seed Variance:** Every arm is evaluated across **3 fixed seeds (`42, 137, 271`)** yielding 60 blind `regex_parsing` and 60 blind `data` trials per arm. Report per-seed pass rates, multi-seed mean ± std, pooled pass rate, paired wins/regressions vs `qwen_promoted`, and p50/p95 latency.
4. **Immutable Receipt Binding:** Every evaluation JSON binds `git_commit`, `git_dirty`, `model_repo`, `model_revision`, `fix_mistral_regex`, `regex_adapter_sha256`, `data_adapter_sha256`, dataset SHA-256 digests, and `selection_mode`.

## 3. Predeclared Qualification Margins & Gates

A candidate arm passes confirmation for its policy track if ALL of the following hold:
1. **Per-role Blind Quality Margin:** Multi-seed mean post-selection hidden pass rate within **-5.0 percentage points** of `qwen_promoted` on **both** `regex_parsing` and `data`.
2. **Shared-Backbone Reload Gate (adapted arms):** `two_adapter_reload_check.ok == true`, with both `identity_ok == true` AND `functional_ok == true` (verified pre- and post-reload on known passing fixtures for both roles).
3. **Full-Stack Co-Resident Memory & Controller Parity:** With the production `Qwen3.5-4B-Q4_K_M.gguf` controller running at 8K context (`q8_0` KV cache) on the same 16 GiB RTX 5080 GPU:
   - Peak device-level VRAM (`nvidia-smi memory.used`) stays **< 14.5 GiB (14,848 MiB)** without OOM.
   - Controller-to-specialist JSON routing and verified execution succeed for both `regex_parsing` and `data`.
