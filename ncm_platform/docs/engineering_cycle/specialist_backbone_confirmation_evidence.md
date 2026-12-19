# Specialist Backbone Replacement — Corrected Confirmation Evidence Report

- **Branch / Evaluation Commits:** `research/us-specialist-backbone`
  - Blind confirmation suite & 4 Sol fixes committed cleanly at **`e82487cf2d2164def38cd7d40ec99dc1055337a3`** (`git_dirty: false`)
  - Co-resident controller parity committed cleanly at **`7f4e4ed005160c11f394ac2c981f5c2dd91b7875`** (`git_dirty: false`)
- **Locked Protocol:** `ncm_platform/docs/engineering_cycle/specialist_backbone_confirmation_protocol.md`
- **Serving Registry:** Promoted 27-expert registry (`config/registry_v32_15b_27experts.json`) remains pinned and untouched.
- **External Artifact Root (outside Git):** `C:\Users\jmc53\.ncm_backbone_research\`

## 1. Closure of All 4 Sol Pilot Review Findings (18/18 Focused Regressions Passing)

1. **Strict Post-Selection Blind Grading (`run_backbone_pilot_eval.py`):** `evaluate_domain_blind` passes ONLY `public_unit_tests` (1 visible smoke test) into `NCMInferenceEngine.generate_candidates`. Independent `hidden_unit_tests` (3 edge-case assertions) execute strictly post-selection on the single chosen artifact (`resp.code`). Verified by `test_finding1_blind_eval_never_passes_hidden_tests_to_selection`.
2. **Immutable Identity & Revision-Aware Reload (`loader.py`, `hf_backbone_utils.py`, `run_backbone_pilot_eval.py`):** `LatentPoolSpec` and both `_pool_backbone_signature` / `_existing_pool_signature` now include `revision` and `fix_mistral_regex`. Every confirmation receipt binds `git_commit`, `git_dirty`, `model_repo`, `model_revision`, `fix_mistral_regex`, `regex_adapter_sha256`, `data_adapter_sha256`, and dataset SHA-256 digests. Verified by `test_finding2_loader_revision_and_tokenizer_flag_trigger_reload`.
3. **Separated Identity & Functional Reload Check (`run_backbone_pilot_eval.py`):** `verify_two_adapter_alternation_and_reload` picks known passing fixtures for both roles, verifies functional pass pre- and post-reload, reports `identity_ok` and `functional_ok` separately, and requires BOTH for `ok=True`. Verified by `test_finding3_reload_check_separates_identity_and_functional`.
4. **`gpt-oss` Router Mask Hook Repair (`run_gpt_oss_arm.py`):** Hook masks `router_logits` with `-inf` and recomputes `(router_scores, router_indices)` via `torch.topk` + `softmax`. Verified against `transformers.models.gpt_oss.modeling_gpt_oss.GptOssTopKRouter` by `test_finding4_gpt_oss_router_mask_excludes_masked_experts` (`gpt-oss-20b` remains deferred).

## 2. Fresh Frozen Blind Confirmation Suite (`blind_confirmation_v2.json`)

- **Author:** GLM 5.3 Flash (`zai-glm-5-3-flash`, `ncm-qaqc`, sessions `fc6cfd1b-6e96-4864-94c4-f7fd6439918f` & `5612cb4a-6dc0-b7c9-27c4-20f5daf1b71b`, both `bridge.ok=True`, `scope_check.ok=True`).
- **Frozen File:** `C:\Users\jmc53\.ncm_backbone_research\datasets\confirm_v2\blind_confirmation_v2.json`
- **SHA-256:** `bc4da53c684fd0977601b5437971e2e0ee9aa8b0aea8b6d939dee5730152d7d2`
- **Composition:** **33 verified blind cases** (**18 `regex_parsing`** + **15 `data`**); 40 authored, 4 dropped for `pilot_v1` function-name overlap (`dup_words`, `dollar_amounts`, `pct_change_by_group`, `sort_records`), 3 dropped for failing their own hidden assertion. **0 function-name overlap** with `pilot_v1` train/val/public/v1-hidden.
- **Multi-Seed Evaluation:** 3 fixed seeds (`42, 137, 271`) → **54 blind `regex_parsing` trials** and **45 blind `data` trials** (99 blind trials per arm).

## 3. Clean 3-Epoch Confirmation Adapter Provenance (Matched Budget: `r=16`, `alpha=32`, 3 epochs, 4-bit NF4)

| Backbone | Role | Tokenizer Pin | Opt Steps | Init → Best Val Loss | Reload Verified | Adapter SHA-256 |
|---|---|---|---:|---|:---:|---|
| `gemma4_e2b` | `regex_parsing` | default | 132 | ep1 `0.1663` → ep2 `0.1639` (ep3 `0.1774`) | Yes | `29452f0a2dd03e4abf937872ed4c9987c5f91ece3917262715220184ec18bea1` |
| `gemma4_e2b` | `data` | default | 129 | `1.6557` → `0.5715` | Yes | `9e7e9167973f05801fcd41d6e794033c72b75df86dad6adb9af7448fbe943936` |
| `ministral3_3b` | `regex_parsing` | `fix_mistral_regex=True` | 132 | 3 full epochs | Yes | `799738463fb0e6d88606769f21df0031c27571ca7f5ad8bd51fc90fb3d8eb6b8` |
| `ministral3_3b` | `data` | `fix_mistral_regex=True` | 129 | `0.8899` → `0.5413` | Yes | `e14288755ab1ebdeb7d357ead6b5dbff3cc4e520ce3d2afc38f0828f0f952b59` |

## 4. 3-Seed Blind Post-Selection Confirmation Results (`git_commit = e82487cf`, `git_dirty = False`)

| Arm | Policy Track | Blind Regex (Mean ± Std; Pooled) | Δ vs Control (W/R, McNemar p) | Blind Data (Mean ± Std; Pooled) | Δ vs Control (W/R, McNemar p) | Reload (`ok / id / fn`) | Predeclared Margin Gate (≥ -5.0 pp both roles) |
|---|---|---:|---|---:|---|:---:|:---:|
| **`qwen_promoted` (Control)** | Incumbent | **27.8% ± 0.0%** (`15/54`) | — | **46.7% ± 6.7%** (`21/45`) | — | `True / True / True` | Control |
| **`gemma4_e2b_confirm`** | **US-developed** | **37.0% ± 3.2%** (`20/54`) | **+9.2 pp** (`5W / 0R`, `p=0.0625`) | **48.9% ± 3.9%** (`22/45`) | **+2.2 pp** (`6W / 5R`, `p=1.0`) | **`True / True / True`** | **PASS (+9.2 pp, +2.2 pp)** |
| `ministral3_3b_stock_fixed` | Mistral-permitted (stock) | **42.6% ± 3.2%** (`23/54`) | **+14.8 pp** (`11W / 3R`, `p=0.0574`) | 40.0% ± 6.7% (`18/45`) | -6.7 pp (`10W / 13R`, `p=0.6776`) | N/A (stock) | Misses data by 1.7 pp |
| `ministral3_3b_confirm_fixed` | Mistral-permitted (adapted) | **38.9% ± 0.0%** (`21/54`) | **+11.1 pp** (`6W / 0R`, `p=0.0312`) | 35.5% ± 3.9% (`16/45`) | -11.2 pp (`4W / 9R`, `p=0.2668`) | **`True / True / True`** | **FAIL on data (-11.2 pp)** |

### Specialist Latency & Standalone Footprint (3-Seed Means)
- `qwen_promoted`: regex `p50=6.84s / p95=11.68s`, data `p50=8.34s / p95=18.88s`, standalone `alloc=1,276 MB`, `device=1,692 MB`, `RSS=2,151 MB`.
- `gemma4_e2b_confirm`: regex `p50=9.26s / p95=37.23s`, data `p50=14.91s / p95=39.71s`, standalone `alloc=6,663 MB`, `device=7,141 MB`, `RSS=2,283 MB`.
- `ministral3_3b_stock_fixed`: regex `p50=4.41s / p95=13.94s`, data `p50=3.32s / p95=9.54s`, standalone `alloc=2,597 MB`, `device=3,048 MB`, `RSS=2,078 MB`.
- `ministral3_3b_confirm_fixed`: regex `p50=5.82s / p95=19.89s`, data `p50=6.13s / p95=19.21s`, standalone `alloc=2,708 MB`, `device=3,019 MB`, `RSS=2,127 MB`.

## 5. Full-Stack Co-Resident VRAM & Controller-to-Specialist Parity (`git_commit = 7f4e4ed`, `git_dirty = False`)

Measured via `nvidia-smi memory.used` with production **`Qwen3.5-4B-Q4_K_M.gguf`** running on `llama.exe serve` (`-c 8192 -ctk q8_0 -ctv q8_0 -ngl 99 --reasoning-budget 1024 --jinja`, `max_tokens=1536`) alongside the loaded two-adapter specialist pool on the same 16,303 MiB RTX 5080 Laptop GPU:

| Arm | Idle Device VRAM | Controller-Only VRAM | Co-Resident Loaded VRAM | **Co-Resident Peak VRAM** | Headroom on 16 GiB | `< 14.5 GiB` Gate | Controller Routes Correct | End-to-End Smoke Verified |
|---|---:|---:|---:|---:|---:|:---:|:---:|:---:|
| `qwen_promoted` | 208 MiB | 3,271 MiB | 4,755 MiB | **4,907 MiB** (4.79 GiB) | 11.13 GiB | **PASS** | 2/2 (`True`) | 1/2 (data pass; rx W2-RX-001 known Qwen fail) |
| **`gemma4_e2b_confirm`** | 299 MiB | 3,357 MiB | 10,266 MiB | **10,591 MiB** (10.34 GiB) | **5.58 GiB** | **PASS** | **2/2 (`True`)** | **2/2 (`True`)** |
| `ministral3_3b_confirm_fixed` | 433 MiB | 3,498 MiB | 6,135 MiB | **6,376 MiB** (6.23 GiB) | **9.70 GiB** | **PASS** | **2/2 (`True`)** | 1/2 (data pass; rx W2-RX-001 fail) |

## 6. Key Findings for Sol's Qualification Decision
1. **Gemma 4 E2B IT (`gemma4_e2b_confirm`) passes EVERY predeclared confirmation gate:** outperforms `qwen_promoted` on BOTH blind post-selection roles (`+9.2 pp` regex, `+2.2 pp` data across 3 seeds), passes separated `identity_ok` + `functional_ok` reload, passes controller-to-specialist routing & execution 2/2, and runs co-resident with `Qwen3.5-4B` at **10.34 GiB peak device VRAM** (5.58 GiB headroom on 16 GiB). Main operational tradeoff is higher specialist `p95` latency (`37–40s` vs Qwen `12–19s`) and 5.5 GiB higher co-resident VRAM than Qwen.
2. **Ministral 3 3B (`fix_mistral_regex=True`) is a split result:** strong compact footprint (**6.23 GiB** co-resident VRAM), fast latency (`p50 3.3–6.1s`), and **statistically significant win over Qwen on blind `regex_parsing`** (`+11.1 pp`, `6W/0R`, `p=0.0312` adapted; `+14.8 pp` stock), **but both stock (-6.7 pp) and adapted (-11.2 pp) miss the predeclared -5.0 pp `data` margin** — indicating the current `data` QLoRA recipe regresses Ministral on blind `data` (`40.0% → 35.5%`) and needs a `data`-adapter recipe fix before qualification.
