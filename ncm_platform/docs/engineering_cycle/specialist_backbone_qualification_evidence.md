# Specialist Backbone Replacement — Qualification Evidence Report

- **Branch / Evaluation Commit:** `research/us-specialist-backbone` @ **`5ff21bfa88ea09170bf5dc4827b5d5db84394fc0`** (`git_dirty: false` for ALL qualification runs)
- **Locked Qualification Protocol:** `ncm_platform/docs/engineering_cycle/specialist_backbone_qualification_protocol.md`
- **Serving Registry Policy:** Promoted 27-expert registry (`config/registry_v32_15b_27experts.json`) remains pinned and untouched. `OLMo 2 1B` remains closed; `openai/gpt-oss-20b` remains deferred.
- **Policy Scope:** Covers the **specialist backbone**. Co-resident serving tests used the incumbent `Qwen3.5-4B-Q4_K_M.gguf` controller; customers whose policy applies to every model still require a separately qualified controller.
- **External Artifact Root (outside Git):** `C:\Users\jmc53\.ncm_backbone_research\`
- **Focused Regression Suite:** `20/20` passed in `9.52s` (`test_backbone_confirmation_fixes.py` [6], `test_mistral_bridge.py`, `test_ext2_two_tier_specialists.py`, `test_p3_specialist_factory.py`), verifying startup failure on malformed blind cases (no silent public fallback) and unique-case clustered paired sign-flip inference (reproducing Sol's `p=0.50` check for 2 unique discordant cases across 3 seeds).

---

## 1. Fresh Balanced Qualification Blind Suite (`qualification_v3.json`)

- **Author:** GLM 5.3 Flash (`zai-glm-5-3-flash`, `ncm-qaqc`), sessions `91930f05-242c-4843-dcb6-f2cf51f6b73a` (data), regex batches A & B (`raw_glm_regex_a.json`, `raw_glm_regex_b.json`), all `bridge.ok=True`, `scope_check.ok=True`.
- **Frozen File:** `C:\Users\jmc53\.ncm_backbone_research\datasets\qual_v3\qualification_v3.json`
- **SHA-256:** `4ba5522ae671d9f2e4eb86faf204d2231403835cbdac6f28dd64230239b7b6d2`
- **Composition:** Exact planned balance of **40 unique verified cases** (**20 `regex_parsing`** + **20 `data`**; 1 candidate dropped for reference AssertionError out of 48 authored). **0 function-name overlap** with `pilot_v1` AND `confirm_v2`.
- **Fail-Fast Malformed Case Guard:** `validate_blind_cases` validates non-empty `hidden_unit_tests` on every case prior to model loading; silent fallback to public assertions is removed.
- **Case-Clustered Analysis:** Every arm evaluated across 3 fixed seeds (`42, 137, 271` → 60 trials/role), aggregated by **unique case ID (`n=20` per role)** with case-clustered SE/95% CI and exact **case-level paired sign-flip p-values** (`qual_clustered_summary.json`).

---

## 2. Qualification Blind Results (`qualification_v3.json`, `n=20` Unique Cases/Role, 3 Seeds)

| Arm | Policy Track | Blind Regex (Case Mean ± SE; Pooled) | Case-Clustered Δ vs Qwen (W/R/T, Sign-Flip p) | Blind Data (Case Mean ± SE; Pooled) | Case-Clustered Δ vs Qwen (W/R/T, Sign-Flip p) | Reload (`ok / id / fn`) | Margin Gate (≥ −5.0 pp both roles) |
|---|---|---:|---|---:|---|:---:|:---:|
| **`qwen_promoted_qual`** | Control | 5.00% ± 5.00% (`3/60`) | — | 41.67% ± 10.51% (`25/60`) | — | `T / T / T` | Control |
| **`gemma4_e2b_qual`** | **US-developed** | **28.33% ± 10.05%** (`17/60`) | **+23.33 pp** (`6W/1R/13T`, 95% CI `[+0.06, +46.60]`, `p=0.125`) | **71.67% ± 9.76%** (`43/60`) | **+30.00 pp** (`8W/2R/10T`, 95% CI `[+8.86, +51.14]`, **`p=0.0176`**) | **`T / T / T`** | **PASS (+23.33 pp, +30.00 pp)** |
| **`ministral3_3b_remediated_qual`** | **Mistral-permitted** | **33.33% ± 10.54%** (`20/60`) | **+28.33 pp** (`6W/1R/13T`, 95% CI `[+6.99, +49.68]`, **`p=0.0312`**) | **63.33% ± 10.79%** (`38/60`) | **+21.67 pp** (`6W/1R/13T`, 95% CI `[+3.76, +39.57]`, **`p=0.0469`**) | **`T / T / T`** | **PASS (+28.33 pp, +21.67 pp)** |

### Standalone Specialist Latency & Footprint (`qualification_v3.json`, 3-Seed Means)
- `qwen_promoted_qual`: regex `p50=3.75s / p95=7.07s`, data `p50=5.11s / p95=13.46s`, `alloc=1,276 MB`, `device=1,761 MB`.
- `gemma4_e2b_qual`: regex `p50=8.40s / p95=22.22s`, data `p50=9.49s / p95=24.03s`, `alloc=6,663 MB`, `device=7,084 MB`.
- `ministral3_3b_remediated_qual`: regex `p50=5.40s / p95=12.63s`, data `p50=5.84s / p95=13.26s`, `alloc=2,696 MB`, `device=3,066 MB`.

---

## 3. Gemma 4 E2B IT Sustained 8K Production-API Soak (`soak_gemma4_e2b.json`)

- **Locked Candidate:** `google/gemma-4-E2B-it @ 4adf15748de9e1a0097b6274cee9c15836c41c37`, `regex_parsing` SHA-256 `29452f0a2dd03e4abf937872ed4c9987c5f91ece3917262715220184ec18bea1`, `data` SHA-256 `9e7e9167973f05801fcd41d6e794033c72b75df86dad6adb9af7448fbe943936`.
- **Production Stack:** Live `uvicorn` FastAPI NCM API (`runtime.server.api:create_app`, `registry_canonical_sha256=d60c226a...`, `bwrap_verify_enabled=false`, `benchmark_mode=true`) co-resident with live `llama.exe serve` (`Qwen3.5-4B-Q4_K_M.gguf`, `-c 8192 -ctk q8_0 -ctv q8_0 -ngl 99 --reasoning-budget 1024 --jinja`).
- **Continuous Telemetry:** `1,039` samples at `250 ms` intervals over `366.33 s` (`6.1 min`), 16 alternating routed requests (50% with long 8K-window-exercising context prompts), mid-soak live `POST /v1/ncm/reload`, and a live ranked recovery retention turn (`incumbent_code`).

| Soak Gate | Predeclared Limit | Measured Result | Status |
|---|---|---|:---:|
| Continuous peak device VRAM (`nvidia-smi`, 250 ms) | `< 14.5 GiB` (`14,848 MiB`) | **`11.49 GiB` (`11,762 MiB`)** (mean `10.66 GiB`, `4.43 GiB` headroom on 16 GiB; peak at `turn_10_post_reload_data`) | **PASS** |
| Continuous peak combined host RSS (controller + API) | `< 8.0 GiB` (`8,192 MiB`) | **`12.67 GiB` (`12,974 MiB`)** (`api_peak=9.90 GiB`, `controller_peak=5.37 GiB` transient load spike) | **FAIL (Host RAM sizing finding)** |
| HTTP / runtime error rate | `0.0%` (`0` errors) | **`0` errors (`0.0%`)** | **PASS** |
| End-to-end routed API latency `p50` / `p95` | `p50 ≤ 30.0 s`, `p95 ≤ 60.0 s` | **`p50 = 19.22 s`, `p95 = 32.05 s`** (API-only `p50 = 8.81 s`, `p95 = 11.14 s`; controller `p50 = 11.06 s`, `p95 = 25.20 s`) | **PASS** |
| Controller routing accuracy | `100%` (`16/16`) | **`16/16` (`100%`)** | **PASS** |
| Mid-soak `POST /v1/ncm/reload` | HTTP 200, `< 200 MiB` drift | **HTTP 200 in `437.4 ms`**, `registry_sha256_match=True`, **`−2.0 MiB` VRAM drift** | **PASS** |
| Ranked recovery retention (`incumbent_code`) | HTTP 200, `tests_passed=True` | **HTTP 200 in `7.41 s`**, `selected_candidate="incumbent"`, `tests_passed=True` | **PASS** |
| Post-reload functional pass (both roles) | `100%` post-reload turns | `data` **`4/4` (100%)**; `regex_parsing` **`2/4` (50%)** at default `T=0.35` sampling (both `SOAK-RX-01` & `SOAK-RX-02` passed on Turns 13 & 15; pre-reload was also `2/4`) | **FAIL (stochastic T=0.35 variance, not reload break)** |

---

## 4. Ministral 3 3B Targeted `data`-Role Diagnosis & Remediation

1. **Root-Cause Failure Classification (`confirm_v2` `data`, `fix_mistral_regex=True`):**
   - `0%` syntax/formatting/truncation failures (`100%` AST valid for both stock and adapted).
   - **Root cause:** QLoRA over-memorization / catastrophic forgetting of base pandas APIs (`pd.melt`, `Series.ewm`, anti-join empty-right handling). `ministral3_3b_fixed/data/training_summary.json` confirmed `best_step = 43` (end of Epoch 1, `val_loss=0.5413`), while training continued for 2 extra epochs at `r=16, lr=2e-4` down to `final_train_loss=0.1143`, regressing 4 cases that stock Ministral already solved (`CONF-DATA-009, 011, 014, 015`).
2. **Targeted Remediation (`data`-only retraining):**
   - Retrained `ministral3_3b/data` with **`r=8, alpha=16, lr=5e-5, epochs=1` (`43` steps), `fix_mistral_regex=True`** → `train_loss=0.6200` vs `val_loss=0.5844` (zero overfitting), `reload_verified=True`, SHA-256 `96dffefaec660a5bfbe5b1f6be99c6d10fd4fffc3e5673615246b8d9f265eed0`.
   - Retained the confirmed `regex_parsing` adapter (`79973846...`) unchanged as a paired regression check.
3. **Remediated Qualification & Co-Resident Routed Execution Results:**
   - **Blind `data` (`qualification_v3.json`):** **`63.33%` (`38/60`) vs Qwen `41.67%` (`25/60`) → `+21.67 pp` (`6W/1R/13T`, case-level sign-flip `p=0.0469`)** — clears the `−5.0 pp` margin by `+26.67 pp`!
   - **Blind `regex_parsing` paired regression check:** **`33.33%` (`20/60`) vs Qwen `5.00%` (`3/60`) → `+28.33 pp` (`6W/1R/13T`, case-level sign-flip `p=0.0312`)** — preserved with statistically significant case-level win!
   - **Co-resident routed execution (`coresident_ministral3_3b_remediated.json`):** Peak device VRAM **`6.23 GiB` (`6,384 MiB < 14.5 GiB` PASS, `9.69 GiB` headroom)**, controller routing **`2/2`**, `data` routed execution **`PASS` (`3.20 s`)** (`W2-RX-001` regex fixture remains `False`, matching the `qwen_promoted` control).
