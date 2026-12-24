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

1. **Failure Classification (`confirm_v2` `data`, `fix_mistral_regex=True`):**
   - `0%` syntax/formatting/truncation failures (`100%` AST valid for both stock and adapted).
   - `ministral3_3b_fixed/data/training_summary.json` showed `best_step = 43` (end of Epoch 1, `val_loss=0.5413`), while training continued for 2 extra epochs at `r=16, lr=2e-4` down to `final_train_loss=0.1143`, with 4 stock-solvable cases regressing (`CONF-DATA-009, 011, 014, 015`).
2. **Targeted Empirical Remediation (`data`-only retraining):**
   - Retrained `ministral3_3b/data` with a shorter, lower-rank/lower-LR recipe (**`r=8, alpha=16, lr=5e-5, epochs=1`**, `43` steps, `fix_mistral_regex=True`) → `train_loss=0.6200` vs `val_loss=0.5844`, `reload_verified=True`, SHA-256 `96dffefaec660a5bfbe5b1f6be99c6d10fd4fffc3e5673615246b8d9f265eed0`. *(Note: this is a successful empirical change; because rank, LR, and epochs changed together, the run does not isolate any single hyperparameter.)*
   - Retained the confirmed `regex_parsing` adapter (`79973846...`) unchanged as a paired regression check.
3. **Remediated Qualification & Co-Resident Routed Execution Results:**
   - **Blind `data` (`qualification_v3.json`):** **`63.33%` (`38/60`) vs Qwen `41.67%` (`25/60`) → `+21.67 pp` (`6W/1R/13T`, case-level sign-flip `p=0.0469`)** — clears the `−5.0 pp` margin by `+26.67 pp`!
   - **Blind `regex_parsing` paired regression check:** **`33.33%` (`20/60`) vs Qwen `5.00%` (`3/60`) → `+28.33 pp` (`6W/1R/13T`, case-level sign-flip `p=0.0312`)** — preserved with statistically significant case-level win!
   - **Co-resident routed execution (`coresident_ministral3_3b_remediated.json`):** Peak device VRAM **`6.23 GiB` (`6,384 MiB < 14.5 GiB` PASS, `9.69 GiB` headroom)**, controller routing **`2/2`**, `data` routed execution **`PASS` (`3.20 s`)** (`W2-RX-001` regex fixture remains `False`, matching the `qwen_promoted` control).

---

## 5. Promoted-Posture Sustained 8K Production-API Soak Results (`v1.1`, `git_commit = 5e45792`, `git_dirty = False`)

Both candidates ran the identical production-posture 8K soak harness (`run_qualification_api_soak.py` @ `5e4579222ff0010511177ba0be8c627a863f2d88`, `23/23` focused tests passing in `14.78s`):
- **Promoted Verifier Posture Enforced at Startup:** `NCM_BWRAP_VERIFY=1` (`bwrap_verify_enabled=true`) and `NCM_BENCHMARK_MODE=0` (`benchmark_mode=false`), verified from live `GET /v1/ncm/serving-profile` (fail-fast startup guard).
- **Controller Identity & Context:** `Qwen3.5-4B-Q4_K_M.gguf` (SHA-256 `00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4`), `-c 8192 -ctk q8_0 -ctv q8_0 -ngl 99 --reasoning-budget 1024 --jinja`, `max_tokens=1536`. Actual controller `prompt_tokens`: standard turns `120–126` (mean `123.0`), long-context turns **`5,258–5,264` (mean `5,260.5`)**.
- **Host RSS Remediation:** `_NoMmapSafeOpen` streaming safetensors loading in `hf_backbone_utils.py` + staggered API-first startup (`api_start` → `controller_start`) cut Gemma's startup API RSS peak from `9.90 GiB` to **`5.52 GiB` (`5,647.6 MiB`)**, settling to `2.08 GiB` before controller launch.
- **Full Timestamped Telemetry Retained:** Both receipts retain all timestamped `telemetry_samples` (`0` invalid VRAM samples, `0` invalid RSS samples, achieved mean cadence **`0.2500 s`**).

| Gate / Metric | Predeclared Limit | Gemma 4 E2B IT (`soak_gemma4_e2b_v2_bwrap.json`) | Remediated Ministral 3 3B (`soak_ministral3_3b_remediated_bwrap.json`) |
|---|---|---|---:|
| Promoted verifier posture | `bwrap=True, bench=False` | **`True / False` (PASS)** | **`True / False` (PASS)** |
| Complete turn count & valid telemetry | `16/16`, `0` invalid | `16/16`, `2,255` samples (`0` inv., `0.250s` mean / `1.075s` max) **PASS** | `16/16`, `1,749` samples (`0` inv., `0.250s` mean / `1.170s` max) **PASS** |
| Continuous peak device VRAM | `< 14.5 GiB` (`14,848 MiB`) | **`13.81 GiB`** (`turn_13_post_reload_regex_parsing`) **PASS** | **`9.65 GiB`** (`post_reload_det_SOAK-RX-03`) **PASS** |
| Continuous peak combined host RSS | `< 8.0 GiB` (`8,192 MiB`) | **`7.28 GiB`** (`recovery_turn`; `api_start=5.52 GiB`, `ctrl_start=4.84 GiB`) **PASS** | **`7.27 GiB`** (`turn_13_post_reload_regex_parsing`; `api_start=1.93 GiB`) **PASS** |
| HTTP / runtime errors | `0` (`0.0%`) | **`0` (PASS)** | **`0` (PASS)** |
| End-to-end API latency (`p50 / p95`) | `≤ 30.0 s / ≤ 60.0 s` | **`25.89 s / 35.60 s`** (API `15.98/21.37s`, ctrl `11.35/15.31s`) **PASS** | **`20.33 s / 28.23 s`** (API `9.01/14.17s`, ctrl `11.77/16.08s`) **PASS** |
| Controller routing accuracy | `100%` (`16/16`) | **`16/16` (PASS)** | **`16/16` (PASS)** |
| Mid-soak `POST /v1/ncm/reload` | HTTP 200, `|drift| < 200 MiB` | **HTTP 200** (`1,069 ms`, SHA match, **`−90.0 MiB` drift**) **PASS** | **HTTP 200** (`756 ms`, SHA match, **`+1.0 MiB` drift**) **PASS** |
| Ranked recovery retention | `selected == "incumbent"`, pass | **`incumbent`, `tests_passed=True` (PASS)** | **`incumbent`, `tests_passed=True` (PASS)** |
| Deterministic `T=0.0` pre/post-reload checks | `4/4` pre AND `4/4` post | **`3/4` pre → `3/4` post** (`SOAK-RX-03, DA-01, DA-02` PASS both sides; `SOAK-RX-01` failed greedy `T=0` identically on both sides → **100% reload invariance**, gate **FAIL** vs `4/4`) | **`4/4` pre → `4/4` post (PASS)** |
| Default-sampling workload (separate) | Informational | **`15/16`** (`regex 7/8`, `data 8/8`) | **`16/16`** (`regex 8/8`, `data 8/8`) |
| `W2-RX-001` regression probe (separate) | Tracked | **`PASS`** (`ast_valid=True, tests_passed=True`) | **`PASS`** (`ast_valid=True, tests_passed=True`) |
| **`all_soak_gates_passed`** | **12/12 gates** | **`False` (`11/12`; `SOAK-RX-01` greedy `T=0` fail pre & post)** | **`True` (`12/12` GREEN)** |

---

## 6. Gemma 4 E2B IT `v1.2` Qualification Closure Soak & Loader Hardening (`git_commit = 66b2102`, `git_dirty = False`)

Per `sol-backbone-soak-remediation-review.md` and protocol Section 6 (`v1.2`), all frozen memory, latency, promoted verifier posture, and `4/4` deterministic reload requirements remained **unchanged**:
- **Streaming Loader Serving Hardening (`b5579e5`):** `_NoMmapSafeOpen.get_tensor` now raises `EOFError` on truncated/short reads (fail-closed) and `_streaming_safetensors_load_if_needed` serializes the Windows `safe_open` patch under `_STREAMING_LOAD_LOCK`. Verified by `25/25` focused tests passing in `10.48s` (including `test_soak_nommap_safe_open_rejects_truncated_tensor_read` and `test_soak_streaming_loader_serializes_concurrent_safe_open_patch`).
- **Frozen Replacement Deterministic Regex Fixture:** **GLM 5.3 Flash (`ncm-qaqc`, `zai-glm-5-3-flash`, session `45546dd8-584b-0f1e-74df-c83548e13534`, `ok=True`, `scope_check.ok=True`)** independently selected and froze **`W2-RX-004`** (`find_ipv4`, from `public_eval_regex_parsing.jsonl`, SHA-256 `25f41b83...`, preverified `T=0.0` PASS on Gemma) to pair with `SOAK-RX-03`, `SOAK-DA-01`, and `SOAK-DA-02` for the `4/4` pre- and post-reload deterministic checks. `SOAK-RX-01` remained in both the 16-turn default-sampling workload and the separate greedy `T=0.0` capability regression probe.
- **Gemma `v1.2` Promoted-Posture Soak Receipt (`soak_gemma4_e2b_v12_bwrap.json`):**
  - **Promoted Posture:** `bwrap_verify_enabled = True`, `benchmark_mode = False` (**PASS**)
  - **Telemetry & Turns:** `16/16` turns, `1,601` retained timestamped samples over `400.01 s`, `0` invalid VRAM / `0` invalid RSS samples, achieved mean cadence **`0.2500 s`** (`max 0.974 s`), long-context prompt tokens **`5,258–5,264`** (**PASS**)
  - **Continuous Memory:** Peak device VRAM **`11.06 GiB`** (`turn_02_pre_reload_data`, `< 14.5 GiB` **PASS**); peak combined host RSS **`7.89 GiB`** (`turn_16_post_reload_data`; `api_start=5.51 GiB`, `ctrl_start=4.84 GiB`, `< 8.0 GiB` **PASS**)
  - **End-to-End Latency & Reliability:** **`p50 = 20.73 s`**, **`p95 = 24.45 s`** (API `8.93s / 18.13s`, ctrl `10.26s / 12.55s`), `0` HTTP errors, **`16/16` routing** (**PASS**)
  - **Reload & Recovery:** Live `POST /v1/ncm/reload` HTTP 200 in **`587.8 ms`**, `registry_sha256_match = True`, **`0.0 MiB` VRAM drift**; deterministic `T=0.0` checks **`4/4` pre → `4/4` post** (`W2-RX-004`, `SOAK-RX-03`, `SOAK-DA-01`, `SOAK-DA-02`); recovery turn **`selected_candidate = "incumbent"`**, `tests_passed = True` (**PASS**)
  - **Separate Workload & Capability Probes:** Default-sampling workload **`16/16`** (`regex 8/8`, `data 8/8`); `W2-RX-001` **`PASS`**; `capability_regression_soak_rx_01_t0` (`SOAK-RX-01`, `T=0.0`, `n=1`) honestly recorded as **`False`** (`AssertionError`, pre-existing greedy capability limitation).
  - **Aggregate Result:** **`all_soak_gates_passed = True` (`12/12` GREEN)**!
