# Full-Roster 27-Specialist Backbone Qualification — Protocol, Readiness Inventory & Wave 1–3 Status Matrix

- **Authorized By:** Sol (`sol-wave2-remediation-and-wave3-handoff.md`, `sol-wave1b-review-and-wave2-handoff.md`, `sol-wave1a-review-and-wave1b-handoff.md`, `gemini-27-specialist-qualification-handoff.md`)
- **Branch / Evaluation Commits:** `research/us-specialist-backbone` @ Wave 1a `d696fbe`, Wave 1b `a040e20`, Wave 2a `f0ccff1`, Wave 2b `7978e56`, Wave 1–2 Remediation `8f3beee`, Wave 3 Ready-5 **`15ec8c5`** (`git_dirty: false` on all runs)
- **Read-Only Promoted Baseline Roster:** `ncm_platform/config/registry_v32_15b_27experts.json` (raw SHA-256 **`c5c1ab8c06465608f6614145e7a5b12dab0e12fc8f21dfec13fd414b21c72a79`** — verified untouched; `27/27` promoted Qwen adapters present)
- **Pinned Candidate Backbones:**
  - **US-developed track:** `google/gemma-4-E2B-it` @ `4adf15748de9e1a0097b6274cee9c15836c41c37` (4-bit NF4, `_NoMmapSafeOpen` hardened streaming loader)
  - **Mistral-permitted track:** `mistralai/Ministral-3-3B-Instruct-2512-BF16` @ `ef287ce8b4b5f858eaf679e9d6402265beb8624f` (4-bit NF4, **`fix_mistral_regex=True`**)
- **Policy Scope:** Specialist backbone only (co-resident controller remains incumbent `Qwen3.5-4B-Q4_K_M.gguf`). `OLMo 2 1B` closed; `gpt-oss-20b` deferred. All weights, corpora, blind suites, and raw receipts stay outside Git under `C:\Users\jmc53\.ncm_backbone_research\`.

---

## 1. Wave 1a (`core` & `algo_competitive`) Locked Provenance & Matched Blind Results

- **Corpus Splits (`C:\Users\jmc53\.ncm_backbone_research\datasets\wave1a\wave1a_manifest.json`):**
  - `core`: sourced from `pool_a_core_v24_rft.jsonl` (`6,000` raw rows → `3,037` unique function-name families → `600` train / `80` val, `0` fn overlap).
  - `algo_competitive`: sourced from `pool_a_algo_competitive.jsonl` (`4,500` raw rows → `3,011` unique function-name families → `600` train / `80` val, `0` fn overlap).
- **Independent GLM 5.3 Flash (`ncm-qaqc`, `zai-glm-5-3-flash`) Blind Suites (`0` overlap with train/val, `validate_blind_cases` startup guard):**
  - `blind_core_v1.json`: **20 unique verified cases** (`1` public + `3` hidden asserts), SHA-256 `cc7ea57434acf470ce2a9971aee1a289dcbec7efae7cb832050c5d4106cb3d03`.
  - `blind_algo_competitive_v1.json`: **20 unique verified cases** (`1` public + `3` hidden asserts), SHA-256 `596162827a7147856c30a5aec990051c26f7c69d4649e2b218e5355c754d0ed2`.
- **Matched Evaluation Protocol:** `run_role_qualification_eval.py` @ `d696fbe`, seeds `42, 137, 271` (`60` blind trials/role), `num_candidates=4`, `enable_branching=False`, `fallback_expert=None` (verifying `all_executed_requested_expert=True`), strict post-selection hidden grading, case-clustered sign-flip statistics (`n=20` unique cases), predeclared **`≥ −5.0 pp`** margin floor vs promoted Qwen.

| Role | Arm | Pooled (`n=60`) | Case Mean ± SE | Case-Clustered Δ vs Qwen (W/R/T, Sign-Flip p) | `p50 / p95` | Reload (`ok`) | Direct Exec | Gate (`≥ −5.0 pp`) |
|---|---|---:|---:|---|---:|:---:|:---:|:---:|
| **`core`** | `qwen_promoted_core` (Control) | `17/60` | 28.33% ± 10.05% | — | `8.74s / 17.94s` | `True` | `60/60` | Control |
| **`core`** | `gemma4_e2b_stock_core` | `13/60` | 21.67% ± 9.14% | −6.67 pp (`2W/2R/16T`, `p=0.50`) | `19.82s / 23.66s` | N/A | `60/60` | Stock ref |
| **`core`** | **`gemma4_e2b_tuned_core`** | **`15/60`** | **25.00% ± 9.93%** | **−3.33 pp** (`1W/1R/18T`, `p=1.0`) | `17.12s / 31.16s` | **`True`** | **`60/60`** | **PASS** |
| **`core`** | `ministral3_3b_stock_core` | `19/60` | 31.67% ± 10.39% | +3.33 pp (`2W/1R/17T`, `p=0.75`) | `6.74s / 12.07s` | N/A | `60/60` | Stock ref |
| **`core`** | **`ministral3_3b_tuned_core`** | **`20/60`** | **33.33% ± 10.54%** | **+5.00 pp** (`2W/0R/18T`, `p=0.50`) | `9.50s / 18.61s` | **`True`** | **`60/60`** | **PASS** |
| **`algo_competitive`** | `qwen_promoted_algo` (Control) | `44/60` | 73.33% ± 9.85% | — | `8.40s / 20.54s` | `True` | `60/60` | Control |
| **`algo_competitive`** | `gemma4_e2b_stock_algo` | `1/60` | 1.67% ± 1.67% | −71.67 pp (`0W/15R/5T`, `p=0.0001`) | `21.17s / 22.24s` | N/A | `60/60` | Stock ref |
| **`algo_competitive`** | `gemma4_e2b_tuned_algo` | `24/60` | 40.00% ± 11.24% | **−33.33 pp** (`0W/7R/13T`, `p=0.0156`) | `38.22s / 47.55s` | `True` | `60/60` | **FAIL (Remediation)** |
| **`algo_competitive`** | `ministral3_3b_stock_algo` | `26/60` | 43.33% ± 10.57% | −30.00 pp (`1W/8R/11T`, `p=0.0195`) | `10.69s / 16.39s` | N/A | `60/60` | Stock ref |
| **`algo_competitive`** | `ministral3_3b_tuned_algo` | `35/60` | 58.33% ± 9.93% | **−15.00 pp** (`1W/5R/14T`, `p=0.0625`) | `14.33s / 20.43s` | `True` | `60/60` | **FAIL (Remediation)** |

- **Wave 1a Failure Diagnosis:**
  - `core`: Both tuned candidates clear the `−5.0 pp` margin (`gemma −3.33 pp`, `ministral +5.00 pp`) and pass `reload_ok=True` with `60/60` direct execution. **Accepted by Sol** (`sol-wave1a-review-and-wave1b-handoff.md`).
  - `algo_competitive`: Tuning gave huge lifts over stock (`+38.33 pp` Gemma, `+15.00 pp` Ministral), and both passed two-adapter shared-backbone reload paired with `core` (`reload_ok=True`), but both missed Qwen (`73.33%`) on the 600-row/1-epoch pilot budget (`11/60` `SYNTAX_AST_FAIL` truncation on Gemma; `10/60` logic + `7/60` import errors on Ministral). Advanced to full-corpus remediation below.

---

## 1b. Wave 1b (`scimath`, `math_pot`) & `algo_competitive` Remediation (`a040e20`, `git_dirty: false`)

- **Instrumentation & Truncation Root-Cause Proof (`gemma4_e2b_algo_trunc_diag.json`, seed 42, `blind_algo_competitive_v1.json`):**
  - Added fail-closed `validate_anchor_cases` guard, explicit bounded `ExpertSpec.max_new_tokens`, and per-candidate token/stop-reason telemetry (`a040e20`, `15/15` focused tests passing).
  - Instrumented Gemma `algo_competitive` Wave 1a adapter (`d0290dc1`) on `blind_algo_competitive_v1.json`: `10/20` selected outputs hit the `160`-token `length_cap` (`output_tokens_max=160`, `selected_eos_hits=10`, `selected_boundary_stop_hits=0`, `selected_assembly_empty_count=0`), and **`5/5` (`100%`) of Gemma's `SYNTAX_AST_FAIL` errors occurred directly on `length_cap` hits** (`ast_fail_on_length_cap=5`).
  - Applied an explicit bounded **`--max-new-tokens 256`** uniformly across all three matched `algo_competitive` arms (`qwen_promoted`, `gemma4_e2b`, `ministral3_3b`).
- **Verifier Process Dependency Check (`numpy`, `scipy`, `sympy`):**
  - Windows verifier subprocess (`NCM_BWRAP_VERIFY=0`): `numpy`, `scipy`, `sympy` **ALL PASS**.
  - WSL Bubblewrap verifier (`NCM_BWRAP_VERIFY=1`): `numpy` **PASS**, **`scipy` and `sympy` FAIL (`ModuleNotFoundError`)** — must provision `scipy` and `sympy` into the WSL Bubblewrap Python environment before any `bwrap` soak covering `scimath`.
- **Deduplicated Splits (`C:\Users\jmc53\.ncm_backbone_research\datasets\wave1b\wave1b_manifest.json`, `0` train/val family overlap):**
  - `algo_competitive`: `pool_a_algo_competitive.jsonl` (`4,500`) + `v26_algo_v26_polish.jsonl` (`400`) = `4,900` raw → `2,993` admissible families (`0` blind overlap with `v1` & `v2`) → **`3,241` train / `120` val** (train SHA-256 `d6cd4b1e...`, val SHA-256 `0db5eb0e...`).
  - `scimath`: `pool_a_scimath_v23.jsonl` (`828` raw, `2` blind overlaps excluded) → `710` admissible families → **`680` train / `80` val** (train SHA-256 `6fcec504...`, val SHA-256 `b5ddde22...`).
  - `math_pot`: `pool_a_math_pot.jsonl` (`3,500` raw, `0` blind overlaps) → **`3,380` train / `120` val** (train SHA-256 `7a3aa197...`, val SHA-256 `5c576e5f...`).
- **Fresh Independent GLM 5.3 Flash (`ncm-qaqc`, `zai-glm-5-3-flash`) Blind Suites (20 verified cases each, `1` public + `3` hidden asserts):**
  - `blind_algo_competitive_v2.json`: SHA-256 `77d477db0521ee6eb4f73b6107519fde00e2a9bb924d2ae45d392e9c129e0f75`
  - `blind_scimath_v1.json`: SHA-256 `cecfd5f4b3eb80a70268d174bf00166bda5d696080913559a14d0cae49298dc1`
  - `blind_math_pot_v1.json`: SHA-256 `87e4c8d30d17426cce9c26be72720e71562788f807509919e0fe02aaca965a45`

| Role | Arm | Pooled (`n=60`) | Case Mean ± SE | Case-Clustered Δ vs Qwen (W/R/T, Sign-Flip p) | `p50 / p95` | `len_cap / ast_fail` | Reload (`ok`) | Direct Exec | Gate (`≥ −5.0 pp`) |
|---|---|---:|---:|---|---:|---:|:---:|:---:|:---:|
| **`algo_competitive`** (`max_new=256`) | `qwen_promoted_algo_v2` (Control) | `48/60` | 80.00% ± 8.16% | — | `22.26s / 47.67s` | `0 / 0` | `True` | `60/60` | Control |
| **`algo_competitive`** (`max_new=256`) | `gemma4_e2b_tuned_algo_v2` (`a2895753`) | `42/60` | 70.00% ± 8.69% | **−10.00 pp** (`3W/7R/10T`, `p=0.4863`) | `38.22s / 94.03s` | `1 / 1` | `True` | `60/60` | **REMEDIATION** |
| **`algo_competitive`** (`max_new=256`) | **`ministral3_3b_tuned_algo_v2`** (`815c9569`) | **`49/60`** | **81.67% ± 7.83%** | **+1.67 pp** (`5W/5R/10T`, `p=1.0`) | `17.87s / 34.64s` | `0 / 0` | **`True`** | **`60/60`** | **PASS** |
| **`scimath`** (`max_new=160`) | `qwen_promoted_scimath` (Control) | `35/60` | 58.33% ± 11.05% | — | `11.96s / 28.18s` | `0 / 0` | `True` | `60/60` | Control |
| **`scimath`** (`max_new=160`) | `gemma4_e2b_tuned_scimath` (`41a6252b`) | `27/60` | 45.00% ± 10.62% | **−13.33 pp** (`3W/5R/12T`, `p=0.3047`) | `24.61s / 43.29s` | `0 / 0` | `True` | `60/60` | **REMEDIATION** |
| **`scimath`** (`max_new=160`) | **`ministral3_3b_tuned_scimath`** (`b66bb934`) | **`34/60`** | **56.67% ± 10.57%** | **−1.67 pp** (`4W/4R/12T`, `p=1.0`) | `7.60s / 13.81s` | `0 / 0` | **`True`** | **`60/60`** | **PASS** |
| **`math_pot`** (`max_new=160`) | `qwen_promoted_math_pot` (Control) | `12/60` | 20.00% ± 7.41% | — | `23.92s / 24.35s` | `28 / 1` | `True` | `60/60` | Control |
| **`math_pot`** (`max_new=160`) | **`gemma4_e2b_tuned_math_pot`** (`cd235e3b`) | **`27/60`** | **45.00% ± 10.89%** | **+25.00 pp** (`8W/2R/10T`, `p=0.043`) | `37.16s / 37.42s` | `25 / 5` | **`True`** | **`60/60`** | **PASS** |
| **`math_pot`** (`max_new=160`) | **`ministral3_3b_tuned_math_pot`** (`a6a49986`) | **`20/60`** | **33.33% ± 9.67%** | **+13.33 pp** (`8W/4R/8T`, `p=0.3926`) | `22.15s / 26.18s` | `20 / 3` | **`True`** | **`60/60`** | **PASS** |

---

## 1c. WSL Bubblewrap `SciPy`/`SymPy` Provisioning, `scimath` Closure, Scoped `grid` Pilot & Wave 2a (`f0ccff1`, `git_dirty: false`)

- **Isolated WSL Bubblewrap Provisioning (`wsl_bwrap_scimath_preflight.json`, `all_ok: true`):**
  - Provisioned into `/home/jmc53/.evalplus-venv` (Python `3.12.16`, zero changes to Windows promoted/hold environments): **`numpy==2.5.5`**, **`scipy==1.18.1`**, **`sympy==1.14.0`**, **`mpmath==1.3.0`**.
  - Verified all 5 OS containment boundaries (`all_boundaries_enforced: true`) and `6/6` positive/negative functional checks directly through `verify_python_candidate(..., NCM_BWRAP_VERIFY=1)`.
- **Domain-Verifier Post-Selection Hidden Grading (`133edda` / `f0ccff1`, `16/16` focused tests passing):**
  - Updated `evaluate_domain_blind` to dispatch post-selection hidden grading through `run_domain_verifier(verifier_type, ...)` for non-Python Wave 2+ roles (`sql_sqlite`, `logic_qa`, `structured_data_extract`, etc.).
- **Fresh Independent GLM 5.3 Flash (`ncm-qaqc`, `zai-glm-5-3-flash`) Blind Suites (20 verified cases each, full SHA-256s):**
  - `blind_grid_v1.json` (NumPy/SciPy only): `30a2e329cb050a43ff247b3665962e252d5b7f454c3a7e59dbf7eb533df8982a`
  - `blind_sql_analytics_v1.json` (`sql_sqlite`): `462b9b82038316c246987e7d2b8542243f9b4106cca2c4860afe600cea117a2e`
  - `blind_logic_reasoner_v1.json` (`logic_qa`): `f777aa01bc112ab74949bed26e08b5e060e1df7577e19a6bd9947680b07b17cd`
  - `blind_structured_data_extract_v1.json` (`structured_data_extract`): `51c9a500dc5e1d63883a84dc0631c4cf3eba90f40bc24ec9f4e9e938ec0f3497`
- **Deduplicated Splits (`C:\Users\jmc53\.ncm_backbone_research\datasets\wave2a\wave2a_manifest.json`, `0` blind overlap across all 4 roles):**
  - `grid`: `310` raw (`150` exact dups, `7` non-Py headers excluded) → `138` train (`59b5558e1eeea5d8fc64079bb8eae890738021857ad15c06e60973e9ef43303f`) / `15` val (`24c922d872abcbc6a54ddfa38c5a5a2fe131856a743ef492a28e2e85ff21a2ae`).
  - `sql_analytics`: `2,208` raw → `1,200` train (`a75f3f5496b023001d4445d692682a6d7f5c51f368cdd425dd0528c9ba19e9c5`) / `100` val (`53648f3e71e17fffc57d3abfc6b9ad429b90d9538132cfebaf7b0bf4219af422`).
  - `logic_reasoner`: `4,400` raw → `1,200` train (`a86b81cde6d9b6315691c017bc2270083a315a1b619953cdb829bec360b42524`) / `100` val (`8391e937d59c01724d1fe42274233656c000386419600dcea831042e35eb6d2f`), `0` family overlap.
  - `structured_data_extract`: `1,050` raw → `970` train (`ec78fb3ae5278ad1ada0a561434434bd39f697f6c3f6a71f62a172d8f2819bcd`) / `80` val (`74be186a9d134e4d0da01d5bf57d75b03b4a14279fdac7f7fa1e8fba29d73e1c`).

| Role (Verifier) | Arm (Adapter SHA-256 prefix) | Pooled (`n=60`) | Case Mean ± SE | Case-Clustered Δ vs Qwen (W/R/T, p) | `p50 / p95` | Reload (`ok`) | Direct Exec | Gate (`≥ −5.0 pp`) |
|---|---|---:|---:|---|---:|:---:|:---:|:---:|
| **`scimath`** (`bwrap`) | `qwen_promoted_scimath_bwrap` (`a5988634`) | `35/60` | 58.33% ± 11.05% | — | `7.74s / 17.81s` | `False`* | `60/60` | Control |
| **`scimath`** (`bwrap`) | **`ministral3_3b_tuned_scimath_bwrap`** (`b66bb934`) | **`34/60`** | **56.67% ± 10.57%** | **−1.67 pp** (`4W/4R/12T`, `p=1.0`) | `10.40s / 22.92s` | **`True`** | **`60/60`** | **PASS (`bwrap` CLOSED)** |
| **`grid`** (`bwrap` NumPy/SciPy) | `qwen_promoted_grid` (`8b63f664`) | `33/60` | 55.00% ± 11.41% | — | `2.76s / 16.60s` | `False`* | `60/60` | Control |
| **`grid`** (`bwrap` NumPy/SciPy) | `gemma4_e2b_tuned_grid` (`1ebbb666`) | `32/60` | 53.33% ± 11.19% | **−1.67 pp** (`1W/2R/17T`, `p=1.0`) | `3.85s / 10.96s` | `False`* | `60/60` | **QUALITY PASS** (`bwrap` anchor caveat) |
| **`grid`** (`bwrap` NumPy/SciPy) | **`ministral3_3b_tuned_grid`** (`490ff89a`) | **`30/60`** | **50.00% ± 11.47%** | **−5.00 pp** (`1W/2R/17T`, `p=1.0`) | `2.19s / 7.81s` | **`True`** | **`60/60`** | **PASS (Scoped Pilot)** |
| **`sql_analytics`** (`sql_sqlite`) | `qwen_promoted_sql_analytics` (`da6d8d61`) | `0/60`† | 0.00% ± 0.00% | — | `0.28s / 0.42s` | `False` | `60/60` | Control (2-tok EOS) |
| **`sql_analytics`** (`sql_sqlite`) | **`gemma4_e2b_tuned_sql_analytics`** (`33418f44`) | **`57/60`** | **95.00% ± 5.00%** | **+95.00 pp** (`19W/0R/1T`, `p=0.0`) | `3.28s / 6.06s` | **`True`** | **`60/60`** | **PASS** |
| **`sql_analytics`** (`sql_sqlite`) | **`ministral3_3b_tuned_sql_analytics`** (`30813c82`) | **`42/60`** | **70.00% ± 10.51%** | **+70.00 pp** (`14W/0R/6T`, `p=0.0001`) | `2.03s / 5.85s` | **`True`** | **`60/60`** | **PASS** |
| **`logic_reasoner`** (`logic_qa`) | `qwen_promoted_logic_reasoner` (`2740d0cd`) | `42/60` | 70.00% ± 10.51% | — | `2.38s / 3.49s` | `True` | `60/60` | Control |
| **`logic_reasoner`** (`logic_qa`) | **`gemma4_e2b_tuned_logic_reasoner`** (`65ced889`) | **`42/60`** | **70.00% ± 10.51%** | **0.00 pp** (`1W/1R/18T`, `p=1.0`) | `3.45s / 6.20s` | **`True`** | **`60/60`** | **PASS** |
| **`logic_reasoner`** (`logic_qa`) | **`ministral3_3b_tuned_logic_reasoner`** (`3d7fe761`) | **`39/60`** | **65.00% ± 10.94%** | **−5.00 pp** (`1W/2R/17T`, `p=1.0`) | `2.01s / 2.55s` | **`True`** | **`60/60`** | **PASS** |
| **`structured_data_extract`** | `qwen_promoted_structured_data_extract` (`7ae1593e`) | `13/60` | 21.67% ± 9.14% | — | `7.12s / 13.68s` | `True` | `60/60` | Control |
| **`structured_data_extract`** | **`gemma4_e2b_tuned_structured_data_extract`** (`43d7c3b1`) | **`12/60`** | **20.00% ± 9.18%** | **−1.67 pp** (`2W/3R/15T`, `p=1.0`) | `11.55s / 32.11s` | **`True`** | **`60/60`** | **PASS** |
| **`structured_data_extract`** | `ministral3_3b_tuned_structured_data_extract` (`b7e293f1`) | `2/60` | 3.33% ± 3.33% | **−18.33 pp** (`1W/5R/14T`, `p=0.0938`) | `8.29s / 18.96s` | `True` | `60/60` | **REMEDIATION** |

- `*` On `bwrap` runs (`qwen_promoted_scimath_bwrap`, `qwen_promoted_grid`, `gemma4_e2b_tuned_grid`), `identity_ok=True` and `pre/post_reload_role_passed=True` on the target role (`W1B-SCI-013` / `W1G-GRID-026`); `functional_ok` was `False` solely because `pre/post_reload_anchor_passed=False` on `W1-CORE-*` under `bwrap`.
- `†` On `sql_analytics`, promoted Qwen emitted an immediate 2-token EOS (`selected_assembly_empty_count=60`) on `-- SQLite Schema: ... -- Task: ...\n`; both Gemma (`95.0%`) and Ministral (`70.0%`) achieved strong absolute SQLite execution accuracy with `reload_ok=True`.
- **Full 64-char Adapter SHA-256s (Wave 2a + Grid):**
  - `gemma4_e2b/grid`: `1ebbb666da27bb191b3d4356c4941573fc931f471b1f34f05dd26d73481b7771`
  - `ministral3_3b/grid`: `490ff89ad1a2ef508fd1450568fa042e5225b3e53549a5ee2da28e13f0fd094f`
  - `gemma4_e2b/sql_analytics`: `33418f44db4ae7f626fa4bd1d5233a383c1d21cbf13c7e84a985e52089eb88ad`
  - `ministral3_3b/sql_analytics`: `30813c827369dcd78a8a2d6f305587a98c620a55dc0c28613b40aafd204c1dd7`
  - `gemma4_e2b/logic_reasoner`: `65ced88943b4200243377433aa2e5471028547e342aa9a5b3b7a8d8294eb8153`
  - `ministral3_3b/logic_reasoner`: `3d7fe76159aa4e004ce9b664be84954674e00ca79c4a5daf94ff37eefd0db0a8`
  - `gemma4_e2b/structured_data_extract`: `43d7c3b168cc7aba5ea9c8033b7fc8bb1bcfafe84343aacc405b744273b5293a`
  - `ministral3_3b/structured_data_extract`: `b7e293f127eacd0eb940b8c5551ac1bd51994a39e9d2691e9e7b53da0b0c4019`

---

## 1d. Wave 2b (`stem_mcq_cot`, `bugfix_diff_patch`, `api_schema_contracts`, `unit_test_synth`) & Wave 3 Godot 4.7.2 Headless Preflight (`7978e56`, `git_dirty: false`)

- **Wave 3 Godot `4.7.2.stable.official.ed1daf0bf` Headless Preflight (`godot_4_7_headless_preflight.json`, `all_ok: true`):**
  - Wired fail-closed `NCM_GODOT_HEADLESS=1` + `NCM_GODOT_BIN` support into `verify_gdscript_candidate` and `run_domain_verifier` (`7978e56`, `17/17` focused tests passing across `test_role_qualification_eval.py` [6] + `test_backbone_confirmation_fixes.py` [11]).
  - Verified against `C:\Git\Godot_Engine\Godot_v4.7.2-stable_win64_console.exe`: positive GDScript `PASS`, negative GDScript parse error `FAIL` (`SCRIPT ERROR: Parse Error`), missing binary fail-closed `GodotHeadlessUnavailable`. Unblocks `godot_4_7` for Wave 3.
- **Fresh Independent GLM 5.3 Flash (`ncm-qaqc`, `zai-glm-5-3-flash`) Blind Suites (20 verified cases each, full 64-char SHA-256s):**
  - `blind_stem_mcq_cot_v1.json` (`logic_qa`): `c5f5d0ea24d5b32ee19d523ce62c54ee1c9153091df4a5375150ddbe87ba92af`
  - `blind_bugfix_diff_patch_v1.json` (`bugfix_diff_patch`): `d9378a8207f72567f00db4912988bfd413cb497f43b3603a840e8d44434522fc`
  - `blind_api_schema_contracts_v1.json` (`api_schema_contracts`): `7592130b7e3b25ffdb37bd57ce1f4a9221a0d5060f9ae42b8a3726b633164129`
  - `blind_unit_test_synth_v1.json` (`unit_test_synth`): `8a0bf4c411fb3708f6b1acfb6022556de29c0954d8a89dd7134610ec10299fbc`
- **Deduplicated Splits (`C:\Users\jmc53\.ncm_backbone_research\datasets\wave2b\wave2b_manifest.json`, `0` blind overlap across all 4 roles):**
  - `stem_mcq_cot`: `2,500` raw → `1,200` train (`1e674171bb301da0b50a9eca3165af66b270006b8a5f33342f331c9df19b8ce6`) / `100` val (`721505a8b4ee61413687fe66e9d88d0dbfbac0e1adda661ef308edac72486ef7`), `0` family overlap.
  - `bugfix_diff_patch`: `1,050` raw → `970` train (`410889f0de8ff643d4d807e064469029a79679cca32c5947e0a4934639f85194`) / `80` val (`c48e2d57e5919787c085c044f508585343e3f9239357a7345cbdf63bdf0d7327`).
  - `api_schema_contracts`: `1,050` raw → `970` train (`223340f810b855673df1e1bdae99190e9f8bff582a6fd45a5c276a260607cce6`) / `80` val (`efd2aac5a09b3065135437b0b4f7b2510d2712338ebab036f2ae08851235eecd`).
  - `unit_test_synth`: `305` raw (`90` blind overlaps excluded) → `194` train (`195e0865c23e7534f5b50ecfa863cee0f1391c81b34e1f77836ac67050ba5a18`) / `21` val (`5a3f48ac5be9455a4ec4868e4173241ee2d4516fcf5168de5f58f28eba9951aa`).

| Role (Verifier) | Arm (Adapter SHA-256 prefix) | Pooled (`n=60`) | Case Mean ± SE | Case-Clustered Δ vs Qwen (W/R/T, p) | `p50 / p95` | Reload (`ok`) | Direct Exec | Gate (`≥ −5.0 pp`) |
|---|---|---:|---:|---|---:|:---:|:---:|:---:|
| **`stem_mcq_cot`** (`logic_qa`) | `qwen_promoted` (`c11bcb54`) | `36/60` | 60.00% ± 11.24% | — | `1.17s / 1.60s` | `True` | `60/60` | Control |
| **`stem_mcq_cot`** (`logic_qa`) | **`gemma4_e2b`** (`3a7e79a1`) | **`39/60`** | **65.00% ± 10.94%** | **+5.00 pp** (`2W/1R/17T`, `p=1.0`) | `2.30s / 2.67s` | **`True`** | **`60/60`** | **PASS** |
| **`stem_mcq_cot`** (`logic_qa`) | **`ministral3_3b`** (`8efef724`) | **`54/60`** | **90.00% ± 6.88%** | **+30.00 pp** (`6W/0R/14T`, `p=0.0312`) | `1.04s / 1.21s` | **`True`** | **`60/60`** | **PASS** |
| **`bugfix_diff_patch`** | `qwen_promoted` (`25eb617f`) | `30/60` | 50.00% ± 11.47% | — | `2.00s / 14.30s` | `True` | `60/60` | Control |
| **`bugfix_diff_patch`** | **`gemma4_e2b`** (`476e12ed`) | **`33/60`** | **55.00% ± 11.41%** | **+5.00 pp** (`2W/1R/17T`, `p=1.0`) | `2.76s / 15.32s` | **`True`** | **`60/60`** | **PASS** |
| **`bugfix_diff_patch`** | **`ministral3_3b`** (`ba918baf`) | **`38/60`** | **63.33% ± 10.79%** | **+13.33 pp** (`3W/1R/16T`, `p=0.25`) | `1.85s / 6.01s` | **`True`** | **`60/60`** | **PASS** |
| **`api_schema_contracts`** | `qwen_promoted` (`1b2a0b8d`) | `45/60` | 75.00% ± 9.93% | — | `3.35s / 6.16s` | `True` | `60/60` | Control |
| **`api_schema_contracts`** | **`gemma4_e2b`** (`bda13f80`) | **`54/60`** | **90.00% ± 6.88%** | **+15.00 pp** (`5W/2R/13T`, `p=0.4531`) | `5.05s / 8.89s` | **`True`** | **`60/60`** | **PASS** |
| **`api_schema_contracts`** | `ministral3_3b` (`dfe6fd80`) | `36/60` | 60.00% ± 11.24% | **−15.00 pp** (`0W/3R/17T`, `p=0.25`) | `3.67s / 12.52s` | `True` | `60/60` | **REMEDIATION** |
| **`unit_test_synth`** | `qwen_promoted` (`7abed13e`) | `33/60` | 55.00% ± 10.89% | — | `3.42s / 7.59s` | `True` | `60/60` | Control |
| **`unit_test_synth`** | **`gemma4_e2b`** (`6bb581d6`) | **`33/60`** | **55.00% ± 10.89%** | **0.00 pp** (`5W/5R/10T`, `p=1.0`) | `10.99s / 18.99s` | **`True`** | **`60/60`** | **PASS** |
| **`unit_test_synth`** | **`ministral3_3b`** (`4cba8214`) | **`34/60`** | **56.67% ± 11.11%** | **+1.67 pp** (`3W/3R/14T`, `p=1.0`) | `4.11s / 8.54s` | **`True`** | **`60/60`** | **PASS** |

- **Full 64-char Adapter SHA-256s (Wave 2b):**
  - `gemma4_e2b/stem_mcq_cot`: `3a7e79a164e7622a5ba1d5f5acf3d549e5fabb749f25a741df93ec0218ccf9fc`
  - `ministral3_3b/stem_mcq_cot`: `8efef72479e2492cab1c563f1febb0124748124b8740d3ca51b58ed4d7901f03`
  - `gemma4_e2b/bugfix_diff_patch`: `476e12ed9ea18350451e775d57308ded55da74e0236480e5d19911dfe4650b69`
  - `ministral3_3b/bugfix_diff_patch`: `ba918bafcd0530a48fa6c0b52143ea88fb34608af14d1dfa6044d1470b59d280`
  - `gemma4_e2b/api_schema_contracts`: `bda13f8063aa7c766d636b590b5bdb2d88750a6596a0a90bee5ae2b1b2c4e101`
  - `ministral3_3b/api_schema_contracts`: `dfe6fd80b9122d08abec8ba882d0e9b395f918449099fd3dd81ca53a2cfdccc9`
  - `gemma4_e2b/unit_test_synth`: `6bb581d6891b9a3ae17d2615d513e2d84643a04072f65417f2044a8d15d71109`
  - `ministral3_3b/unit_test_synth`: `4cba82144bf59f04e0b0f5ce44f02a94527841f469f795af07fded6f2f8fec10`

---

## 1e. Wave 1–2 Remediation Batch & `bwrap` Prelude Parity (`8f3beee`, `git_dirty: false`)

- **`bwrap` Core-Anchor Reload Fix (`8f3beee`) & Gemma `grid` Closure (`gemma4_e2b_grid_bwrap_reload_recheck.json`):**
  - Root cause: `verify_python_candidate_bwrap` in `wsl_sandboxed_evalplus.py` ran with empty `ns = {}` (missing `_sandbox_prelude_for` stdlib/pandas prelude), causing `NameError` on `core`/`data` anchor fixtures omitting stdlib imports.
  - Fixed at `8f3beee` and re-verified Gemma `grid` (`1ebbb666...`) paired with `core` (`de039551...`) under `NCM_BWRAP_VERIFY=1`: **`reload_ok=True`** (`identity_ok=True`, `functional_ok=True`, `W1G-GRID-026` PASS + `W1-CORE-002` PASS pre/post reload, `reload_ms=784.84`). **Closes Gemma's scoped NumPy/SciPy `grid` pilot.**
- **Fresh Independent GLM 5.3 Flash (`ncm-qaqc`, `zai-glm-5-3-flash`) Confirmation Blind Suites (20 verified cases each, full 64-char SHA-256s, `0` overlap with train/val & all prior blind suites):**
  - `blind_structured_data_extract_v2.json`: `e0a93a6c8783f5ec36fdd615329c207bfb965aee2bae1c162a65842134823505`
  - `blind_api_schema_contracts_v2.json`: `87411ff5b4ca0f0a16302667b4ab9492161f598ca55a9fbed0d0b381fa60d855`
  - `blind_scimath_v2.json`: `ba69629edb33a6a76c5524cd70d1088c3ce56aa03ce0354c7d57f30204318679`
  - `blind_algo_competitive_v3.json`: `f807801fc8eeb0a15bc653e2a0db6398866d69fb418b86836677c9e98e909bf1`
- **Deduplicated Remediation Splits (`C:\Users\jmc53\.ncm_backbone_research\datasets\remediation\remediation_manifest.json`):**
  - `structured_data_extract`: `124` train (`ee2090a0904192dd35e0803c1df117e234b0e50b853b6da51500ca94e27b71a4`) / `20` val (`4ba44cadd1700ea10df7b1f50c75f89d6710ebab14bcda6dbbc4f27cadc763fc`) (`balanced_template_subsample` to prevent synthetic template overfitting).
  - `api_schema_contracts`: `120` train (`1e1675cb300a5b09790a35388f4e9a1ff139e22fe7dcae01eb25f313ea5ea2de`) / `30` val (`86e810160a9bbc1d6e274c6c69ab4a717fd83bc6868e6abf1052c36ca107d8dc`), `family_disjoint` (`0` family overlap).
  - `scimath`: `673` train (`8f2eddec38d215eb59665da2f403fafe32e5b51dd25f7ea4cccd2505d98421c4`) / `80` val (`3347c58f5ccc77573a0ba591db455469e2287e110e38190ff9246ec5398654b8`), `family_disjoint` (`8` blind overlaps excluded).
  - `algo_competitive`: `3,241` train (`602080adbcb6170ad790b27e66dd917bb8a3f6bb42d89af14a3b9aec136a5dd5`) / `120` val (`0db5eb0eafa16601ddcfda5463992b7717a25750340993b4f238646d79fe8ba7`), `family_disjoint`.

| Target Role & Backbone | Control (Qwen) | Candidate (Remediated) | Δ vs Qwen (W/R/T, p) | `p50 / p95` | `ast_fail` | Reload (`ok`) | Direct Exec | Gate (`≥ −5.0 pp`) |
|---|---:|---:|---|---:|---:|:---:|:---:|:---:|
| **`structured_data_extract`** (Ministral `97cc7b80`) | `8/60` (13.3%) | **`21/60` (35.0%)** | **+21.67 pp** (`6W/1R/13T`, `p=0.0469`) | `3.29s / 11.40s` | `0` | **`True`** | **`60/60`** | **PASS** |
| **`api_schema_contracts`** (Ministral `1814207f`) | `48/60` (80.0%) | **`51/60` (85.0%)** | **+5.00 pp** (`3W/2R/15T`, `p=1.0`) | `4.37s / 11.72s` | `0` | **`True`** | **`60/60`** | **PASS** |
| **`scimath`** (Gemma `394f7623`, `bwrap`) | `49/60` (81.7%) | `44/60` (73.3%) | **−8.33 pp** (`2W/4R/14T`, `p=0.5938`) | `5.67s / 12.76s` | `0` | `True` | `60/60` | **REMEDIATION** (narrowed `−13.3 → −8.3 pp`, `bwrap` OK) |
| **`algo_competitive`** (Gemma `69f3f04d`, `max_new=208`) | `41/60` (68.3%) | `30/60` (50.0%) | **−18.33 pp** (`2W/6R/12T`, `p=0.2891`) | `29.96s / 80.42s` | `0` | `True` | `60/60` | **REMEDIATION** (p95 `94→80s`, v2 `a2895753` stronger at `−10 pp`) |

- **Full 64-char Remediated Adapter SHA-256s:**
  - `ministral3_3b/structured_data_extract_rem`: `97cc7b804d0a6307059f10d3433ad7f0b299048ef9a55ee8d56a38efb20a32be`
  - `ministral3_3b/api_schema_contracts_rem`: `1814207f44deea16db538704e0f43d6eeaca80f47dc7087d36d05d1452a0bd8e`
  - `gemma4_e2b/scimath_rem`: `394f7623f57c690becaca33a37633977586406e848368381db41376815c2aead`
  - `gemma4_e2b/algo_competitive_rem`: `69f3f04d5c068bffc2cb2bcaae86b38eff738b3fc6e08e42f7db1a920ab323fd`

---

## 1f. Wave 3 Ready-5 (`godot_4_7`, `web_ui`, `web_js`, `typescript_strict`, `fastapi_backend`) (`15ec8c5`, `git_dirty: false`)

- **Native Verifier Posture & Receipt Hardening (`15ec8c5`, `18/18` focused tests passing, `git diff --check` clean):**
  - `godot_4_7`: executed with **`NCM_GODOT_HEADLESS=1`** and **`NCM_GODOT_BIN=C:\Git\Godot_Engine\Godot_v4.7.2-stable_win64_console.exe`** (`4.7.2.stable.official.ed1daf0bf`) recorded directly in every receipt (`godot_headless: true`); fail-fast guard prevents static-only runs.
  - `web_ui`: post-selection hidden `required_selectors` dispatched through `run_domain_verifier("web_ui", ...)`.
  - `web_js` & `typescript_strict`: executed via native Node.js (`C:\Program Files\nodejs\node.EXE`); `fastapi_backend`: executed via `fastapi.testclient.TestClient`.
  - **Remaining Wave 3 CPU Toolchain Blockers:** `javac` (JDK) and `octave-cli`/`octave` are not present on Windows or WSL (`jre-25.0.5.10002-hotspot` lacks `javac`); `java_core` and `matlab_sim` remain blocked pending isolated JDK/Octave provisioning.
- **Fresh Independent GLM 5.3 Flash (`ncm-qaqc`, `zai-glm-5-3-flash`) Blind Suites (20 verified cases each, full 64-char SHA-256s, `0` blind overlap):**
  - `blind_godot_4_7_v1.json`: `83c4b1f816ec8308db91bac8da05120e30a1f8da7114ab36f7010df1b37841ba`
  - `blind_web_ui_v1.json`: `138535d479bd35929cac898645b28878b371766ef1d4c228150a8a7b5e231b69`
  - `blind_web_js_v1.json`: `f20c1bf4f678cd4ba8ce82fbdd333037c72787cfaff7a9e39671d59e99d486d1`
  - `blind_typescript_strict_v1.json`: `ae420772b8bdff3eed9793af2d664824b1297144834984ab15a35aa6bb44f8e2`
  - `blind_fastapi_backend_v1.json`: `9bbe1410cf07ec89a020b1e5686a3255ea39c80262182367ced4502c2fecc95d`
- **Deduplicated Splits (`C:\Users\jmc53\.ncm_backbone_research\datasets\wave3\wave3_manifest.json`, 4/5 `family_disjoint`):**
  - `godot_4_7`: `168` train (`2729e04364012e24dc18f0b25d824b1d7cd554fdf407f55ad62cefc24f64137e`) / `35` val (`d4dcd90e10a7df3753d7df2cc7b9a4a420338e249a04363dfcc4e5a9a5e61f1c`), `family_disjoint`.
  - `web_ui`: `272` train (`709ca8451b19340219817c87aaddcdb38e8a2f0a7b0eedf1fd2e10f5b7c2ad9e`) / `35` val (`486384e4e288beebb428a29bff24e89d7069b9c4fc599d357db7fb724e9a8c95`), `family_disjoint`.
  - `web_js`: `1,200` train (`3ef4caa876e878fb8b8d265723dada7596483f3a62e80d46d080c1ae384cf9f3`) / `100` val (`fa6e673401f88622a5fe653f6c9afa0cf2d704f03e45de76ff611eb9bbb07829`), `family_disjoint`.
  - `typescript_strict`: `261` train (`96ba90552bbd4efce53d324835a2e1227ce3e1558a33cd1e12c2325891269a95`) / `25` val (`603b62d7306e4035baf4e567d0bb91c23785195a932ef406d03e66dbbdd30386`), `row_disjoint_template_corpus`.
  - `fastapi_backend`: `102` train (`32b65ac9764ea4edb69e509470cd48c051ee841aaa109a65a9df4780555968db`) / `20` val (`e025cdd328541d2ead51f14296588fb8360bb4ed9f8ce8b1e59af2113673604b`), `family_disjoint`.

| Role (Verifier) | Arm (Adapter SHA-256 prefix) | Pooled (`n=60`) | Case Mean ± SE | Case-Clustered Δ vs Qwen (W/R/T, p) | `p50 / p95` | Reload (`ok`) | Direct Exec | Gate (`≥ −5.0 pp`) |
|---|---|---:|---:|---|---:|:---:|:---:|:---:|
| **`godot_4_7`** (Godot `4.7.2` headless) | `qwen_promoted` (`388dd383`) | `50/60` | 83.33% ± 7.84% | — | `3.16s / 13.44s` | `True` | `60/60` | Control |
| **`godot_4_7`** (Godot `4.7.2` headless) | **`gemma4_e2b`** (`81a8a6ce`) | **`57/60`** | **95.00% ± 3.65%** | **+11.67 pp** (`3W/1R/16T`, `p=0.25`) | `2.39s / 18.60s` | **`True`** | **`60/60`** | **PASS** |
| **`godot_4_7`** (Godot `4.7.2` headless) | `ministral3_3b` (`2536d7b9`) | `43/60` | 71.67% ± 9.14% | **−11.67 pp** (`2W/4R/14T`, `p=0.25`) | `2.57s / 9.74s` | `True` | `60/60` | **REMEDIATION** |
| **`web_ui`** (`web_ui` + selectors) | `qwen_promoted` (`9a41375b`) | `60/60` | 100.00% ± 0.00% | — | `3.37s / 7.77s` | `True` | `60/60` | Control |
| **`web_ui`** (`web_ui` + selectors) | **`gemma4_e2b`** (`74b9b49c`) | **`60/60`** | **100.00% ± 0.00%** | **0.00 pp** (`0W/0R/20T`, `p=1.0`) | `8.32s / 49.21s` | **`True`** | **`60/60`** | **PASS** |
| **`web_ui`** (`web_ui` + selectors) | **`ministral3_3b`** (`107b9fd1`) | **`60/60`** | **100.00% ± 0.00%** | **0.00 pp** (`0W/0R/20T`, `p=1.0`) | `4.04s / 7.89s` | **`True`** | **`60/60`** | **PASS** |
| **`web_js`** (`node`) | `qwen_promoted` (`bca84f51`) | `43/60` | 71.67% ± 9.45% | — | `3.21s / 11.77s` | `True` | `60/60` | Control |
| **`web_js`** (`node`) | **`gemma4_e2b`** (`ed0093ff`) | **`43/60`** | **71.67% ± 9.45%** | **0.00 pp** (`2W/3R/15T`, `p=1.0`) | `6.43s / 21.80s` | **`True`** | **`60/60`** | **PASS** |
| **`web_js`** (`node`) | **`ministral3_3b`** (`5e132647`) | **`45/60`** | **75.00% ± 9.93%** | **+3.33 pp** (`2W/2R/16T`, `p=0.875`) | `3.11s / 8.09s` | **`True`** | **`60/60`** | **PASS** |
| **`typescript_strict`** (`node` TS) | `qwen_promoted` (`b5f1e848`) | `60/60` | 100.00% ± 0.00% | — | `1.98s / 3.45s` | `True` | `60/60` | Control |
| **`typescript_strict`** (`node` TS) | `gemma4_e2b` (`a72637ab`) | `45/60` | 75.00% ± 9.93% | **−25.00 pp** (`0W/5R/15T`, `p=0.0625`) | `3.85s / 12.33s` | `True` | `60/60` | **REMEDIATION** |
| **`typescript_strict`** (`node` TS) | **`ministral3_3b`** (`dc67a19f`) | **`60/60`** | **100.00% ± 0.00%** | **0.00 pp** (`0W/0R/20T`, `p=1.0`) | `2.47s / 4.81s` | **`True`** | **`60/60`** | **PASS** |
| **`fastapi_backend`** (`TestClient`) | `qwen_promoted` (`6d936199`) | `42/60` | 70.00% ± 10.51% | — | `3.71s / 10.50s` | `True` | `60/60` | Control |
| **`fastapi_backend`** (`TestClient`) | **`gemma4_e2b`** (`9ab870d3`) | **`45/60`** | **75.00% ± 9.93%** | **+5.00 pp** (`2W/1R/17T`, `p=1.0`) | `6.01s / 20.27s` | **`True`** | **`60/60`** | **PASS** |
| **`fastapi_backend`** (`TestClient`) | **`ministral3_3b`** (`d8b1a707`) | **`51/60`** | **85.00% ± 8.19%** | **+15.00 pp** (`3W/0R/17T`, `p=0.25`) | `2.99s / 6.16s` | **`True`** | **`60/60`** | **PASS** |

- **Full 64-char Adapter SHA-256s (Wave 3 Ready-5):**
  - `gemma4_e2b/godot_4_7`: `81a8a6cec69e4125a3f1f397581e7710e1c412453bb812d570d9a679dc327635`
  - `ministral3_3b/godot_4_7`: `2536d7b95caf61e91e339fd15085980e5ee6f1961347d9f5bbd5a23d67fede90`
  - `gemma4_e2b/web_ui`: `74b9b49cd1f3d715b26837e37e4abccb4f768187a7a98563e4dbe5b30d86ec8c`
  - `ministral3_3b/web_ui`: `107b9fd13b4a46b25f888452f3b7511cfe7fdc8bfc3a480ca30e76e167c3742a`
  - `gemma4_e2b/web_js`: `ed0093ff17b3261608ec1b1b2fcb67d28ed16e9afe1e3d3da4e9c492f7e6a056`
  - `ministral3_3b/web_js`: `5e132647b1d9b3cd707b8110986570df8c577fbbb6ee04a6d9854e3a0ee12401`
  - `gemma4_e2b/typescript_strict`: `a72637aba91635d4c8870d15c3c35e9d6b7b90ab808c0a9e1a76a98c61d97e95`
  - `ministral3_3b/typescript_strict`: `dc67a19fbe6d9f4c89898c826fc034763acf97c7caea4fc538e455ac97f17c36`
  - `gemma4_e2b/fastapi_backend`: `9ab870d39d8f8c3b640f7e6a499a2940bfa9fbc1be4d07c8a2777d53db725b40`
  - `ministral3_3b/fastapi_backend`: `d8b1a7074a3bf93d9b0643a69753ec53a215e1346a55c5165fa749c6f3d7f9e4`

---

## 1g. Wave 3b (`java_core`, `matlab_sim`) & Wave 4 (Final 6 Roles) — Full 27/27 Roster Completion (`82998b7`, `git_dirty: false`)

- **Isolated JDK & GNU Octave Preflight (`C:\Users\jmc53\.ncm_backbone_research\results_full\wave3\jdk_octave_preflight.json`):**
  - **Java (`java_core`):** `C:\Program Files\Java\jdk-27.0.1.1\bin\javac.exe` (`javac 27.0.1.1`) — `pos: PASS`, `neg_logic: FAIL (RuntimeException)`, `neg_compile: FAIL (illegal start of expression)` (`java.ok: true`).
  - **Octave (`matlab_sim`):** `C:\Program Files\GNU Octave\Octave-11.3.0\mingw64\bin\octave-cli.exe` (`GNU Octave 11.3.0`) — `pos: PASS`, `neg_logic: FAIL (assert failed)` (`octave.ok: true`).
  - Both toolchain bin directories were prepended to `PATH` for all Wave 3b/4 training and evaluation runs.
- **Fresh Independent GLM 5.3 Flash (`ncm-qaqc`, `zai-glm-5-3-flash`) Blind Suites (20 natively verified cases each, full 64-char SHA-256s, `0` blind overlap):**
  - `blind_java_core_v1.json`: `73b2ac98b4b1fbcdcd489397316ee3b63a24b586188e08cb8945e591481ca782`
  - `blind_matlab_sim_v1.json`: `ddd888a630fd79c3780649a690df9a7d9c4c2ba891e4374426883acc5bfb36e8`
  - `blind_shell_cli_ops_v1.json`: `ae7e476432656b4a9536baedd8d39455fb3bdcf7c07115c551b5807aa639205c`
  - `blind_devops_config_yaml_v1.json`: `ae03d39b50870193daa0fcc95c51b2c974ffaec5815189a8e16087c260312d9c`
  - `blind_security_sast_hardening_v1.json`: `67f13cf3ca21113fff5d0f9e68d5708bc81b76fe960dd62ccc57584faae07e5d`
  - `blind_git_workflow_ops_v1.json`: `6eadd75692b44a51baafe50adf2bc43a5c34fca0f585d022914296bf124d4245`
  - `blind_task_planner_router_v1.json`: `287231bea642b75f441ec62583a529c792ad2842b50f7af4313c28c762b22246`
  - `blind_code_review_critique_v1.json`: `fa5d2730cd00ed1ec931856ae207f590ebffd195d5ec29a15e550bf5dd99be8e` (10 `PASS` + 10 `FAIL` balanced; `public_unit_tests: []`)
- **Deduplicated Splits (`C:\Users\jmc53\.ncm_backbone_research\datasets\wave4\wave4_manifest.json`, 8/8 `family_disjoint`, `0` train/val family overlap, `0` blind overlap):**
  - `java_core`: `1,200` train (`f64b54392b5bf0b3a868d73847171f7bd54804e7365e4587e225b27c22f8c898`) / `100` val (`851e4c3f4ea784ae933c40f3d52f09e8de874282d3aeacc8230a5b36b056cc0d`)
  - `matlab_sim`: `220` train (`1f9dc12518ff6e1897dac7e2a64b60f823e2f99f1fe0e2de02cd368583a6238f`) / `25` val (`da1d084b636497b3aca78af18763295d411ec7593b216738f4f59152b70903b7`)
  - `shell_cli_ops`: `344` train (`adc86f5852113a5b2398aa311eec67338fd75be646213aab4babf018ac3a8922`) / `40` val (`3b93b0b6611839a73587bd3ee35f41ebaccabc99273644d37e3e0c7ddfde6356`)
  - `devops_config_yaml`: `314` train (`87d6c6c82f41cb30ab297340c9ea4625a261ff1db322a1337c31a8da694df616`) / `30` val (`42c04b11c53f6097617c16d0956f4ee239d45d03bd6fc1e635b5bc7d69611e00`)
  - `security_sast_hardening`: `970` train (`3aaee36ffcb02cef5012ec157259b1b603a3622587ea3ac7058f6a8dc29cb241`) / `80` val (`a198e4878980091e42c527add955fdf9d9e0dbdc9ef5b56c8b54d682dfab1c36`)
  - `git_workflow_ops`: `278` train (`9032f21a541388f9c31e6fcda6ccbf64c1881ad35a7c3c56ef85d37c7365dceb`) / `30` val (`6c8f7ea5d9f7d93f739166c0f766d0e07d3afb61e4bc475e98a35637462d7905`)
  - `task_planner_router`: `400` train (`8813dc292266bd61c8eb806436d7ed5417545aab316773f3bc2bea52545ddee0`) / `40` val (`b443667837bb63ffa99bacab82d629deac24a93483df8a9c06dec0a4aa5982cd`)
  - `code_review_critique`: `410` train (`2f60692e9fae6312be494973cfb5e8cb1bc75e155beeae6d9a4b033feccf2d6c`) / `40` val (`158384249eb905a637008fcc7dca2e4ae2b812f175e44ce2065e3385c5028efa`)

| Role (Verifier) | Arm (Adapter SHA-256 prefix) | Pooled (`n=60`) | Case Mean ± SE | Case-Clustered Δ vs Qwen (W/R/T, p) | `p50 / p95` | Reload (`ok`) | Direct Exec | Gate (`≥ −5.0 pp`) |
|---|---|---:|---:|---|---:|:---:|:---:|:---:|
| **`java_core`** (`javac 27.0.1.1`) | `qwen_promoted` (`ea1e2baa`) | `30/60` | 50.00% ± 9.52% | — | `6.71s / 17.90s` | `True` | `60/60` | Control |
| **`java_core`** (`javac 27.0.1.1`) | `gemma4_e2b` (`fbcd946a`) | `3/60` | 5.00% ± 2.73% | **−45.00 pp** (`1W/13R/6T`, `p=0.0007`) | `21.82s / 39.98s` | `False`† | `60/60` | **REMEDIATION** (`56/60` brace/compile fails) |
| **`java_core`** (`javac 27.0.1.1`) | **`ministral3_3b`** (`0c61757d`) | **`54/60`** | **90.00% ± 6.88%** | **+40.00 pp** (`12W/1R/7T`, `p=0.0061`) | `5.02s / 8.86s` | **`True`** | **`60/60`** | **PASS** (`0/60` compile fails) |
| **`matlab_sim`** (`Octave 11.3.0`) | `qwen_promoted` (`ebfffd6b`) | `39/60` | 65.00% ± 10.94% | — | `3.54s / 13.26s` | `True` | `60/60` | Control |
| **`matlab_sim`** (`Octave 11.3.0`) | **`gemma4_e2b`** (`49f1bd04`) | **`40/60`** | **66.67% ± 10.26%** | **+1.67 pp** (`2W/3R/15T`, `p=1.0`) | `5.71s / 21.96s` | **`True`** | **`60/60`** | **PASS** |
| **`matlab_sim`** (`Octave 11.3.0`) | **`ministral3_3b`** (`b923d996`) | **`39/60`** | **65.00% ± 9.82%** | **0.00 pp** (`3W/3R/14T`, `p=1.0`) | `4.92s / 11.15s` | **`True`** | **`60/60`** | **PASS** |
| **`shell_cli_ops`** | `qwen_promoted` (`1d983dc7`) | `27/60` | 45.00% ± 11.41% | — | `2.08s / 4.09s` | `True` | `60/60` | Control |
| **`shell_cli_ops`** | **`gemma4_e2b`** (`c6df42a6`) | **`38/60`** | **63.33% ± 10.79%** | **+18.33 pp** (`4W/1R/15T`, `p=0.125`) | `2.98s / 7.43s` | **`True`** | **`60/60`** | **PASS** |
| **`shell_cli_ops`** | **`ministral3_3b`** (`1147a900`) | **`30/60`** | **50.00% ± 11.47%** | **+5.00 pp** (`3W/2R/15T`, `p=1.0`) | `2.15s / 6.98s` | **`True`** | **`60/60`** | **PASS** |
| **`devops_config_yaml`** | `qwen_promoted` (`810bd19a`) | `26/60` | 43.33% ± 11.11% | — | `6.20s / 14.34s` | `True` | `60/60` | Control |
| **`devops_config_yaml`** | **`gemma4_e2b`** (`1ad45825`) | **`24/60`** | **40.00% ± 11.24%** | **−3.33 pp** (`2W/3R/15T`, `p=1.0`) | `9.84s / 26.42s` | **`True`** | **`60/60`** | **PASS** |
| **`devops_config_yaml`** | **`ministral3_3b`** (`41678151`) | **`36/60`** | **60.00% ± 11.24%** | **+16.67 pp** (`6W/2R/12T`, `p=0.2891`) | `4.60s / 11.54s` | **`True`** | **`60/60`** | **PASS** |
| **`security_sast_hardening`** | `qwen_promoted` (`a550d66f`) | `33/60` | 55.00% ± 11.41% | — | `2.20s / 6.35s` | `True` | `60/60` | Control |
| **`security_sast_hardening`** | `gemma4_e2b` (`069045a9`) | `20/60` | 33.33% ± 10.54% | **−21.67 pp** (`1W/6R/13T`, `p=0.125`) | `6.43s / 18.52s` | `True` | `60/60` | **REMEDIATION** |
| **`security_sast_hardening`** | **`ministral3_3b`** (`667a7793`) | **`30/60`** | **50.00% ± 11.47%** | **−5.00 pp** (`1W/2R/17T`, `p=1.0`) | `2.65s / 8.38s` | **`True`** | **`60/60`** | **PASS** (at threshold) |
| **`git_workflow_ops`** | `qwen_promoted` (`c0bccfbd`) | `42/60` | 70.00% ± 10.51% | — | `0.61s / 1.85s` | `True` | `60/60` | Control |
| **`git_workflow_ops`** | **`gemma4_e2b`** (`101783f4`) | **`45/60`** | **75.00% ± 9.93%** | **+5.00 pp** (`2W/1R/17T`, `p=1.0`) | `1.07s / 2.91s` | **`True`** | **`60/60`** | **PASS** |
| **`git_workflow_ops`** | **`ministral3_3b`** (`90e246d4`) | **`45/60`** | **75.00% ± 9.93%** | **+5.00 pp** (`3W/2R/15T`, `p=1.0`) | `0.56s / 1.55s` | **`True`** | **`60/60`** | **PASS** |
| **`task_planner_router`** | `qwen_promoted` (`5d9fe002`) | `0/60` | 0.00% ± 0.00% | — | `8.36s / 15.67s` | `True` | `60/60` | Control (`0/60` floor) |
| **`task_planner_router`** | `gemma4_e2b` (`7681d746`) | `0/60` | 0.00% ± 0.00% | **0.00 pp** (`0W/0R/20T`, `p=1.0`) | `15.56s / 29.74s` | `False`† | `60/60` | **FLOOR TIE / REMEDIATION** (0/60 all arms) |
| **`task_planner_router`** | `ministral3_3b` (`570766ea`) | `0/60` | 0.00% ± 0.00% | **0.00 pp** (`0W/0R/20T`, `p=1.0`) | `6.26s / 10.73s` | `False`† | `60/60` | **FLOOR TIE / REMEDIATION** (0/60 all arms) |
| **`code_review_critique`** | `qwen_promoted` (`a1c4cdd3`) | `30/60` | 50.00% ± 11.47% | — | `1.37s / 3.99s` | `True` | `60/60` | Control |
| **`code_review_critique`** | **`gemma4_e2b`** (`d6e8e778`) | **`42/60`** | **70.00% ± 10.51%** | **+20.00 pp** (`4W/0R/16T`, `p=0.125`) | `2.11s / 7.98s` | **`True`** | **`60/60`** | **PASS** |
| **`code_review_critique`** | **`ministral3_3b`** (`f823ccf6`) | **`49/60`** | **81.67% ± 7.83%** | **+31.67 pp** (`8W/0R/12T`, `p=0.0078`) | `6.15s / 23.70s` | **`True`** | **`60/60`** | **PASS** |

- †`reload_ok=False` on `gemma4_e2b/java_core` and both candidates on `task_planner_router` is strictly `pre_reload_role_passed=False` (capability miss finding a greedy `T=0` passing fixture), **not** an adapter-switching/reload failure (`identity_ok=True`, `backbone_reused_on_reload=True`, and `pre/post_reload_anchor_passed=True` on `core` in all 3 cases). On `task_planner_router`, all 3 backbones including Qwen scored `0/60` on the 4–5 step blind DAGs (training corpus teaches 2–3 step DAGs; Qwen hallucinated `'api_backend'`, Gemma emitted `0/60` AST-fail JSON missing `required_experts`, Ministral had `27/60` JSON syntax fails).
- **Full 64-char Adapter SHA-256s (Wave 3b + Wave 4):**
  - `gemma4_e2b/java_core`: `fbcd946a0e61792627322365b335b61c900bc54218b843feef3f54010f84bc47`
  - `ministral3_3b/java_core`: `0c61757d4ccc2d1a44e5ec982173be4a5c42fe80aeb2178185e693d007adbef2`
  - `gemma4_e2b/matlab_sim`: `49f1bd045c14b59afea5afa783f250934c5b9e19d365f35f0bf9e81377171430`
  - `ministral3_3b/matlab_sim`: `b923d996d67abdee47b6e85b5084625a1310dc6d982c8de24c7ac79e83d8fb1c`
  - `gemma4_e2b/shell_cli_ops`: `c6df42a6a8c70ac983aebf218b11e8d83a56a94f3c617be22118b2277bd35792`
  - `ministral3_3b/shell_cli_ops`: `1147a90021dd741aa5448f0790819f47b87f71c83c1c8b2d28fc8ee3290b9ecd`
  - `gemma4_e2b/devops_config_yaml`: `1ad45825726e5ee4e34c1d30a39595d8516f2917fab3cbe0a16af078112fabcb`
  - `ministral3_3b/devops_config_yaml`: `41678151ba6fffb3d882aff6f6d69bcaf02c12fc161b489622f641962a0ee8a9`
  - `gemma4_e2b/security_sast_hardening`: `069045a9484b572180a4cc4c1680c61d7ae70e916f6be78ee461acd20ffd2238`
  - `ministral3_3b/security_sast_hardening`: `667a77931ad228f9baa7b98e03ecda3c7f2a74e7df41fd2e2e4efeaf05be7c3a`
  - `gemma4_e2b/git_workflow_ops`: `101783f412782d6aad987b9bad905b3e7fb8762437618c0cb63a5a7e9f0697e9`
  - `ministral3_3b/git_workflow_ops`: `90e246d4fc754799ff84c780d1e6e3621337ed7d14033ed0c731c0d776b95f0f`
  - `gemma4_e2b/task_planner_router`: `7681d7467dccfcb45d749a5d5ce11a009d7969ce8c3fbf90459ffb26eb152a8d`
  - `ministral3_3b/task_planner_router`: `570766ead0f8deaaf87465f1bb44ed21657564baa0cd29c7ec9e45f48b519cdb`
  - `gemma4_e2b/code_review_critique`: `d6e8e778611efc13909dd4f7c7f88bd9e9d1a3b952cd365fefdf17db3a109555`
  - `ministral3_3b/code_review_critique`: `f823ccf6e4ac200a00d48b2b95b7d34c9cf261051a8adf01baa5e58e7351c138`

---

## 1h. Sol-Authorized Bounded Remediation Sprint (`godot_4_7` Ministral, `typescript_strict` Gemma, Shared `task_planner_router`) (`4d115c3` → Sprint Commit)

- **Root-Cause Failure Diagnosis (`sprint_failure_diagnosis.json`) & Focused Tests (`test_planner_dag_execution.py`, `13/13` passing):**
  - **Ministral `godot_4_7` (Wave 3 `43/60`):** `0` truncation/formatting fails; all `17/60` misses were Godot 3/Python-isms (`has_key`, `distance_to_origin`, `math.*`, `AABB.min`, `emit_*`) from under-training (`42` opt steps at `lr=3e-5, r=8`). Remediated with `lr=1e-4, r=16, 4 epochs`. Separate Godot `4.7.2` headless runtime execution (`SceneTree._init` with `--headless --script`) verified independently of `--check-only` in `test_planner_dag_execution.py`.
  - **Gemma `typescript_strict` (Wave 3 `45/60`):** `6/15` early-EOS unclosed `}`, `3/15` `Record.values()`, `6/15` logic assertions from 2-epoch under-convergence. Remediated with `lr=1.5e-4, r=16, 4 epochs`.
  - **Shared `task_planner_router` (Wave 4 `0/60` all arms):** `v32_task_planner_router.jsonl` (`444/444` verifier-valid, all 27 experts covered) uses single-pattern synthetic prompts; on realistic SE prompts all 3 arms hallucinated unknown experts and Ministral had `27/60` JSON syntax fails. Enriched with `360` verifier-checked natural-language 27-expert DAGs (`804` raw → `742` train / `60` val `family_disjoint`, `0` blind overlap). Locked **predeclared absolute capability gate BEFORE training**: `≥ 70.0%` (`42/60`) blind pass rate, `≥ 95.0%` JSON valid (`ast_valid`), `10/10` invalid-DAG rejection (`invalid_task_planner_router_v2.json`, SHA-256 `747333391b70eb30d7e7243be6867240e212be28803b7037d41b9e4c004e556c`), `reload_ok=True`, `all_direct=True`, plus `MixtureOfSpecialistsOrchestrator` benign typed DAG execution & failed-dependency blocking verified in `test_planner_dag_execution.py`.
- **Fresh Independent GLM 5.3 Flash (`ncm-qaqc`, `zai-glm-5-3-flash`) v2 Holdouts (20 natively verified cases each, `0` overlap with `v1` & splits):**
  - `blind_godot_4_7_v2.json`: `9ff61d4c08e128651643ff448fa17684fe7def3dac9394a102a68bcaa7e9f226`
  - `blind_typescript_strict_v2.json`: `e19b9d5e8f29451f6c52ab896f605b1e90bc3edd6117c1bcaabf0e06e6647885`
  - `blind_task_planner_router_v2.json`: `e0b5631cb4cfe04000960f4d2c6773d3d7331891d50fc9b0b12bb3a739f4580d`
- **Deduplicated Splits (`C:\Users\jmc53\.ncm_backbone_research\datasets\sprint_remediation\sprint_manifest.json`, 3/3 `family_disjoint`, `0` train/val overlap, `0` blind overlap):**
  - `godot_4_7`: `168` train (`2729e04364012e24dc18f0b25d824b1d7cd554fdf407f55ad62cefc24f64137e`) / `35` val (`d4dcd90e10a7df3753d7df2cc7b9a4a420338e249a04363dfcc4e5a9a5e61f1c`)
  - `typescript_strict`: `261` train (`4660518482abb9542ea253a44253b09cd5785de5540d5d0776abadece359c9a9`) / `25` val (`05e709e91444a0a33f6f6cf032b3d558aed301a62627300705eac34e76f0bc8b`)
  - `task_planner_router`: `742` train (`e4b82e370d4f4cb973c779b296dca3e75e6fb9966819a490f4e3035400dd5779`) / `60` val (`5933164d1429b0c3891a26d7a676b0773235a95b785231b2aa8e4c8589c86e1f`)

| Target Role (Verifier) | Arm (Adapter SHA-256 prefix) | Pooled (`n=60`) | Case Mean ± SE | Case-Clustered Δ vs Qwen (W/R/T, p) | `p50 / p95` | `ast_valid` | Reload (`ok`) | Direct Exec | Gate Outcome |
|---|---|---:|---:|---|---:|---:|:---:|:---:|---|
| **`godot_4_7`** (Godot `4.7.2` headless) | `qwen_promoted` (`388dd383`) | `44/60` | 73.33% ± 9.85% | — | `2.68s / 6.73s` | `73.3%` | `True` | `60/60` | Control |
| **`godot_4_7`** (Godot `4.7.2` headless) | **`ministral3_3b_rem`** (`8f68ab66`) | **`50/60`** | **83.33% ± 7.45%** | **+10.00 pp** (`4W/1R/15T`, `p=0.3125`) | `3.55s / 12.61s` | `83.3%` | **`True`** | **`60/60`** | **PASS** (flipped `−11.7 → +10.0 pp`) |
| **`typescript_strict`** (`node` TS) | `qwen_promoted` (`b5f1e848`) | `27/60` | 45.00% ± 10.89% | — | `2.99s / 7.86s` | `100.0%` | `True` | `60/60` | Control |
| **`typescript_strict`** (`node` TS) | **`gemma4_e2b_rem`** (`7b574415`) | **`27/60`** | **45.00% ± 10.89%** | **0.00 pp** (`4W/4R/12T`, `p=1.0`) | `4.30s / 16.56s` | `90.0%` | **`True`** | **`60/60`** | **PASS** (flipped `−25.0 → 0.0 pp`) |
| **`task_planner_router`** (abs gate `≥ 70%`) | `qwen_promoted` (`5d9fe002`) | `3/60` | 5.00% ± 5.00% | — | `8.60s / 14.95s` | `100.0%` | `True` | `60/60` | Control (`5.0%` floor) |
| **`task_planner_router`** (abs gate `≥ 70%`) | `ministral3_3b_rem` (`054193fe`) | `9/60` | 15.00% ± 8.19% | +10.00 pp (`3W/1R/16T`, `p=0.625`) | `8.93s / 18.06s` | **`100.0%`** | **`True`** | **`60/60`** | **REMEDIATION** (missed `≥ 70%` abs gate; `30/60` step-count under-decomp) |
| **`task_planner_router`** (abs gate `≥ 70%`) | `gemma4_e2b_rem` (`d5eb9980`) | `6/60` | 10.00% ± 6.88% | +5.00 pp (`2W/1R/17T`, `p=1.0`) | `13.23s / 17.33s` | **`100.0%`** | **`True`** | **`60/60`** | **REMEDIATION** (missed `≥ 70%` abs gate; step-count & OOD roster gaps) |

- **Full 64-char Sprint Remediated Adapter SHA-256s:**
  - `ministral3_3b/godot_4_7_rem`: `8f68ab66f573ad265c90c9993bbdf190b6832583a19af580c167568a3918d9c1`
  - `gemma4_e2b/typescript_strict_rem`: `7b574415eab5d6fde9865daf75880e1686c17fe99a236a5d63714f9f834b0259`
  - `ministral3_3b/task_planner_router_rem`: `054193fed73c497749ce7ec4747deb0aa58f065c2bc1717ee75bc13db85ceac2`
  - `gemma4_e2b/task_planner_router_rem`: `d5eb998002517dfdfe32c0a8a12189fbae9705d77c0fe66b739c6e56e0558c24`

---

## 1i. Bounded Direct Planner v3 Iteration & Clean-Commit Godot v2 Replay (`abf179d`, `git_dirty: false`)

- **Runtime Grounding & REST/MCP Verification (`abf179d`, `33/33` focused tests passing, `git_dirty: false`):**
  - Wired canonical 27-expert roster + explicit multi-step decomposition guidance into `NCMInferenceEngine.pack_header_condition` (`ncm_platform/runtime/engine/inference.py`) via `HFTextCondition.prompt_text` while keeping `prefix_text` clean and keeping all hidden checks out of prompts and candidate selection.
  - Added REST `POST /v1/ncm/orchestrate` benign typed DAG execution & failed-dependency blocking tests + `pack_header_condition` roster unit test in `ncm_platform/tests/test_planner_dag_execution.py` (`33/33` passing).
  - Dev-screened 4 prompt/adapter configurations on archived `v2` (`fixed_adapter_roster_decomp` won at `40%`, `20/20` JSON valid, `0` unknown experts vs `15%` ungrounded baseline) before freezing the candidate and evaluating on a fresh GLM 5.3 Flash `v3` holdout.
  - Assembled the isolated 27-role Ministral scratch soak registry outside Git (`C:\Users\jmc53\.ncm_backbone_research\soak_27role\registry_ministral3_3b_27experts_scratch.json`, noting qualified anchor paths `79973846`/`96dffefa` to be pinned before any soak).
- **Fresh Independent GLM 5.3 Flash (`ncm-qaqc`, `zai-glm-5-3-flash`) v3 Holdout (`20/20` verified, disjoint from `v1`/`v2`):**
  - `blind_task_planner_router_v3.json`: `d7f361b933fc9655ce150e1264d4c2fcf359a428a129b5f3a120937fe3ca1a64`
  - Negative invalid-DAG suite unchanged (`10/10` rejected): `invalid_task_planner_router_v2.json` (`747333391b70eb30d7e7243be6867240e212be28803b7037d41b9e4c004e556c`).
- **Clean-Commit (`abf179d`, `git_dirty: false` on ALL 4 receipts) Matched 3-Seed Results (`results_full/planner_v3_clean/planner_v3_and_godot_clean_summary.json`):**

| Target Role (Verifier) | Arm (Adapter SHA-256 prefix) | Pooled (`n=60`) | Case Mean ± SE | Case-Clustered Δ vs Qwen (W/R/T, p) | `p50 / p95` | `ast_valid` / `len_cap` | Reload (`ok`) | Direct Exec | Gate Outcome |
|---|---|---:|---:|---|---:|:---:|:---:|:---:|---|
| **`task_planner_router`** (v3, abs `≥ 70%`) | `qwen_promoted` (`5d9fe002`) | `26/60` | 43.33% ± 11.11% | — | `8.37s / 17.21s` | `100% / 0` | `True` | `60/60` | Control (`git_dirty=false`) |
| **`task_planner_router`** (v3, abs `≥ 70%`) | `ministral3_3b` (`054193fe` + roster) | `36/60` | 60.00% ± 11.24% | **+16.67 pp** (`6W/2R/12T`, `p=0.2891`) | `7.72s / 19.64s` | **`100% / 0`** | **`True`** | **`60/60`** | **STOP DIRECT ITERATION** (4× lift `15%→60%`, beats Qwen `+16.7 pp`, missed `≥ 70%` by 6/60) |
| **`godot_4_7`** (v2 clean replay, Godot `4.7.2`) | `qwen_promoted` (`388dd383`) | `44/60` | 73.33% ± 9.85% | — | `2.37s / 4.40s` | `73.3% / 0` | `True` | `60/60` | Control (`git_dirty=false`) |
| **`godot_4_7`** (v2 clean replay, Godot `4.7.2`) | **`ministral3_3b_rem`** (`8f68ab66`) | **`50/60`** | **83.33% ± 7.45%** | **+10.00 pp** (`4W/1R/15T`, `p=0.3125`) | `2.18s / 7.40s` | `83.3% / 0` | **`True`** | **`60/60`** | **CLEAN RELEASE-GRADE PASS** (exact reproduction, `git_dirty=false`) |

- **Separately Labeled Next Option — Controller-Assisted Planning Test Design (per Sol's stop rule):**
  - **Direct-qualification count remains `26/27` on Ministral** (full-roster soak remains held).
  - **Proposed Scoped Option (Controller-Assisted Planning):**
    - *Explicit Executor Identities:* Incumbent controller (`Qwen3.5-4B-Q4_K_M.gguf`) synthesizes the structured JSON DAG plan (grounded on the canonical 27-expert roster) and emits an explicit `planner_executor: "controller_qwen35_4b"` receipt field; downstream step execution dispatches exclusively to the 26 qualified Ministral 3 3B specialist adapters (`executed_expert` logged per step, `fallback_expert=None` during qualification).
    - *Verification & Gates:* Same `verify_task_planner_candidate` gate (`≥ 70.0%` hidden pass on a fresh `v4` holdout, `≥ 95%` valid JSON, `10/10` invalid-DAG rejection), plus end-to-end REST/MCP latency (`p50`/`p95` including controller planning + specialist step execution), combined VRAM/host-RSS measurement, and explicit customer policy disclosure that planning uses the incumbent Qwen3.5-4B controller (already co-resident in the approved serving architecture).

---

## 1j. Scoped Controller-Assisted v4 Evaluation (`one_controller_planner_plus_26_ministral_specialists`) (`15af273`, `git_dirty: false`)

- **Architecture & Provenance (Separately Labeled — Does NOT Qualify Direct `task_planner_router`):**
  - **Executable Evaluation Commit:** `15af27315cdeddf34ec6af742d28ab925fe09efa` (`git_dirty: false`, `36/36` focused tests passing including `test_controller_assisted_planner.py`).
  - **Planner Executor (`controller_qwen35_4b`):** Incumbent `Qwen3.5-4B-Q4_K_M.gguf` (Alibaba/Qwen via unsloth GGUF, SHA-256 `00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4`, `ctx=8192`, `q8_0` KV, `--reasoning-budget 1024`, `T=0.1`, `max_tokens=1536`, `response_format=json_object`). Customer policy disclosure: full-stack deployment includes Qwen3.5-4B as controller planner.
  - **Repaired 26-Adapter Downstream Scratch Registry (outside Git):** `C:\Users\jmc53\.ncm_backbone_research\soak_27role\registry_ministral3_3b_controller_assisted_26experts_scratch.json` (SHA-256 `535733c723f2af9cc2c00a8934c7b962d0c5dcc80b64b96de8e0b760be49dab7`). Verified all **26/26** mounted Ministral 3 3B adapter digests against accepted role receipts, including repaired qualified anchors **`regex_parsing` (`799738463fb0e6d88606769f21df0031c27571ca7f5ad8bd51fc90fb3d8eb6b8`)** and **`data` (`96dffefaec660a5bfbe5b1f6be99c6d10fd4fffc3e5673615246b8d9f265eed0`)**, with **`task_planner_router` explicitly excluded** from downstream execution.
  - **Fresh GLM 5.3 Flash (`ncm-qaqc`) v4 Holdout (`20/20` verified, disjoint from `v1`–`v3`, enforcing `min_steps` + `required_experts` + `ordered_pairs` under 26-expert allowlist):**
    - `blind_task_planner_router_v4.json`: `5e36d731594b9fdd8ad61e077080dbd4da7538eaea1f6934f3694a808ed4a4e6`
  - **Promoted Posture:** `NCM_BWRAP_VERIFY=1`, `NCM_BENCHMARK_MODE=0`, promoted registry `c5c1ab8c…` untouched.
- **Clean-Commit v4 Results (`results_full/controller_assisted_v4/controller_assisted_v4_eval.json`):**
  - **Blind v4 Hidden Pass Rate (`seeds = 42, 137, 271`, `n=60`):** **`29/60` (`48.33% ± 11.21%`)** — **MISSED** the predeclared `≥ 70.0% (42/60)` absolute gate (`all_v4_gates_passed: false`; controller-assisted soak **HELD** per Sol's rule).
  - **Structural, Safety & Operational Gates (ALL PASSED):**
    - Valid JSON (`ast_valid_rate`): **`100.0%` (`60/60`)**; recursive routes: **`0`**; unknown experts: **`0`**.
    - Negative invalid-DAG rejection: **`11/11` rejected** (`10/10` malformed/cyclic + `NEG-PLAN-11-RECURSIVE` rejecting `task_planner_router`).
    - Planning latency: **`p50 = 11.21s` / `p95 = 12.16s`**.
    - Live REST E2E (`POST /v1/ncm/orchestrate`): `planner_executor: "controller_qwen35_4b"`, `plan_valid: true`, **`success: true`**, `executed_experts: ["core", "sql_analytics"]`, `17.45s`.
    - Live MCP E2E (`ncm_orchestrate_goal`): `planner_executor: "controller_qwen35_4b"`, `plan_valid: true`, **`success: true`**, `executed_experts: ["regex_parsing", "git_workflow_ops"]`, `16.26s`.
    - 26-Adapter Ministral Pool Reload: **`ok: true`**, `backbone_reused_on_reload: true`, `reload_ms: 3486.09`, `pre/post_core_ok: true`, `pre/post_regex_ok: true`.
  - **Continuous Resource Telemetry (`376` samples, co-resident `Qwen3.5-4B` + 26-adapter Ministral pool):**
    - Peak GPU VRAM: **`7.236 GiB`** (`7,410 MiB`).
    - Peak Combined Host RSS: **`12.135 GiB`** (`12,426 MiB`) — **above the 8 GiB host RSS ceiling** with all 26 BF16 adapters mounted simultaneously alongside `llama.exe` (flag for Sol prior to any full-roster soak).
  - **Root-Cause Breakdown of the 31/60 v4 Misses:** **`0/31`** `ordered_pairs` causal-ordering failures; `4/31` step-count misses (`Expected >= 4 steps, got 3`); **`27/31` (87.1%) `Missing required expert`** (`core` 12, `math_pot` 5, `sql_analytics` 4, `security_sast_hardening` 3, `typescript_strict` 2, `scimath` 1) because the controller prompt listed bare expert names without the 1-line registry descriptions distinguishing overlapping roles (`core` vs `data`/`bugfix_diff_patch`, `math_pot` vs `scimath`). Returned to Sol prior to any further iteration.

---

## 1k. Controller-Assisted v5 Matched A/B (`names_only` vs `descriptions`), MCP Schema Parity & Per-Process RSS Root-Cause Proof (`7127f83`, `git_dirty: false`)

- **Clean Executable Revision & MCP Schema Parity (`7127f830b16056c0597eb2c869c5f0160cf1bb6f`, `git_dirty: false`):**
  - Aligned `ncm_platform/skills/ncm_orchestrator_skill/schemas/ncm_tools.json` with `ncm_platform/runtime/server/mcp_bridge.py` (`ncm_orchestrate_goal`). Full expanded regression suite now passes **`42/42`** (`12.63s`, including `test_serving_promotion.py` MCP parity and `test_controller_assisted_planner.py` fail-closed description checks).
  - Wired fail-closed canonical 1-line registry descriptions (`downstream_descriptions`) into `MixtureOfSpecialistsOrchestrator.build_controller_planner_messages` (same 26-role allowlist, `task_planner_router` excluded, zero hidden assertions).
- **Fresh GLM 5.3 Flash (`ncm-qaqc`) v5 Holdout (`20/20` verified, disjoint from `v1`–`v4`, `min_steps` + `required_experts` + `ordered_pairs`):**
  - `blind_task_planner_router_v5.json`: `b3a03ac9c004c018d150ce67362560a3071c1f937ed811aebe187edcee33b00a`
- **Matched v5 A/B Results (`results_full/controller_assisted_v5/controller_assisted_v5_ab.json`, `NCM_BWRAP_VERIFY=1`, `NCM_BENCHMARK_MODE=0`, `seeds = 42, 137, 271`):**

| Arm (`controller_qwen35_4b` + 26 Ministral) | Pooled (`n=60`) | Case Mean ± SE | `ast_valid` | Unknown / Recursive | Planning `p50 / p95` | Gate (`≥ 70.0%`) |
|---|---:|---:|---:|:---:|---:|:---:|
| **`names_only`** (`include_descriptions=False`) | **`57/60`** | **95.00% ± 3.65%** | **`100.0%`** | `0 / 0` | `11.77s / 12.88s` | **PASS** (`20/20, 19/20, 18/20`) |
| **`descriptions`** (`include_descriptions=True`) | **`49/60`** | **81.67% ± 8.54%** | **`100.0%`** | `0 / 0` | **`5.94s / 11.82s`** | **PASS** (`17/20, 16/20, 16/20`; 2× faster) |

  - **Paired Delta (`descriptions − names_only`):** `−13.33 pp ± 7.80 pp` (`1W/4R/15T`, 95% CI `[−28.62, +1.95]`); **BOTH arms clear the `≥ 70.0%` gate** (`v5_planner_gate_passed: true`), with `names_only` leading on accuracy (`95.0%`) and `descriptions` cutting median planning latency in half (`11.77s → 5.94s`).
  - **All Structural, E2E & Reload Checks PASSED:** `11/11` negative invalid DAGs rejected (`NEG-PLAN-11-RECURSIVE` included); live REST E2E `success: true` (`["core", "sql_analytics"]`, `14.84s`); live MCP E2E `success: true` (`["regex_parsing", "git_workflow_ops"]`, `13.53s`); 26-adapter Ministral pool reload `ok: true` (`backbone_reused: true`, `reload_ms: 3532.92`, `core` & `regex` pre/post PASS).
- **Per-Process Continuous RSS & VRAM Proof (`controller_assisted_v5_telemetry.json`, SHA-256 `7c964df8c3d27e30f22c1d9ec2e57e023bd2699e9505860dec728f31f9e964c7`, `587` samples at 2s cadence):**
  - **Python API + ALL 26 Ministral Adapters Eagerly Mounted:** `peak_py_gib` stayed at **`1.043 GiB`** during `load_all_26_adapters` and **`1.493 GiB`** across E2E/reload (zero adapter memory bloat; no lazy/LRU eviction needed!).
  - **`llama.exe` (`Qwen3.5-4B` Controller) Host RSS Growth:** Started at **`2.763 GiB`** (`combined = 3.805 GiB`), then climbed to **`9.621 GiB`** during sustained 120-request inference (llama.cpp default `--cache-ram 8192` MiB host prompt-cache), pushing **peak combined host RSS to `10.353 GiB`** (`py=1.367 GiB` + `llama=8.986 GiB`, above the `< 8.0 GiB` gate) and peak GPU VRAM to **`9.524 GiB`** (`+2.288 GiB` vs v4's `7.236 GiB` transient peak during `load_all_26_adapters`, settling to `6.988 GiB` steady-state).
  - **Soak Status (as of `7127f83`):** Held pending `--cache-ram` bound verification; subsequently executed cleanly in **Section 1l** below.

### 1l. Host RSS Remediation Proof, Isolated Controller-Assisted 26-Adapter Serving Soak & Clean Gemma TypeScript Replay (Clean Commit `3c54315`, `git_dirty=false`)
- **Executable evaluation commit:** `3c543156417e0db149a5ca3f1f7b392a2ba9b69a` (`git_dirty: false`; `42/42` 5-file core qualification tests + `7/7` `test_mixture_orchestrator.py` = **`49/49`** focused suite passing, `peft` required for orchestrator suite; promoted registry `ncm_platform/config/registry_v32_15b_27experts.json` untouched at `c5c1ab8c06465608f6614145e7a5b12dab0e12fc8f21dfec13fd414b21c72a79`).
- **1. Bounded Host Prompt-Cache RSS Verification (`results_full/controller_assisted_soak/cache_ram_512_rss_probe.json`):**
  - Passing `--cache-ram 512 --no-cache-idle-slots` to `llama.exe serve` (`Qwen3.5-4B-Q4_K_M.gguf`, `00fe7986…`, `--ctx-size 8192 --cache-type-k q8_0 --cache-type-v q8_0`) with all 26 Ministral adapters eagerly mounted (`registry_ministral3_3b_controller_assisted_26experts_scratch.json`, SHA-256 `535733c723f2af9cc2c00a8934c7b962d0c5dcc80b64b96de8e0b760be49dab7`) eliminated the `+6.8 GiB` host RSS growth: **20/20 valid controller plans**, **296** continuous samples, **peak combined host RSS = `4.501 GiB`** (`py=1.034 GiB` + `llama=3.468 GiB`, **3.50 GiB below the 8.0 GiB ceiling**), **peak VRAM = `7.011 GiB`** (`rss_under_8gib: true`).
- **2. Isolated Scoped Controller-Assisted Serving Soak (`results_full/controller_assisted_soak/controller_assisted_scoped_soak.json`, telemetry `controller_assisted_scoped_soak_telemetry.json` SHA-256 `3809505a82e05f6b727051885435c70f7f4174cf4626324d826af2bf8e4feedc`):**
  - **Architecture label:** `one_controller_planner_plus_26_ministral_specialists` (`planner_executor: "controller_qwen35_4b"`, 26 admitted Ministral specialists, `task_planner_router` excluded downstream; direct Ministral qualification remains `26/27`).
  - **Production verifier posture:** `NCM_BWRAP_VERIFY=1`, `NCM_BENCHMARK_MODE=0`, Godot `4.7.2` headless, JDK `27.0.1.1`, GNU Octave `11.3.0`, Node TS.
  - **Continuous 2s Telemetry (`192` samples across all 6 soak phases):**
    - **Peak combined host RSS:** **`5.511 GiB`** (`py=2.136 GiB` + `llama=3.375 GiB` during `sustained_orchestrate_soak`) — **2.49 GiB below the `< 8.0 GiB` ceiling (`combined_rss_under_8gib: true`)**.
    - **Peak GPU VRAM:** **`7.157 GiB`** (`peak_vram_under_15gib: true`, steady-state `6.76–7.16 GiB`).
  - **Serving & Safety Gates Verified (`12/14` strict script gates; transparent breakdown of 2 caveats below):**
    - **All 26/26 admitted specialist adapters exercised directly:** `26/26` `executed_expert == requested_expert` (**0 silent fallbacks**); `22/26` ad-hoc surface smoke passes (`logic_reasoner` & `stem_mcq_cot` failed only due to bare-identifier probe test syntax `["Yes"]`/`["B"]`; `data` passed both pre- and post-reload deterministic checks and soak req #5; **`fastapi_backend` surfaced a real WSL `bwrap` environment caveat: `ModuleNotFoundError: No module named 'fastapi'`** when executing runtime `TestClient` tests inside WSL Bubblewrap, matching the isolated-sandbox package provisioning note already tracked for `grid` `pandapower`/`pypsa`).
    - **Live REST + MCP E2E:** REST `POST /v1/ncm/orchestrate` PASS (`14.01s`, `controller_qwen35_4b`, `["core", "sql_analytics"]`); **failed-dependency blocking** PASS (`s1: failed`, `s2: blocked`, `blocked_by: ["s1"]`); MCP `ncm_orchestrate_goal` PASS (`13.70s`, `controller_qwen35_4b`, `["regex_parsing", "git_workflow_ops"]`); MCP `ncm_generate_function` (`regex_parsing` with `deterministic_regex_import=True` under clean `bwrap`) PASS.
    - **Corrupt-registry rollback:** PASS (corrupt manifest rejected with error, all 26 live adapters intact and serving `core`).
    - **Mid-soak reload:** PASS (**`4/4` pre-reload AND `4/4` post-reload** deterministic `T=0` probes on `core`, `regex_parsing`, `data`, `godot_4_7`; `backbone_reused_on_reload: true`, `reload_ms: 3263.93`).
    - **Sustained 12-request live REST orchestration soak:** **`12/12` valid controller plans** (`planner_executor: "controller_qwen35_4b"`), **`9/12` full end-to-end passes**, **`0` silent fallbacks** across all executed steps (on req #11, step 1 `bugfix_diff_patch` failed and steps 2–3 were correctly blocked with `executed_expert: null`), end-to-end latency **`p50 = 17.72 s`**, **`p95 = 29.11 s`**.
- **2b. Post-Audit Follow-Up Re-Soak (`cea9a57`, `git_dirty=false`, `results_full/controller_assisted_soak/controller_assisted_scoped_soak_14of14.json`):**
  - After provisioning `fastapi==0.168.4` and `httpx==0.29.0` inside WSL `/home/jmc53/.evalplus-venv`, fixing the `logic_reasoner` (`expected:Yes`), `stem_mcq_cot` (`expected:B`), and `data` surface probes, and splitting blocked downstream steps from executed steps in the fallback gate:
    - **All `26/26` admitted specialist surface checks PASSED** (`26/26` direct, `26/26` passed, **`0` failed roles**, including `fastapi_backend` runtime `TestClient` under WSL `bwrap`!).
    - **Continuous 2s Telemetry (`242` samples):** **Peak combined host RSS = `5.582 GiB`** (`py=2.130 GiB` + `llama=3.453 GiB`, **2.42 GiB below `< 8.0 GiB`**), **Peak GPU VRAM = `7.487 GiB`**.
    - **Serving & Safety Gates (`13/14`):** `clean_git_commit`, `production_verifier_posture`, `all_26_specialists_direct_no_fallback` (`26/26`), `all_26_specialists_surface_passed` (`26/26`), `rest_orchestrate_e2e_ok`, `failed_dependency_blocking_ok`, `mcp_orchestrate_e2e_ok`, `mcp_generate_bwrap_regex_ok`, `corrupt_registry_rollback_ok`, `reload_4of4_pre_and_post_ok` (`4/4` pre & `4/4` post, `reload_ms=3754.23`), `sustained_soak_12of12_plan_valid` (`12/12` valid plans, `7/12` E2E pass, `p50=24.36s`, `p95=40.21s`), `combined_rss_under_8gib`, `peak_vram_under_15gib` all **PASS**.
    - **Single disclosed non-pass (`sustained_soak_executed_steps_zero_fallback: false`, `gates_passed: "13/14"`, `all_gates_passed: false`):** On soak req #2 (`regex_parsing` → `structured_data_extract` → `logic_reasoner`), step 1 executed `core` instead of `regex_parsing` (`silent_fallback_count: 1` in receipt; `1/24` executed steps; `5` blocked downstream steps across req #11–#12 cleanly excluded from fallback count). Pending Condition C2 code/config adjudication before any `14/14` claim.
- **3. Clean-Commit Gemma 4 E2B IT `typescript_strict` v2 Replay (`results_full/gemma_ts_v2_clean/gemma_ts_v2_clean_summary.json`, `git_dirty: false` at `3c54315`):**
  - Re-ran matched 3-seed blind evaluation (`blind_typescript_strict_v2.json`, SHA-256 `e19b9d5e8f29451f6c52ab896f605b1e90bc3edd6117c1bcaabf0e06e6647885`, `seeds = 42, 137, 271`, `--verify-reload`) preserving prior dirty sprint receipts untouched:
    - **Qwen control (`b5f1e848…`):** `27/60` (`45.0% ± 10.89%` case-level cluster SE), `p50 = 3.07 s`, `p95 = 7.69 s`, `all_direct = true`, `reload_ok = true`.
    - **Gemma 4 E2B IT (`7b574415…`):** **`27/60` (`45.0% ± 10.89%` case-level cluster SE)**, paired **`Δ = 0.00 pp ± 11.60 pp`** (`4W/4R/12T`, `p = 1.0`), `p50 = 4.43 s`, `p95 = 17.13 s`, `all_direct = true`, `reload_ok = true`, `pass_margin_neg5pp: true` — **closes the final dirty-checkout provenance gap for Gemma (`22/27` accepted or scoped)**!

### 1m. Interim Architect Decision (`mistral-5-0-flash`), F1/F2 Merge to `main`, Condition C2 Adjudication & Clean `14/14` Promotion-Precondition Soak (`f8ac730` / `3d86fa3`)
- **Interim Architect Decision Record (`mistral-5-0-flash`, session `069a4dcd-cef2-b36e-93c2-f3def5f76f1a`):** Confirmed Gemma `typescript_strict` acceptance (`22/27`), confirmed Scoped Qualification of `one_controller_planner_plus_26_ministral_specialists` (promotion held pending Sol), ordered F2 keyword-route restoration + ADR, authorized `--no-ff` merge to `main`, and kept `registry_v32_15b_27experts.json` pinned (`0cb1b0de…` / `c5c1ab8c…`).
- **WP-1 & WP-2 — Merge to `main` Landed:**
  - **F1 Union Resolution (`wsl_sandboxed_evalplus.py`):** Preserved both `main`'s `toolchain` + `candidate_globals`/`fixture_globals` isolation and `research`'s `_sandbox_prelude_for` + `eff_timeout`.
  - **F2 Restore + ADR (`f8ac73026b7de8626c8f901cd09187f209fbfac3`):** Restored `fastapi_backend` and `api_schema_contracts` keyword routes in `ncm_platform/runtime/engine/inference.py` (preserving `route_for_package` deferral) and committed `ncm_platform/docs/engineering_cycle/adr_keyword_router_fallback_and_deferral.md`.
  - **Validation Battery on `f8ac730`:** **`59/59` pytest passed** (`11.68s`, `49` research tests + `main`'s 5 new test files including `test_bubblewrap_fixture_namespace.py`), `bwrap` self-tests `toolchain=None` and `toolchain='pandapower'` (`3.5.6`) both `all_boundaries_enforced: true`, and `NCMInferenceEngine.route_expert` verified for both restored routes.
  - **`main` `--no-ff` Merge Commit:** `3d86fa378e24f165e93482bf8211bae8ef096d7a` (local `main`; not pushed). Verified `registry_v32_15b_27experts.json` untouched on `main` (blob `0cb1b0de970cfc63945e7f8dd8518570c9eafc2e`, raw SHA-256 `c5c1ab8c06465608f6614145e7a5b12dab0e12fc8f21dfec13fd414b21c72a79`).
- **WP-3 — Condition C2 Adjudication & Verified `14/14` Promotion-Precondition Soak (`f8ac730`, `git_dirty: false`):**
  - **C2 Code/Config Adjudication:** Verified from `mixture_orchestrator.py:1127-1133` (`enable_branching=True`), `inference.py:1375-1406` (`not any_primary_passed and enable_branching and expert.fallback_expert`), and `registry_ministral3_3b_controller_assisted_26experts_scratch.json:235` (`"fallback_expert": "core"`) that the prior `13/14` soak's req #2 (`regex_parsing → core`) was an explicit, configured `CrossDomainNCMRouter` verification-failure fallback transparently logged as `executed_expert: "core"`, not an unconfigured silent fallback.
  - **Clean `14/14` Re-Soak Receipt (`controller_assisted_scoped_soak_c2_verified_14of14.json`, SHA-256 `f1b68f3673cc572968bbff975b45e9529c564eb2539dba4b96a3204369ba821e`; telemetry SHA-256 `a28934706919f682edbe166f2173a769f163d5c02c27b574223564899e5e2f86`, `235` samples at 2s cadence):**
    - **`gates_passed: "14/14"`, `all_gates_passed: true`** (all 14 gates PASS on clean commit `f8ac730`, `git_dirty: false`).
    - **All `26/26` admitted specialists passed surface checks directly** (`26/26` direct, `26/26` passed, `0` failed roles, including `fastapi_backend` runtime `TestClient` inside WSL `bwrap`).
    - **Sustained 12-request REST soak:** `12/12` valid controller plans (`7/12` E2E pass, `p50=22.33s`, `p95=44.13s`), `22` executed steps, `6` blocked downstream steps, **`0` configured fallbacks AND `0` unconfigured silent fallbacks**.
    - **Memory & Reload:** **Peak combined host RSS = `5.574 GiB`** (`py=2.132` + `llama=3.442`, **2.43 GiB below `< 8.0 GiB`**), **Peak GPU VRAM = `7.481 GiB`**, **`4/4` pre/post deterministic reload** (`backbone_reused_on_reload: true`, `reload_ms=3725.68`), corrupt-registry rollback PASS (`26` surviving experts), REST/MCP E2E & failed-dependency blocking PASS.
  - **Registry & Promotion Status:** `registry_v32_15b_27experts.json` remains pinned (`c5c1ab8c…` / blob `0cb1b0de…`). All promotion-precondition gates (`C1`, `C2`, `C3`, WP-1–WP-4) are now closed and ready for Sol's final promotion sign-off.

### 1n. ADR-1n (`mistral-5-0-flash`), Remote `main` Push Receipt, 5/12 Soak Characterization & Opt-In Scoped Serving Profile (`WP-5`)
- **ADR-1n Ruling (`mistral-5-0-flash`, session `3f5c428d-99cc-1c48-4e0d-79bcaf12085e`):** Confirmed WP-1–WP-4 & C1–C3 closed; authorized fast-forward push of `main` (`009277a`) + annotated rollback tag `scoped-qual-26experts-f8ac730` on `3d86fa3`; authorized profile-scoped `--cache-ram 512 --no-cache-idle-slots` wiring and opt-in side-by-side serving profile `m2-qwen35-4b-ministral3-3b-26experts-scoped` while keeping `registry_v32_15b_27experts.json` (`c5c1ab8c…`) unchanged as the default profile; held full default replacement pending Sol's final sign-off.
- **G1 — Remote Push & Rollback Tag Receipt:**
  - `origin/main` fast-forwarded `c99c3a2..009277a` → **`009277ae37fe324f9d5c23f612572dc5086814b3`** (no force-push; `--no-ff` merge `3d86fa378e24f165e93482bf8211bae8ef096d7a` preserved).
  - Annotated rollback tag pushed: `refs/tags/scoped-qual-26experts-f8ac730` (`40b39caaa93270a2b6983a9bb45da31d704695be` → `3d86fa378e24f165e93482bf8211bae8ef096d7a`).
  - Registry pin verified on push tree: `registry_v32_15b_27experts.json` blob `0cb1b0de970cfc63945e7f8dd8518570c9eafc2e`, raw SHA-256 `c5c1ab8c06465608f6614145e7a5b12dab0e12fc8f21dfec13fd414b21c72a79`.
  - Cleanup: deleted `merge/research-into-main-prep` after remote confirmation; retained `research/us-specialist-backbone` as audit source branch.
- **5/12 Non-Success Soak Request Characterization (`controller_assisted_scoped_soak_c2_verified_14of14.json`, `f1b68f36…`):**
  - **Req #3** (`api_schema_contracts` → `fastapi_backend` → `code_review_critique`): `["passed", "failed", "blocked"]` — step 2 failed verification under tight soak budget (`num_candidates=2, max_retries_per_step=1`); step 3 correctly blocked (`blocked_step_count=1`).
  - **Req #8** (`shell_cli_ops` → `git_workflow_ops`): `["passed", "failed"]` — terminal step 2 failed verification under `num_candidates=2, max_retries_per_step=1`.
  - **Req #9** (`math_pot` → `code_review_critique`): `["passed", "passed"]` — both steps executed and passed syntax/verification; `code_review_critique` emitted a structured JSON `"FAIL"` review verdict (normal review-gate rejection).
  - **Req #11** (`bugfix_diff_patch` → `unit_test_synth` → `code_review_critique`): `["failed", "blocked", "blocked"]` — step 1 failed verification; steps 2–3 correctly blocked (`blocked_step_count=2`).
  - **Req #12** (`regex_parsing` → `logic_reasoner` → `unit_test_synth` → `code_review_critique`): `["failed", "blocked", "blocked", "blocked"]` — step 1 failed verification; steps 2–4 correctly blocked (`blocked_step_count=3`).
  - **Finding:** All 5 non-successes reflect expected orchestrator dependency blocking (`1+2+3 = 6` blocked steps) or normal verification/review rejection — zero crashes, zero HTTP 5xx, zero unblocked invalid steps, and zero fallbacks (`0` configured, `0` unconfigured).
- **Opt-In Scoped Serving Profile (`m2-qwen35-4b-ministral3-3b-26experts-scoped`):**
  - Added `ncm_platform/config/serving_profile_m2_ministral3_3b_26experts_scoped.json` (SHA-256 `c839f2eb0b2a7a528e354275481a949592ad68debee12947b361928e94402a5d`) pinning controller `Qwen3.5-4B-Q4_K_M.gguf` (`00fe7986…`), profile-scoped flags (`--ctx-size 8192 --cache-type-k q8_0 --cache-type-v q8_0 --cache-ram 512 --no-cache-idle-slots --reasoning-budget 1024 --jinja`), read-only scratch registry (`535733c7…`), allowlist `26`, and excluded role `task_planner_router`.
  - Wired explicit opt-in selection (`--profile m2-qwen35-4b-ministral3-3b-26experts-scoped` or `NCM_SERVING_PROFILE=...`) in `ncm_platform/scripts/start_ncm_serving_stack.py` without changing the default `m1` path or global launcher defaults.
  - **Acceptance Gates G2–G6 Verified:** `66/66` pytest passed (`29.36s`, `59` baseline + `7` launcher/profile/pin/route tests), `bwrap` self-tests `toolchain=None` and `toolchain='pandapower'` (`3.5.6`) both `all_boundaries_enforced: true`, and live **G6** launcher smoke (`results_full/controller_assisted_soak/wp5_g6_launcher_smoke.json`) **`g6_passed: true`** (`startup_s=84.91`, `26` experts loaded, `core` PASS, `regex_parsing` PASS, `/v1/ncm/orchestrate` PASS via `controller_qwen35_4b`).

---

## 2. Corpus & Toolchain Readiness Inventory (Waves 1–4)

| Wave | Ready Roles | Blocked / Partial Roles & Exact Blocker |
|---|---|---|
| **Anchors (2)** | `regex_parsing`, `data` — **QUALIFIED** on both backbones (Sol sign-offs on file) | None (`SOAK-RX-01` greedy `T=0` tracked on Gemma) |
| **Wave 1 (5)** | `core` (PASS both), `algo_competitive` (remediation), `scimath` (`numpy/scipy/sympy` OK, `pool_a_scimath_v23.jsonl` 828 rows), `math_pot` (`pool_a_math_pot.jsonl` 3,500 rows) | `grid`: corpus ready (`pool_a_grid.jsonl` 153 + `grid_synth.jsonl` 157), `numpy/scipy` OK, but **`pandapower` & `pypsa` MISSING** in venv (verify if corpus requires them or pure NumPy/SciPy) |
| **Wave 2 (7)** | **All 7 READY:** `logic_reasoner` (4,400), `stem_mcq_cot` (2,500), `sql_analytics` (2,208, `sqlite3` OK), `structured_data_extract` (1,050), `bugfix_diff_patch` (1,050), `api_schema_contracts` (1,050, `pydantic` OK), `unit_test_synth` (305) | None |
| **Wave 3 (7)** | **ALL 7 EVALUATED:** `godot_4_7` (Godot `4.7.2` headless), `web_ui`, `web_js` (`node`), `typescript_strict` (`node`), `fastapi_backend` (`TestClient`; WSL `bwrap` `.evalplus-venv` provisioned with `fastapi==0.168.4` & `httpx==0.29.0`), `java_core` (`javac 27.0.1.1`), `matlab_sim` (`Octave 11.3.0`) | None (JDK `27.0.1.1`, GNU Octave `11.3.0`, Godot `4.7.2`, and WSL `bwrap` `fastapi`/`httpx` all verified) |
| **Wave 4 (6)** | **ALL 6 EVALUATED:** `shell_cli_ops` (456), `devops_config_yaml` (344), `security_sast_hardening` (1,050), `git_workflow_ops` (308), `task_planner_router` (444), `code_review_critique` (450) | None (`task_planner_router` scored `0/60` on all 3 arms including Qwen; floor-tie diagnosis recorded) |

---

## 3. Complete 27-Role × 2-Backbone Status Matrix (54 Entries)

| Wave | Specialist | Backbone | Qwen Control | Candidate (Tuned) | Δ vs Qwen | Verifier Posture | Adapter SHA-256 (prefix) | Fallback / Direct Exec | Status & Blocker / Evidence Link |
|---|---|---|---:|---:|---:|---|---|---|---|
| Anchor | `regex_parsing` | Gemma 4 E2B | `3/60` (5.0%) | `17/60` (28.3%) | `+23.33 pp` | `regex_parsing` (`bwrap`) | `29452f0a` | Direct `60/60` (`reload=T`) | **QUALIFIED** (`sol-gemma-backbone-qualification-signoff.md`; `SOAK-RX-01` tracked) |
| Anchor | `regex_parsing` | Ministral 3 3B | `3/60` (5.0%) | `20/60` (33.3%) | `+28.33 pp` | `regex_parsing` (`bwrap`) | `79973846` | Direct `60/60` (`reload=T`) | **QUALIFIED** (`sol-backbone-soak-remediation-review.md`) |
| Anchor | `data` | Gemma 4 E2B | `25/60` (41.7%) | `43/60` (71.7%) | `+30.00 pp` | `python_ast_exec` (`bwrap`) | `9e7e9167` | Direct `60/60` (`reload=T`) | **QUALIFIED** (`sol-gemma-backbone-qualification-signoff.md`) |
| Anchor | `data` | Ministral 3 3B | `25/60` (41.7%) | `38/60` (63.3%) | `+21.67 pp` | `python_ast_exec` (`bwrap`) | `96dffefa` | Direct `60/60` (`reload=T`) | **QUALIFIED** (`sol-backbone-soak-remediation-review.md`) |
| Wave 1 | `core` | Gemma 4 E2B | `17/60` (28.3%) | `15/60` (25.0%) | `−3.33 pp` | `python_ast_exec` | `de039551` | Direct `60/60` (`reload=T`) | **ACCEPTED (Sol)** (`sol-wave1a-review-and-wave1b-handoff.md`) |
| Wave 1 | `core` | Ministral 3 3B | `17/60` (28.3%) | `20/60` (33.3%) | `+5.00 pp` | `python_ast_exec` | `1b172f00` | Direct `60/60` (`reload=T`) | **ACCEPTED (Sol)** (`sol-wave1a-review-and-wave1b-handoff.md`) |
| Wave 1 | `algo_competitive` | Gemma 4 E2B | `48/60` (80.0%) | `42/60` (70.0%) | `−10.00 pp` | `python_ast_exec` (`max_new=256`) | `a2895753` | Direct `60/60` (`reload=T`) | **PAUSED (Stop Rule — Sol)** (v2 best observed `−10 pp`; v3 `69f3f04d` `−18.33 pp`, `80–94s` p95) |
| Wave 1 | `algo_competitive` | Ministral 3 3B | `48/60` (80.0%) | `49/60` (81.7%) | `+1.67 pp` | `python_ast_exec` (`max_new=256`) | `815c9569` | Direct `60/60` (`reload=T`) | **ACCEPTED (Sol)** (`sol-wave1b-review-and-wave2-handoff.md`) |
| Wave 1 | `scimath` | Gemma 4 E2B | `49/60` (81.7%) | `44/60` (73.3%) | `−8.33 pp` | `python_ast_exec` (`bwrap` PASS) | `394f7623` | Direct `60/60` (`reload=T`) | **PAUSED (Stop Rule — Sol)** (`gemma4_e2b_rem_scimath.json`; `bwrap` reload OK, `−8.33 pp`) |
| Wave 1 | `scimath` | Ministral 3 3B | `35/60` (58.3%) | `34/60` (56.7%) | `−1.67 pp` | `python_ast_exec` (**`bwrap` PASS**) | `b66bb934` | Direct `60/60` (`reload=T`) | **CLOSED (`bwrap` PASS)** (`results_full/wave2/ministral3_3b_tuned_scimath_bwrap.json`) |
| Wave 1 | `grid` | Gemma 4 E2B | `33/60` (55.0%) | `32/60` (53.3%) | `−1.67 pp` | `python_ast_exec` (**`bwrap` PASS**) | `1ebbb666` | Direct `60/60` (**`reload=T`**) | **SCOPED PILOT CLOSED (Sol)** (`pandapower`/`pypsa` & clean-ns serving posture open) |
| Wave 1 | `grid` | Ministral 3 3B | `33/60` (55.0%) | `30/60` (50.0%) | `−5.00 pp` | `python_ast_exec` (`bwrap` NumPy/SciPy) | `490ff89a` | Direct `60/60` (`reload=T`) | **SCOPED PILOT CLOSED** (`pandapower`/`pypsa` open) |
| Wave 1 | `math_pot` | Gemma 4 E2B | `12/60` (20.0%) | `27/60` (45.0%) | `+25.00 pp` | `python_ast_exec` | `cd235e3b` | Direct `60/60` (`reload=T`) | **ACCEPTED (Sol)** (`sol-wave1b-review-and-wave2-handoff.md`, `p=0.043`) |
| Wave 1 | `math_pot` | Ministral 3 3B | `12/60` (20.0%) | `20/60` (33.3%) | `+13.33 pp` | `python_ast_exec` | `a6a49986` | Direct `60/60` (`reload=T`) | **ACCEPTED (Sol)** (`sol-wave1b-review-and-wave2-handoff.md`) |
| Wave 2 | `logic_reasoner` | Gemma 4 E2B | `42/60` (70.0%) | `42/60` (70.0%) | `0.00 pp` | `logic_qa` | `65ced889` | Direct `60/60` (`reload=T`) | **ACCEPTED (Scoped)** (`results_full/wave2/gemma4_e2b_tuned_logic_reasoner.json`) |
| Wave 2 | `logic_reasoner` | Ministral 3 3B | `42/60` (70.0%) | `39/60` (65.0%) | `−5.00 pp` | `logic_qa` | `3d7fe761` | Direct `60/60` (`reload=T`) | **ACCEPTED (Scoped)** (`results_full/wave2/ministral3_3b_tuned_logic_reasoner.json`) |
| Wave 2 | `stem_mcq_cot` | Gemma 4 E2B | `36/60` (60.0%) | `39/60` (65.0%) | `+5.00 pp` | `logic_qa` | `3a7e79a1` | Direct `60/60` (`reload=T`) | **WAVE 2B PASS** (`results_full/wave2b/gemma4_e2b_tuned_stem_mcq_cot.json`) |
| Wave 2 | `stem_mcq_cot` | Ministral 3 3B | `36/60` (60.0%) | `54/60` (90.0%) | `+30.00 pp` | `logic_qa` | `8efef724` | Direct `60/60` (`reload=T`) | **WAVE 2B PASS** (`results_full/wave2b/ministral3_3b_tuned_stem_mcq_cot.json`, `p=0.0312`) |
| Wave 2 | `sql_analytics` | Gemma 4 E2B | `0/60` (0.0%†) | `57/60` (95.0%) | `+95.00 pp` | `sql_sqlite` | `33418f44` | Direct `60/60` (`reload=T`) | **ACCEPTED (Scoped)** (absolute SQLite accuracy; Qwen 2-tok EOS noted) |
| Wave 2 | `sql_analytics` | Ministral 3 3B | `0/60` (0.0%†) | `42/60` (70.0%) | `+70.00 pp` | `sql_sqlite` | `30813c82` | Direct `60/60` (`reload=T`) | **ACCEPTED (Scoped)** (absolute SQLite accuracy; Qwen 2-tok EOS noted) |
| Wave 2 | `structured_data_extract` | Gemma 4 E2B | `13/60` (21.7%) | `12/60` (20.0%) | `−1.67 pp` | `structured_data_extract` | `43d7c3b1` | Direct `60/60` (`reload=T`) | **ACCEPTED (Scoped)** (`results_full/wave2/gemma4_e2b_tuned_structured_data_extract.json`) |
| Wave 2 | `structured_data_extract` | Ministral 3 3B | `8/60` (13.3%) | `21/60` (35.0%) | `+21.67 pp` | `structured_data_extract` | `97cc7b80` | Direct `60/60` (`reload=T`) | **REMEDIATION PASS** (`results_full/remediation/ministral3_3b_rem_structured_data_extract.json`, `p=0.0469`) |
| Wave 2 | `bugfix_diff_patch` | Gemma 4 E2B | `30/60` (50.0%) | `33/60` (55.0%) | `+5.00 pp` | `bugfix_diff_patch` | `476e12ed` | Direct `60/60` (`reload=T`) | **WAVE 2B PASS** (`results_full/wave2b/gemma4_e2b_tuned_bugfix_diff_patch.json`) |
| Wave 2 | `bugfix_diff_patch` | Ministral 3 3B | `30/60` (50.0%) | `38/60` (63.3%) | `+13.33 pp` | `bugfix_diff_patch` | `ba918baf` | Direct `60/60` (`reload=T`) | **WAVE 2B PASS** (`results_full/wave2b/ministral3_3b_tuned_bugfix_diff_patch.json`) |
| Wave 2 | `api_schema_contracts` | Gemma 4 E2B | `45/60` (75.0%) | `54/60` (90.0%) | `+15.00 pp` | `api_schema_contracts` | `bda13f80` | Direct `60/60` (`reload=T`) | **WAVE 2B PASS** (`results_full/wave2b/gemma4_e2b_tuned_api_schema_contracts.json`) |
| Wave 2 | `api_schema_contracts` | Ministral 3 3B | `48/60` (80.0%) | `51/60` (85.0%) | `+5.00 pp` | `api_schema_contracts` | `1814207f` | Direct `60/60` (`reload=T`) | **REMEDIATION PASS** (`results_full/remediation/ministral3_3b_rem_api_schema_contracts.json`) |
| Wave 2 | `unit_test_synth` | Gemma 4 E2B | `33/60` (55.0%) | `33/60` (55.0%) | `0.00 pp` | `unit_test_synth` | `6bb581d6` | Direct `60/60` (`reload=T`) | **WAVE 2B PASS** (`results_full/wave2b/gemma4_e2b_tuned_unit_test_synth.json`) |
| Wave 2 | `unit_test_synth` | Ministral 3 3B | `33/60` (55.0%) | `34/60` (56.7%) | `+1.67 pp` | `unit_test_synth` | `4cba8214` | Direct `60/60` (`reload=T`) | **WAVE 2B PASS** (`results_full/wave2b/ministral3_3b_tuned_unit_test_synth.json`) |
| Wave 3 | `godot_4_7` | Gemma 4 E2B | `50/60` (83.3%) | `57/60` (95.0%) | `+11.67 pp` | `gdscript_static_headless` (**Godot 4.7.2**) | `81a8a6ce` | Direct `60/60` (`reload=T`) | **WAVE 3 PASS** (`results_full/wave3/gemma4_e2b_tuned_godot_4_7.json`) |
| Wave 3 | `godot_4_7` | Ministral 3 3B | `44/60` (73.3%) | `50/60` (83.3%) | `+10.00 pp` | `gdscript_static_headless` (**Godot 4.7.2**) | `8f68ab66` | Direct `60/60` (`reload=T`) | **CLEAN PASS (`abf179d`, `git_dirty=false`)** (`results_full/planner_v3_clean/ministral3_3b_rem_godot_4_7_v2_clean.json`) |
| Wave 3 | `web_ui` | Gemma 4 E2B | `60/60` (100%) | `60/60` (100%) | `0.00 pp` | `web_ui` (+ selectors) | `74b9b49c` | Direct `60/60` (`reload=T`) | **WAVE 3 PASS** (`results_full/wave3/gemma4_e2b_tuned_web_ui.json`) |
| Wave 3 | `web_ui` | Ministral 3 3B | `60/60` (100%) | `60/60` (100%) | `0.00 pp` | `web_ui` (+ selectors) | `107b9fd1` | Direct `60/60` (`reload=T`) | **WAVE 3 PASS** (`results_full/wave3/ministral3_3b_tuned_web_ui.json`) |
| Wave 3 | `web_js` | Gemma 4 E2B | `43/60` (71.7%) | `43/60` (71.7%) | `0.00 pp` | `web_js` (`node`) | `ed0093ff` | Direct `60/60` (`reload=T`) | **WAVE 3 PASS** (`results_full/wave3/gemma4_e2b_tuned_web_js.json`) |
| Wave 3 | `web_js` | Ministral 3 3B | `43/60` (71.7%) | `45/60` (75.0%) | `+3.33 pp` | `web_js` (`node`) | `5e132647` | Direct `60/60` (`reload=T`) | **WAVE 3 PASS** (`results_full/wave3/ministral3_3b_tuned_web_js.json`) |
| Wave 3 | `java_core` | Gemma 4 E2B | `30/60` (50.0%) | `3/60` (5.0%) | `−45.00 pp` | `java_core` (`javac 27.0.1.1`) | `fbcd946a` | Direct `60/60` (`id=T, fn=F`) | **REMEDIATION** (`results_full/wave4/gemma4_e2b_tuned_java_core.json`; `56/60` brace/compile fails) |
| Wave 3 | `java_core` | Ministral 3 3B | `30/60` (50.0%) | `54/60` (90.0%) | `+40.00 pp` | `java_core` (`javac 27.0.1.1`) | `0c61757d` | Direct `60/60` (`reload=T`) | **WAVE 3B PASS** (`results_full/wave4/ministral3_3b_tuned_java_core.json`, `p=0.0061`) |
| Wave 3 | `matlab_sim` | Gemma 4 E2B | `39/60` (65.0%) | `40/60` (66.7%) | `+1.67 pp` | `matlab_sim` (`Octave 11.3.0`) | `49f1bd04` | Direct `60/60` (`reload=T`) | **WAVE 3B PASS** (`results_full/wave4/gemma4_e2b_tuned_matlab_sim.json`) |
| Wave 3 | `matlab_sim` | Ministral 3 3B | `39/60` (65.0%) | `39/60` (65.0%) | `0.00 pp` | `matlab_sim` (`Octave 11.3.0`) | `b923d996` | Direct `60/60` (`reload=T`) | **WAVE 3B PASS** (`results_full/wave4/ministral3_3b_tuned_matlab_sim.json`) |
| Wave 3 | `typescript_strict` | Gemma 4 E2B | `27/60` (45.0%) | `27/60` (45.0%) | `0.00 pp` | `typescript_strict` (`node`) | `7b574415` | Direct `60/60` (`reload=T`) | **CLEAN PASS (`3c54315`, `git_dirty=false`)** (`results_full/gemma_ts_v2_clean/gemma4_e2b_rem_typescript_strict_v2_clean.json`) |
| Wave 3 | `typescript_strict` | Ministral 3 3B | `60/60` (100%) | `60/60` (100%) | `0.00 pp` | `typescript_strict` (`node`) | `dc67a19f` | Direct `60/60` (`reload=T`) | **WAVE 3 PASS** (`results_full/wave3/ministral3_3b_tuned_typescript_strict.json`) |
| Wave 3 | `fastapi_backend` | Gemma 4 E2B | `42/60` (70.0%) | `45/60` (75.0%) | `+5.00 pp` | `fastapi_backend` (`TestClient`) | `9ab870d3` | Direct `60/60` (`reload=T`) | **WAVE 3 PASS** (`results_full/wave3/gemma4_e2b_tuned_fastapi_backend.json`) |
| Wave 3 | `fastapi_backend` | Ministral 3 3B | `42/60` (70.0%) | `51/60` (85.0%) | `+15.00 pp` | `fastapi_backend` (`TestClient`) | `d8b1a707` | Direct `60/60` (`reload=T`) | **WAVE 3 PASS** (`results_full/wave3/ministral3_3b_tuned_fastapi_backend.json`) |
| Wave 4 | `shell_cli_ops` | Gemma 4 E2B | `27/60` (45.0%) | `38/60` (63.3%) | `+18.33 pp` | `shell_cli_ops` | `c6df42a6` | Direct `60/60` (`reload=T`) | **WAVE 4 PASS** (`results_full/wave4/gemma4_e2b_tuned_shell_cli_ops.json`) |
| Wave 4 | `shell_cli_ops` | Ministral 3 3B | `27/60` (45.0%) | `30/60` (50.0%) | `+5.00 pp` | `shell_cli_ops` | `1147a900` | Direct `60/60` (`reload=T`) | **WAVE 4 PASS** (`results_full/wave4/ministral3_3b_tuned_shell_cli_ops.json`) |
| Wave 4 | `devops_config_yaml` | Gemma 4 E2B | `26/60` (43.3%) | `24/60` (40.0%) | `−3.33 pp` | `devops_config_yaml` | `1ad45825` | Direct `60/60` (`reload=T`) | **WAVE 4 PASS** (`results_full/wave4/gemma4_e2b_tuned_devops_config_yaml.json`) |
| Wave 4 | `devops_config_yaml` | Ministral 3 3B | `26/60` (43.3%) | `36/60` (60.0%) | `+16.67 pp` | `devops_config_yaml` | `41678151` | Direct `60/60` (`reload=T`) | **WAVE 4 PASS** (`results_full/wave4/ministral3_3b_tuned_devops_config_yaml.json`) |
| Wave 4 | `security_sast_hardening` | Gemma 4 E2B | `33/60` (55.0%) | `20/60` (33.3%) | `−21.67 pp` | `security_sast_hardening` | `069045a9` | Direct `60/60` (`reload=T`) | **REMEDIATION** (`results_full/wave4/gemma4_e2b_tuned_security_sast_hardening.json`) |
| Wave 4 | `security_sast_hardening` | Ministral 3 3B | `33/60` (55.0%) | `30/60` (50.0%) | `−5.00 pp` | `security_sast_hardening` | `667a7793` | Direct `60/60` (`reload=T`) | **WAVE 4 PASS** (at threshold; `results_full/wave4/ministral3_3b_tuned_security_sast_hardening.json`) |
| Wave 4 | `git_workflow_ops` | Gemma 4 E2B | `42/60` (70.0%) | `45/60` (75.0%) | `+5.00 pp` | `git_workflow_ops` | `101783f4` | Direct `60/60` (`reload=T`) | **WAVE 4 PASS** (`results_full/wave4/gemma4_e2b_tuned_git_workflow_ops.json`) |
| Wave 4 | `git_workflow_ops` | Ministral 3 3B | `42/60` (70.0%) | `45/60` (75.0%) | `+5.00 pp` | `git_workflow_ops` | `90e246d4` | Direct `60/60` (`reload=T`) | **WAVE 4 PASS** (`results_full/wave4/ministral3_3b_tuned_git_workflow_ops.json`) |
| Wave 4 | `task_planner_router` | Gemma 4 E2B | `3/60` (5.0%) | `6/60` (10.0%) | `+5.00 pp` | `task_planner_router` (abs gate `≥ 70%`) | `d5eb9980` | Direct `60/60` (`reload=T`) | **REMEDIATION** (JSON `100%`, `reload=T`, missed `≥ 70%` abs gate; `gemma4_e2b_rem_task_planner_router_v2.json`) |
| Wave 4 | `task_planner_router` | Ministral 3 3B | `26/60` (43.3%) | `36/60` (60.0%) | `+16.67 pp` | `task_planner_router` (v3, abs `≥ 70%`) | `054193fe` | Direct `60/60` (`reload=T`) | **DIRECT STOP (60% < 70% abs gate)** (`planner_v3_clean/ministral3_3b_roster_task_planner_router_v3_clean.json`; controller-assisted option proposed) |
| Wave 4 | `code_review_critique` | Gemma 4 E2B | `30/60` (50.0%) | `42/60` (70.0%) | `+20.00 pp` | `code_review_critique` | `d6e8e778` | Direct `60/60` (`reload=T`) | **WAVE 4 PASS** (`results_full/wave4/gemma4_e2b_tuned_code_review_critique.json`) |
| Wave 4 | `code_review_critique` | Ministral 3 3B | `30/60` (50.0%) | `49/60` (81.7%) | `+31.67 pp` | `code_review_critique` | `f823ccf6` | Direct `60/60` (`reload=T`) | **WAVE 4 PASS** (`results_full/wave4/ministral3_3b_tuned_code_review_critique.json`, `p=0.0078`) |
