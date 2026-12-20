# Full-Roster 27-Specialist Backbone Qualification — Protocol, Readiness Inventory & Wave 1a/1b Status Matrix

- **Authorized By:** Sol (`sol-wave1a-review-and-wave1b-handoff.md` & `gemini-27-specialist-qualification-handoff.md`)
- **Branch / Evaluation Commits:** `research/us-specialist-backbone` @ Wave 1a `d696fbe96fc2ec0205863dc4ec2a18cf6ccf90fa`, Wave 1b & `algo_competitive` remediation **`a040e2020ae7093eee19e56188b91d6c0c7fcfa7`** (`git_dirty: false` on all runs)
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

## 2. Corpus & Toolchain Readiness Inventory (Waves 1–4)

| Wave | Ready Roles | Blocked / Partial Roles & Exact Blocker |
|---|---|---|
| **Anchors (2)** | `regex_parsing`, `data` — **QUALIFIED** on both backbones (Sol sign-offs on file) | None (`SOAK-RX-01` greedy `T=0` tracked on Gemma) |
| **Wave 1 (5)** | `core` (PASS both), `algo_competitive` (remediation), `scimath` (`numpy/scipy/sympy` OK, `pool_a_scimath_v23.jsonl` 828 rows), `math_pot` (`pool_a_math_pot.jsonl` 3,500 rows) | `grid`: corpus ready (`pool_a_grid.jsonl` 153 + `grid_synth.jsonl` 157), `numpy/scipy` OK, but **`pandapower` & `pypsa` MISSING** in venv (verify if corpus requires them or pure NumPy/SciPy) |
| **Wave 2 (7)** | **All 7 READY:** `logic_reasoner` (4,400), `stem_mcq_cot` (2,500), `sql_analytics` (2,208, `sqlite3` OK), `structured_data_extract` (1,050), `bugfix_diff_patch` (1,050), `api_schema_contracts` (1,050, `pydantic` OK), `unit_test_synth` (305) | None |
| **Wave 3 (7)** | **4 READY:** `web_ui` (341), `web_js` (3,979, `node` OK), `typescript_strict` (286, `node` OK), `fastapi_backend` (200, `fastapi/httpx` OK) | **3 TOOLCHAIN BLOCKERS:** `java_core` (`java` JRE present, **`javac` JDK missing** — compiler skipped); `matlab_sim` (**`octave-cli`/`octave` missing**); `godot_4_7` (static rules OK, **`godot` binary missing** for headless CLI) |
| **Wave 4 (6)** | **All 6 READY:** `shell_cli_ops` (456), `devops_config_yaml` (344, `pyyaml` OK), `security_sast_hardening` (1,050), `git_workflow_ops` (308, `git` OK), `task_planner_router` (444), `code_review_critique` (450) | None |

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
| Wave 1 | `algo_competitive` | Gemma 4 E2B | `48/60` (80.0%) | `42/60` (70.0%) | `−10.00 pp` | `python_ast_exec` (`max_new=256`) | `a2895753` | Direct `60/60` (`reload=T`) | **REMEDIATION** (`results_full/wave1b/gemma4_e2b_tuned_algo_v2.json`; +30 pp vs v1, AST fails `11→1`, 5 pp short) |
| Wave 1 | `algo_competitive` | Ministral 3 3B | `48/60` (80.0%) | `49/60` (81.7%) | `+1.67 pp` | `python_ast_exec` (`max_new=256`) | `815c9569` | Direct `60/60` (`reload=T`) | **WAVE 1B PASS** (`results_full/wave1b/ministral3_3b_tuned_algo_v2.json`) |
| Wave 1 | `scimath` | Gemma 4 E2B | `35/60` (58.3%) | `27/60` (45.0%) | `−13.33 pp` | `python_ast_exec` (`bwrap` missing `scipy`/`sympy`) | `41a6252b` | Direct `60/60` (`reload=T`) | **REMEDIATION** (`results_full/wave1b/gemma4_e2b_tuned_scimath.json`; 0 AST/cap fails) |
| Wave 1 | `scimath` | Ministral 3 3B | `35/60` (58.3%) | `34/60` (56.7%) | `−1.67 pp` | `python_ast_exec` (`bwrap` missing `scipy`/`sympy`) | `b66bb934` | Direct `60/60` (`reload=T`) | **WAVE 1B PASS** (`results_full/wave1b/ministral3_3b_tuned_scimath.json`; WSL `scipy`/`sympy` open for soak) |
| Wave 1 | `grid` | Gemma 4 E2B | Pending | Pending | — | `python_ast_exec` (NumPy/SciPy pilot) | — | Fallback `core` | **PENDING (Scoped Pilot)** — NumPy/SciPy pilot authorized; `pandapower`/`pypsa` open |
| Wave 1 | `grid` | Ministral 3 3B | Pending | Pending | — | `python_ast_exec` (NumPy/SciPy pilot) | — | Fallback `core` | **PENDING (Scoped Pilot)** — NumPy/SciPy pilot authorized; `pandapower`/`pypsa` open |
| Wave 1 | `math_pot` | Gemma 4 E2B | `12/60` (20.0%) | `27/60` (45.0%) | `+25.00 pp` | `python_ast_exec` | `cd235e3b` | Direct `60/60` (`reload=T`) | **WAVE 1B PASS** (`results_full/wave1b/gemma4_e2b_tuned_math_pot.json`, `p=0.043`) |
| Wave 1 | `math_pot` | Ministral 3 3B | `12/60` (20.0%) | `20/60` (33.3%) | `+13.33 pp` | `python_ast_exec` | `a6a49986` | Direct `60/60` (`reload=T`) | **WAVE 1B PASS** (`results_full/wave1b/ministral3_3b_tuned_math_pot.json`) |
| Wave 2 | `logic_reasoner` | Gemma 4 E2B | Pending | Pending | — | `logic_qa` (OK) | — | None | **PENDING (Ready)** — `pool_a_logic_reasoner_v24.jsonl` (4,400) |
| Wave 2 | `logic_reasoner` | Ministral 3 3B | Pending | Pending | — | `logic_qa` (OK) | — | None | **PENDING (Ready)** — `pool_a_logic_reasoner_v24.jsonl` (4,400) |
| Wave 2 | `stem_mcq_cot` | Gemma 4 E2B | Pending | Pending | — | `logic_qa` (OK) | — | Fallback `logic_reasoner` | **PENDING (Ready)** — `pool_a_stem_mcq_cot.jsonl` (2,500) |
| Wave 2 | `stem_mcq_cot` | Ministral 3 3B | Pending | Pending | — | `logic_qa` (OK) | — | Fallback `logic_reasoner` | **PENDING (Ready)** — `pool_a_stem_mcq_cot.jsonl` (2,500) |
| Wave 2 | `sql_analytics` | Gemma 4 E2B | Pending | Pending | — | `sql_sqlite` (OK) | — | None | **PENDING (Ready)** — `pool_a_sql_analytics.jsonl` (2,208) |
| Wave 2 | `sql_analytics` | Ministral 3 3B | Pending | Pending | — | `sql_sqlite` (OK) | — | None | **PENDING (Ready)** — `pool_a_sql_analytics.jsonl` (2,208) |
| Wave 2 | `structured_data_extract` | Gemma 4 E2B | Pending | Pending | — | `structured_data_extract` (OK) | — | Fallback `core` | **PENDING (Ready)** — `v26_structured_data_extract.jsonl` (1,050) |
| Wave 2 | `structured_data_extract` | Ministral 3 3B | Pending | Pending | — | `structured_data_extract` (OK) | — | Fallback `core` | **PENDING (Ready)** — `v26_structured_data_extract.jsonl` (1,050) |
| Wave 2 | `bugfix_diff_patch` | Gemma 4 E2B | Pending | Pending | — | `bugfix_diff_patch` (OK) | — | Fallback `core` | **PENDING (Ready)** — `v26_bugfix_diff_patch.jsonl` (1,050) |
| Wave 2 | `bugfix_diff_patch` | Ministral 3 3B | Pending | Pending | — | `bugfix_diff_patch` (OK) | — | Fallback `core` | **PENDING (Ready)** — `v26_bugfix_diff_patch.jsonl` (1,050) |
| Wave 2 | `api_schema_contracts` | Gemma 4 E2B | Pending | Pending | — | `api_schema_contracts` (OK) | — | Fallback `core` | **PENDING (Ready)** — `v26_api_schema_contracts.jsonl` (1,050) |
| Wave 2 | `api_schema_contracts` | Ministral 3 3B | Pending | Pending | — | `api_schema_contracts` (OK) | — | Fallback `core` | **PENDING (Ready)** — `v26_api_schema_contracts.jsonl` (1,050) |
| Wave 2 | `unit_test_synth` | Gemma 4 E2B | Pending | Pending | — | `unit_test_synth` (OK) | — | Fallback `core` | **PENDING (Ready)** — `v32_unit_test_synth.jsonl` (305) |
| Wave 2 | `unit_test_synth` | Ministral 3 3B | Pending | Pending | — | `unit_test_synth` (OK) | — | Fallback `core` | **PENDING (Ready)** — `v32_unit_test_synth.jsonl` (305) |
| Wave 3 | `godot_4_7` | Gemma 4 E2B | Pending | Pending | — | `gdscript_static_headless` | — | None | **BLOCKED (Toolchain)** — static rules OK; `godot` headless binary missing |
| Wave 3 | `godot_4_7` | Ministral 3 3B | Pending | Pending | — | `gdscript_static_headless` | — | None | **BLOCKED (Toolchain)** — static rules OK; `godot` headless binary missing |
| Wave 3 | `web_ui` | Gemma 4 E2B | Pending | Pending | — | `web_ui` (OK) | — | None | **PENDING (Ready)** — `pool_b_web_ui.jsonl` (341) |
| Wave 3 | `web_ui` | Ministral 3 3B | Pending | Pending | — | `web_ui` (OK) | — | None | **PENDING (Ready)** — `pool_b_web_ui.jsonl` (341) |
| Wave 3 | `web_js` | Gemma 4 E2B | Pending | Pending | — | `web_js` (`node` OK) | — | None | **PENDING (Ready)** — `pool_b_web_js.jsonl` (3,979) |
| Wave 3 | `web_js` | Ministral 3 3B | Pending | Pending | — | `web_js` (`node` OK) | — | None | **PENDING (Ready)** — `pool_b_web_js.jsonl` (3,979) |
| Wave 3 | `java_core` | Gemma 4 E2B | Pending | Pending | — | `java_core` (**`javac` missing**) | — | None | **BLOCKED (Toolchain)** — JRE present, JDK `javac` missing (`pool_b_java_core.jsonl` 3,990) |
| Wave 3 | `java_core` | Ministral 3 3B | Pending | Pending | — | `java_core` (**`javac` missing**) | — | None | **BLOCKED (Toolchain)** — JRE present, JDK `javac` missing (`pool_b_java_core.jsonl` 3,990) |
| Wave 3 | `matlab_sim` | Gemma 4 E2B | Pending | Pending | — | `matlab_sim` (**`octave` missing**) | — | None | **BLOCKED (Toolchain)** — `octave-cli` missing (`pool_b_matlab_sim.jsonl` 245) |
| Wave 3 | `matlab_sim` | Ministral 3 3B | Pending | Pending | — | `matlab_sim` (**`octave` missing**) | — | None | **BLOCKED (Toolchain)** — `octave-cli` missing (`pool_b_matlab_sim.jsonl` 245) |
| Wave 3 | `typescript_strict` | Gemma 4 E2B | Pending | Pending | — | `typescript_strict` (`node` OK) | — | None | **PENDING (Ready)** — `v32_typescript_strict.jsonl` (286) |
| Wave 3 | `typescript_strict` | Ministral 3 3B | Pending | Pending | — | `typescript_strict` (`node` OK) | — | None | **PENDING (Ready)** — `v32_typescript_strict.jsonl` (286) |
| Wave 3 | `fastapi_backend` | Gemma 4 E2B | Pending | Pending | — | `fastapi_backend` (OK) | — | Fallback `core` | **PENDING (Ready)** — `v32_fastapi_backend.jsonl` (200) |
| Wave 3 | `fastapi_backend` | Ministral 3 3B | Pending | Pending | — | `fastapi_backend` (OK) | — | Fallback `core` | **PENDING (Ready)** — `v32_fastapi_backend.jsonl` (200) |
| Wave 4 | `shell_cli_ops` | Gemma 4 E2B | Pending | Pending | — | `shell_cli_ops` (OK) | — | None | **PENDING (Ready)** — `v26_shell_cli_ops.jsonl` (456) |
| Wave 4 | `shell_cli_ops` | Ministral 3 3B | Pending | Pending | — | `shell_cli_ops` (OK) | — | None | **PENDING (Ready)** — `v26_shell_cli_ops.jsonl` (456) |
| Wave 4 | `devops_config_yaml` | Gemma 4 E2B | Pending | Pending | — | `devops_config_yaml` (OK) | — | None | **PENDING (Ready)** — `v26_devops_config_yaml.jsonl` (344) |
| Wave 4 | `devops_config_yaml` | Ministral 3 3B | Pending | Pending | — | `devops_config_yaml` (OK) | — | None | **PENDING (Ready)** — `v26_devops_config_yaml.jsonl` (344) |
| Wave 4 | `security_sast_hardening` | Gemma 4 E2B | Pending | Pending | — | `security_sast_hardening` (OK) | — | Fallback `core` | **PENDING (Ready)** — `v26_security_sast_hardening.jsonl` (1,050) |
| Wave 4 | `security_sast_hardening` | Ministral 3 3B | Pending | Pending | — | `security_sast_hardening` (OK) | — | Fallback `core` | **PENDING (Ready)** — `v26_security_sast_hardening.jsonl` (1,050) |
| Wave 4 | `git_workflow_ops` | Gemma 4 E2B | Pending | Pending | — | `git_workflow_ops` (`git` OK) | — | None | **PENDING (Ready)** — `v32_git_workflow_ops.jsonl` (308) |
| Wave 4 | `git_workflow_ops` | Ministral 3 3B | Pending | Pending | — | `git_workflow_ops` (`git` OK) | — | None | **PENDING (Ready)** — `v32_git_workflow_ops.jsonl` (308) |
| Wave 4 | `task_planner_router` | Gemma 4 E2B | Pending | Pending | — | `task_planner_router` (OK) | — | None | **PENDING (Ready)** — `v32_task_planner_router.jsonl` (444) |
| Wave 4 | `task_planner_router` | Ministral 3 3B | Pending | Pending | — | `task_planner_router` (OK) | — | None | **PENDING (Ready)** — `v32_task_planner_router.jsonl` (444) |
| Wave 4 | `code_review_critique` | Gemma 4 E2B | Pending | Pending | — | `code_review_critique` (OK) | — | None | **PENDING (Ready)** — `v32_code_review_critique.jsonl` (450) |
| Wave 4 | `code_review_critique` | Ministral 3 3B | Pending | Pending | — | `code_review_critique` (OK) | — | None | **PENDING (Ready)** — `v32_code_review_critique.jsonl` (450) |
