# Full-Roster 27-Specialist Backbone Qualification — Protocol, Readiness Inventory & Wave 1a Status Matrix

- **Authorized By:** Sol (`Gemini handoff for full-roster Gemma and Ministral qualification`)
- **Branch / Evaluation Commit:** `research/us-specialist-backbone` @ **`d696fbe96fc2ec0205863dc4ec2a18cf6ccf90fa`** (`git_dirty: false`)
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
  - `core`: Both tuned candidates clear the `−5.0 pp` margin (`gemma −3.33 pp`, `ministral +5.00 pp`) and pass `reload_ok=True` with `60/60` direct execution. Primary failure mode across all three models (`24–27/60` trials) was `NAME_OR_IMPORT_ERR` on headers omitting stdlib imports in clean namespace.
  - `algo_competitive`: Tuning gave huge lifts over stock (`+38.33 pp` Gemma, `+15.00 pp` Ministral), and both passed two-adapter shared-backbone reload paired with `core` (`reload_ok=True`), but both missed Qwen (`73.33%`) on the 600-row/1-epoch pilot budget (`11/60` `SYNTAX_AST_FAIL` truncation on Gemma; `10/60` logic + `7/60` import errors on Ministral). Both require scaling to the full `4,500`-row `pool_a_algo_competitive.jsonl` + `400`-row `v26_algo_v26_polish.jsonl` corpus and fresh holdout re-evaluation.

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
| Wave 1 | `core` | Gemma 4 E2B | `17/60` (28.3%) | `15/60` (25.0%) | `−3.33 pp` | `python_ast_exec` | `de039551` | Direct `60/60` (`reload=T`) | **WAVE 1A PASS** (`results_full/wave1a/gemma4_e2b_tuned_core.json`) |
| Wave 1 | `core` | Ministral 3 3B | `17/60` (28.3%) | `20/60` (33.3%) | `+5.00 pp` | `python_ast_exec` | `1b172f00` | Direct `60/60` (`reload=T`) | **WAVE 1A PASS** (`results_full/wave1a/ministral3_3b_tuned_core.json`) |
| Wave 1 | `algo_competitive` | Gemma 4 E2B | `44/60` (73.3%) | `24/60` (40.0%) | `−33.33 pp` | `python_ast_exec` | `d0290dc1` | Direct `60/60` (`reload=T`) | **REMEDIATION** — misses `−5 pp` on 600-row/1-ep pilot; scale corpus + check truncation |
| Wave 1 | `algo_competitive` | Ministral 3 3B | `44/60` (73.3%) | `35/60` (58.3%) | `−15.00 pp` | `python_ast_exec` | `fc81a6d9` | Direct `60/60` (`reload=T`) | **REMEDIATION** — misses `−5 pp` on 600-row/1-ep pilot; scale to full 4,500+400 rows |
| Wave 1 | `scimath` | Gemma 4 E2B | Pending | Pending | — | `python_ast_exec` (OK) | — | Fallback `core` | **PENDING (Ready)** — `pool_a_scimath_v23.jsonl` (828) |
| Wave 1 | `scimath` | Ministral 3 3B | Pending | Pending | — | `python_ast_exec` (OK) | — | Fallback `core` | **PENDING (Ready)** — `pool_a_scimath_v23.jsonl` (828) |
| Wave 1 | `grid` | Gemma 4 E2B | Pending | Pending | — | `python_ast_exec` (Partial) | — | Fallback `core` | **PENDING (Dep check)** — `pandapower`/`pypsa` missing; NumPy/SciPy OK |
| Wave 1 | `grid` | Ministral 3 3B | Pending | Pending | — | `python_ast_exec` (Partial) | — | Fallback `core` | **PENDING (Dep check)** — `pandapower`/`pypsa` missing; NumPy/SciPy OK |
| Wave 1 | `math_pot` | Gemma 4 E2B | Pending | Pending | — | `python_ast_exec` (OK) | — | Fallback `logic_reasoner` | **PENDING (Ready)** — `pool_a_math_pot.jsonl` (3,500) |
| Wave 1 | `math_pot` | Ministral 3 3B | Pending | Pending | — | `python_ast_exec` (OK) | — | Fallback `logic_reasoner` | **PENDING (Ready)** — `pool_a_math_pot.jsonl` (3,500) |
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
