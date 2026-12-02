# NCM Platform (`v2.4.0`) — Architecture Evolution, Design Decisions & Classroom Build Guide

**Companion Resources:**
- **Operations & CLI/API Manual:** [NCM_OPERATIONS_AND_USER_GUIDE.md](NCM_OPERATIONS_AND_USER_GUIDE.md)
- **Interactive 16-Slide Presentation:** [NCM_Platform_Presentation.html](NCM_Platform_Presentation.html)
- **Consolidated Package Root:** `O:\Data\Programming\Github\NCM_Workflow\ncm_platform\`

---

## Part I — How the Architecture Evolved (Prototype to `v2.1` Production)

Building a local multi-specialist code generation system inside a strict **`< 1.50 GB` VRAM budget** did not emerge fully formed from a single blueprint. It evolved across **9 documented engineering & QA/QC iterations (`v0` through `v2.1`)**, where each empirical failure uncovered hidden mathematical, dataset, or systems bottlenecks that reshaped the final architecture.

```mermaid
flowchart TD
    V0["v0: 4 Divergent Starter Repos (ncm_runtime, multilang, pipeline, freshness)"] --> V1["v1-v2: Monorepo + Pure Scratch VQ-VAE (Pool A L=256) - 0.67% AST"]
    V1 --> V2["v3-v4: Fixed Norm/Interpolation + 49.2K Clean Data + KV Cache - 68.7% Bo4 AST"]
    V2 --> V3["v5-v6: Removed z_hat_gt Leak + Fixed 220-char Truncation + Batch python -I - 92.9% AST / 309 ms"]
    V3 --> V4["v7: Expanded Pool A (5 Experts) + Pool B (4 Experts, L=512) inside 1.31 GB VRAM"]
    V4 --> V5["v2.0 Empirical Pivot: Dual-Backend Shared Qwen2.5-Coder-0.5B BF16 + 9 PEFT LoRAs - 60.71% MBPP-252"]
    V5 --> V6["v2.1 Final: Speculative N=1 Greedy + Structural Stopping + Continual Replay + MCP Parity"]
```

### Measured Progression Across Key Engineering Milestones

| Milestone | Key Engineering Intervention | `core` AST (Bo4) | `core` `MBPP` Pass@1 | Latency (Bo4 Med) | VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`v1–v2` (Scratch Parallel)** | Pure non-autoregressive VQ-VAE (`scale_2..16` collapsed, missing MBPP docstrings) | `0.67%` | `0.00%` | `40–53 ms` | `0.195–0.331 GB` |
| **`v3` (`7.3K` + Causal Hybrid)** | Added `causal_blocks`, spatial `F.interpolate`, injected MBPP docstrings | `40.27%` | `0.67%` | `~500 ms` | `~0.50 GB` |
| **`v4` (`49.2K` + KV Cache)** | Cleaned corpus + causal KV cache | `68.71%` | `1.36%` | `592 ms` | `0.568 GB` |
| **`v5–v6` (Causal Hygiene)** | Eliminated `z_hat_gt` & 40% infill leaks, fixed 220-char prompt truncation, batched `python -I` | `91.27%` | `5.16%` | **`309.4 ms`** | `0.568 GB` |
| **`v7` (9 Experts, 2 Pools)** | Added `grid`, `godot_4_7` + Pool B (`web_ui`, `web_js`, `java_core`, `matlab_sim`) | `91.67%` | `5.56%` (`core`) | `855–981 ms` | `1.3096 GB` |
| **`v2.0` (`hf_lora` Pivot)** | Shared `Qwen2.5-Coder-0.5B` BF16 + 9 PEFT rank-16 LoRAs + native FIM | **`100.0%`** | **`60.71%`** (`252` tasks) | `3,138–4,257 ms` | **`1.2152 GB`** |
| **`v2.1` (Production Sign-Off)** | Speculative `N=1` greedy, boundary `StoppingCriteria`, lazy `pandas`, `PeftModel` replay, MCP parity | **`100.0%`** | **`60.0%`–`68%`** (`MBPP-25`) / **`91.67%`** (`48` domain) | **`1,876 ms`** (`MBPP-25`) / **`600 ms`** (`FIM`) | **`1.2152 GB`** |

---

## Part II — Architectural Design Decisions (`ADR-01` – `ADR-10`)

### `ADR-01` — Monorepo Consolidation & Dual-Pool Registry Contract
- **Context:** Four prototype folders had conflicting ports (`8088` vs `8765`), schema keys (`checkpoint` vs `checkpoint_path`), and unintegrated verifiers.
- **Alternatives Considered:** Maintaining separate microservices per language vs. consolidating into one unified package (`ncm_platform/`) with a strict configuration contract.
- **Chosen Design:** [config/registry.json](file:///O:/Data/Programming/Github/NCM_Workflow/ncm_platform/config/registry.json) + [runtime/engine/loader.py](file:///O:/Data/Programming/Github/NCM_Workflow/ncm_platform/runtime/engine/loader.py) enforce `max_vram_gb` (`1.5`), per-expert `verifier`, `default_temperature`, `fallback_expert`, and SHA-256 hash verification (`CheckpointParityError`) on `ncm_vq` weights and `<MASK>=0, <PAD>=1, <EOS>=2` tokenizer IDs.
- **Trade-Off:** Single-process FastAPI lifecycle keeps inter-domain latency minimal and prevents multi-process CUDA context overhead (~300 MB per extra Python GPU process).

### `ADR-02` — Standalone Conditioning & Data Hygiene Enforcement
- **Context:** Initial ingestion dropped Hugging Face instruction columns (leaving `99.3%` of MBPP headers without docstrings), truncated prompts blindly at 220 characters (`68.5%` corrupted specs), leaked repo symbols (`self.`, `tf.`), and allowed `31.4%` removed Godot 3 APIs into `godot_4_7`.
- **Chosen Design:** [data_pipeline/slicers_py_gd.py](file:///O:/Data/Programming/Github/NCM_Workflow/ncm_platform/data_pipeline/slicers_py_gd.py), [data_pipeline/ingest_corpora.py](file:///O:/Data/Programming/Github/NCM_Workflow/ncm_platform/data_pipeline/ingest_corpora.py), [data_pipeline/dedup_and_validate.py](file:///O:/Data/Programming/Github/NCM_Workflow/ncm_platform/data_pipeline/dedup_and_validate.py), and [qaqc/run_qaqc_gates.py](file:///O:/Data/Programming/Github/NCM_Workflow/ncm_platform/qaqc/run_qaqc_gates.py) enforce:
  1. Injection of natural-language prompt columns as valid Python docstrings inside `header` (`full_code.startswith(header)` = `100%`).
  2. Non-`None` AST return/yield filtering and zero unbound `ast.Load` symbols for standalone functions.
  3. Zero normalized SHA-256 hash overlap against held-out benchmarks (`0` leakage across `41,672` clean training rows).

### `ADR-03` — Multiscale Residual VQ-VAE Stabilization
- **Context:** Average-pooling across $L / l_k$ positions shrank coarse `scale_2..16` norms from `~19.6` down to `~3.0`, causing Euclidean quantization to collapse onto 1 codebook entry on Step 1, while `nn.Linear(s, seq_len)` scrambled spatial alignment and dead-code revival took 345 steps.
- **Chosen Design:** In [runtime/engine/models.py](file:///O:/Data/Programming/Github/NCM_Workflow/ncm_platform/runtime/engine/models.py):
  - Deterministic `F.interpolate(..., mode="nearest")` + channel-wise `nn.Linear(dim, dim)` replaces sequence-axis linear matrices.
  - Per-scale `F.layer_norm` normalizes residuals after `adaptive_avg_pool1d` downsampling.
  - EMA revival uses `eff_thresh = min(0.05, 0.25 * expected_per_code)` so low-token coarse scales never thrash healthy codes (`scale_2` perplexity jumped `1.0 -> 810.5`).

### `ADR-04` — Fixing Parallel Stuttering & Exposure Bias in Scratch Generators
- **Context:** Pure parallel decoding (`[] [] [] []`) suffered from conditional independence across tokens. Adding a causal decoder introduced four subtle shortcuts: ground-truth `z_hat_history` shortcuts, 35% body-token leaks during 40%-infill training, BPE quote+newline token merges (`"""\n`), and AdamW weight decay crushing scalar `plan_gate -> 0.0009`.
- **Chosen Design:** [training/train_stage2_specialist.py](file:///O:/Data/Programming/Github/NCM_Workflow/ncm_platform/training/train_stage2_specialist.py) and [training/dataset_collators.py](file:///O:/Data/Programming/Github/NCM_Workflow/ncm_platform/training/dataset_collators.py) separate `cond_memory` from `z_hat_roll` via straight-through expected embeddings and isolate conditioning prefixes cleanly.

### `ADR-05` — Candidate-Level Routing vs. Token-Level Splicing
- **Context:** Early `CrossDomainNCMRouter` logic overwrote individual BPE token IDs where latent entropy exceeded threshold using a different specialist (`scimath`), corrupting syntax (`x = a / np.sqrt(b))`) and triggering fallback on 94% of calls.
- **Chosen Design:** [runtime/engine/inference.py](file:///O:/Data/Programming/Github/NCM_Workflow/ncm_platform/runtime/engine/inference.py) evaluates **complete candidate programs** at the verifier boundary and branches only whole generations when `mean_entropy > entropy_branch_threshold` (`4.5`) and an explicit compatible `fallback_expert` exists (`null` across distinct languages like `web_js`).

### `ADR-06` — Batched Isolated Verification & Lazy `pandas` Injection
- **Context:** Sequential Windows `CreateProcess` calls (`4 x 150-250 ms`) dominated runtime, candidate `print()` statements broke JSON stdout parsing, `html5lib(strict=True)` rejected valid HTML5 attributes, apostrophes in JS comments broke naive bracket counters, and unconditional `import pandas as pd` in the prelude pushed `PY-CORE-001` past the `2.0s` timeout.
- **Chosen Design:** [runtime/engine/verifiers.py](file:///O:/Data/Programming/Github/NCM_Workflow/ncm_platform/runtime/engine/verifiers.py):
  - `verify_python_candidates_batch` runs all $N$ AST-safe candidates inside one `python -I` subprocess with `redirect_stdout`/`redirect_stderr` and a delimiter marker `__NCM_BATCH_JSON__:`.
  - `_sandbox_prelude_for` injects `import pandas as pd` (`PANDAS_SANDBOX_PRELUDE`, raising timeout to `>= 5.0s`) **only** when `pd` or `pandas` is referenced in code/tests.
  - Web UI uses `html5lib(strict=False)` + balanced tag check + CSS selector checks; JS uses string/comment-aware `_check_balanced_delimiters` + `node --check` + Node `vm`.

### `ADR-07` — Empirical Dual-Backend Pivot (`ncm_vq` -> Shared BF16 + 9 LoRAs)
- **Context:** Despite `91.67%` syntax validity and `309–696 ms` speed, 25M-param scratch models plateaued at `5.56%` Pass@1 on unseen `MBPP-252` reasoning tasks without multi-billion-token pretraining.
- **Alternatives Considered:** Training larger from-scratch diffusion models on small datasets vs. sharing a pretrained `Qwen/Qwen2.5-Coder-0.5B` BF16 base model (`0.9202 GB`) with 9 domain rank-16 PEFT LoRA adapters (`33.6 MB` each).
- **Chosen Design:** Keep **both backends selectable** in `NCMModelRegistry` (`pool_coder_05b` active in `config/registry.json`, `ncm_vq` archived in `config/registry_ncm_vq_backup.json`).
- **Measured Impact:** `MBPP-252` Pass@1 jumped **10.9× (`5.56% -> 60.71%`)** at **lower total VRAM (`1.2152 GB` vs `1.3096 GB`)**, multi-domain pass hit **`91.67%` (`44/48`)**, and FIM hit **`93.3%` (`14/15`)**.

### `ADR-08` — Two-Stage Speculative Verification & Unified Structural Stopping
- **Context:** Always decoding $B=4$ sampled sequences to `max_new_tokens=160` caused `7.0s–10.8s` latency tails when 1 candidate added trailing examples, while `160` tokens truncated valid `web_ui` HTML components.
- **Chosen Design:** In [runtime/engine/inference.py](file:///O:/Data/Programming/Github/NCM_Workflow/ncm_platform/runtime/engine/inference.py):
  - Shared `_scan_code_boundary` backs both `_make_boundary_stopper` (`StoppingCriteria` checked every 4 tokens) and `_trim_hf_completion` across Python/GDScript (triple-quote & bracket depth aware), JS/Java (string/comment brace depth), MATLAB (quote-safe `%` & `end`), and nested HTML tags (`max_new=320` for `web_ui`).
  - Speculative pass runs `N=1` greedy first when `num_candidates > 1` & `temperature > 1e-5`, returning immediately when verified (`MBPP-25` median dropped `3,362 ms -> 1,876 ms`).

### `ADR-09` — Closed-Loop Continual Learning & Zero-Leak Hot-Reload
- **Context:** Re-running `train_lora_specialist.py` originally initialized fresh random LoRA weights (forgetting prior skills), used CWD-relative paths, and `POST /v1/ncm/reload` briefly held old+new base models in VRAM (`~2.4 GB` peak).
- **Chosen Design:** [training/train_lora_specialist.py](file:///O:/Data/Programming/Github/NCM_Workflow/ncm_platform/training/train_lora_specialist.py), [training/run_continual_replay.py](file:///O:/Data/Programming/Github/NCM_Workflow/ncm_platform/training/run_continual_replay.py), [runtime/engine/loader.py](file:///O:/Data/Programming/Github/NCM_Workflow/ncm_platform/runtime/engine/loader.py), and [data_pipeline/synthetic_expander.py](file:///O:/Data/Programming/Github/NCM_Workflow/ncm_platform/data_pipeline/synthetic_expander.py) support:
  - `PeftModel.from_pretrained(..., is_trainable=True)` resume at conservative `lr=5e-5`.
  - `gc.collect()` + `torch.cuda.empty_cache()` in `load_all()` (`1.2152 GB` flat post-reload).
  - `--from-frontier-db` expansion closing `frontier_questions` (`resolved = 1`).

### `ADR-10` — Stop-Gate QA/QC Discipline & MCP Parity
- **Chosen Design:** Quantitative Stop Gates (`Gates 0–5`) verify tests (`6/6`), data hygiene (`Gate 1`), checkpoints (`Gate 3`), 100-call stress + containment (`Gate 4`), and multi-domain + live MCP bridge parity (`Gate 5`) in [qaqc/run_signoff_gate4_gate5.py](file:///O:/Data/Programming/Github/NCM_Workflow/ncm_platform/qaqc/run_signoff_gate4_gate5.py) & [runtime/server/mcp_bridge.py](file:///O:/Data/Programming/Github/NCM_Workflow/ncm_platform/runtime/server/mcp_bridge.py).

---

## Part III — Step-by-Step Walkthrough: Building a Similar Project From Scratch (6-Lab Curriculum)

Instructors or students can build a complete, working mini-edition of this platform over **6 progressive lab sessions** (e.g., 3 specialists: `py_core`, `sql_analytics`, `web_widget`):

### Lab 0 — Workspace Charter, VRAM Budget & Test Skeleton
1. **Define Hard Constraints First:** Pick a VRAM cap (e.g., `< 1.50 GB` for edge laptop GPUs) and sequence budget (`seq_len = 512`).
2. **Initialize Package Layout:** Create `config/`, `data_pipeline/`, `training/`, `runtime/engine/`, `runtime/server/`, `runtime/telemetry/`, `qaqc/`, and `tests/`.
3. **Rule Zero (No Test Wrappers Fail Silently):** Put a minimal smoke test in `tests/` and wire `pythonpath = ["."]` in `pyproject.toml`.

### Lab 1 — Standalone Data Ingestion, Slicing & Gate 1 Audit
1. **Write AST / Structural Slicers:** Reject class methods referencing `self.` or global repo state unless self-contained; enforce line limits (`4–40` lines).
2. **Preserve Natural-Language Specifications:** Always pair the function signature with a docstring or leading doc-comment so `full_code.startswith(header)` holds on `100%` of training records.
3. **Implement Gate 1 Hygiene Audit:** Compute normalized SHA-256 fingerprints (`re.sub(r"\s+", " ", text.strip())`) for held-out benchmarks first, drop every colliding training row, and save `gate1_report.json` asserting `leakage_count == 0`.

### Lab 2 — Isolated Multi-Language Verifiers (`AST` + `python -I` + Containment)
1. **Static Safety Filter First:** Walk the Python AST to reject `eval`, `exec`, `open`, `subprocess`, `socket`, and destructive `os.*`/`shutil.*` calls before executing anything.
2. **Batched Subprocess Execution:** Execute all $N$ candidates inside a single `subprocess.run([sys.executable, "-I", "-c", harness], timeout=...)`, wrapping `exec()` in `redirect_stdout` / `redirect_stderr` and emitting one structured JSON line after a unique marker.
3. **Lazy Heavy Imports:** Only import `pandas` or heavy packages when regex detects them in the candidate or tests, preventing cold-start import timeouts on simple stdlib problems.

### Lab 3 — Training Specialists & Avoiding the Random-Init Replay Trap
1. **Compare Two Paradigms:**
   - *(Experiment A — Pedagogical Scratch Baseline)* Train a small causal or VQ-VAE model on `L=256` to observe first-hand why reasoning (`MBPP` Pass@1) needs broad pretraining while structure (`AST%`) converges quickly.
   - *(Experiment B — Production Pattern)* Load one compact pretrained coder model in BF16 and fine-tune separate rank-16 LoRA adapters per domain (`target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]`), masking loss (`labels = -100`) over prompt tokens so optimization targets only the completion.
2. **Incremental Replay Test:** Verify on CPU with a tiny `Qwen2Config` mock model that reloading via `PeftModel.from_pretrained(..., is_trainable=True)` preserves existing LoRA tensor values rather than re-initializing them.

### Lab 4 — Persistent Serving, Speculative Verification & MCP Bridge
1. **Registry-Driven Startup + Warmup:** Load the single shared base model once, attach multiple adapters (`set_adapter(expert)`), and run a 1-token warmup inside FastAPI's `lifespan` hook.
2. **Latency Engineering:** Implement `StoppingCriteria` keyed to language boundaries (unindented top-level Python statements, balanced JS braces, balanced HTML root tags) and evaluate `N=1` greedy before sampling `B-1` candidates.
3. **Expose Standard MCP Stdio Tools:** Wrap `GET /v1/ncm/roster`, `POST /v1/ncm/generate`, and `POST /v1/ncm/infill` inside a lightweight JSON-RPC stdio server (`mcp_bridge.py`), making sure schemas match REST endpoints verbatim and disable localhost proxy inheritance (`trust_env=False`).

### Lab 5 — Closed-Loop Telemetry, Frontier Resolution & Gate 4/5 Sign-Off
1. **SQLite Knowledge Store:** Log every inference call (`ast_valid`, `tests_passed`, `error`, `latency_ms`), hashing passing solutions into `verified_samples` and failures into `frontier_questions` (skipping missing-tool messages like `not found in PATH`).
2. **Auto-Resolve & Replay:** Write a small frontier expander pointing at a mock OpenAI server (in tests) and a local/hosted coding LLM (in production) that generates fixes, verifies them, and marks `resolved = 1`.
3. **Automate Production Sign-Off:** Run 100 consecutive mixed requests checking `0` HTTP 5xx errors, HTTP `404`/`422` validation, `< 1.50 GB` VRAM before and after, and `0%` benchmark leakage.

---

## Part IV — Classroom Exercises, Debugging Challenges & Grading Rubric

### 5 Forensic Debugging Exercises (Based on Real Incidents in This Repo)

| Exercise | Symptom Given to Students | Root Cause to Discover | Expected Fix |
| :--- | :--- | :--- | :--- |
| **Ex 1: The Blind Generator** | Model achieves 95% AST syntax validity on MBPP functions with clear names like `square_perimeter(a)` but 0% on generic names like `solution(x)` | Dataset ingestion saved `def solution(x):` without copying the Hugging Face `prompt` column into `header` as a docstring | Inject docstring into `header` + `full_code` cleanly and enforce `doc_cov >= 0.95` in Gate 1 |
| **Ex 2: The Shrinking Codebook** | Stage 1 coarse `scale_2` codebook perplexity collapses to `1.0 / 1024` codes in Epoch 1 | `adaptive_avg_pool1d` over 128 positions reduces vector norm from `19.6` to `~3.0`, letting small-norm random weights win 100% of argmins | Add `F.layer_norm` after downsampling, zero/tiny `cluster_size` init, and `min(0.05, 0.25*expected)` floor |
| **Ex 3: The Timeout Cascade** | Pure arithmetic benchmark (`assert add(2,3)==5`) suddenly times out after `2.0s` whenever an unrelated library is added to prelude | Unconditional `import pandas as pd` in every `python -I` subprocess spends ~1.8–2.2s cold-importing C extensions | Build conditional `_sandbox_prelude_for(sources, timeout)` loading `pandas` only when `pd`/`pandas` appears |
| **Ex 4: The Amnesiac Replay** | After running continual replay on 30 new verified samples, accuracy on old tasks drops sharply | Replay script called `get_peft_model(...)` with fresh random LoRA matrices at `lr=2e-4`, overwriting all prior weights | Resume via `PeftModel.from_pretrained(..., is_trainable=True)` at `lr=5e-5` + replay mix |
| **Ex 5: Tail Latency & Truncation** | Simple 3-line Python helpers take `7–10s`, while HTML cards fail with `Unclosed HTML tag <div>` | Fixed `max_new=160` lacks structural stopping criteria (decodes trailing examples until 160) yet is too short for full HTML+CSS cards | Add balanced structural `StoppingCriteria`, `web_ui` `max_new=320`, and `N=1` greedy speculative first pass |

### Suggested Classroom Capstone Extensions
- **Track A (Data Systems):** Replace `grid` and `godot_4_7` with `sql_duckdb` (`sqlite3`/`duckdb` in-memory table assertions) and `pandas_etl`.
- **Track B (Systems Languages):** Add `rust_core` or `cpp_algo` adapters paired with sandboxed `rustc` / `g++` temporary binary execution checks.
- **Track C (Latency Research):** Benchmark KV-cache quantization (`torch.int8`), `torch.compile`, or speculative draft-target verification across batch sizes `B in {1, 2, 4, 8}`.

### Instructor 100-Point Stop-Gate Grading Rubric

| Category | Criteria | Points |
| :--- | :--- | :---: |
| **Gate 0 — Reproducible Engineering** | Clean module layout, automated offline `pytest` suite (`>= 5` tests), `0` import/runtime warnings | **15** |
| **Gate 1 — Data & Leakage Hygiene** | Standalone slicers, `100%` `full_code.startswith(header)`, `0` normalized hash overlap vs benchmarks | **20** |
| **Gate 2 — Verifier Safety & Containment** | AST blocklist catches forbidden imports, `timeout` kills infinite loops, language-specific syntax/DOM checks pass | **20** |
| **Gate 3 — Specialist Quality & Memory** | Multi-adapter VRAM fits under budget (`< 1.50 GB` GPU or agreed CPU budget), `>= 90%` syntax, strong held-out Pass@1 | **20** |
| **Gate 4/5 — Runtime, MCP & Telemetry Loop** | Persistent FastAPI (`/generate`, `/infill`, `/reload`, `404`/`422`), MCP schema parity, SQLite replay + frontier resolution | **25** |
| **Total** | | **100** |
