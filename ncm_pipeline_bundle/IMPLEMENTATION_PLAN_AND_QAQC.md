# Next-Concept Modeling (NCM) Full Pipeline Implementation Plan, Stop Gates & QA/QC

## Phase 0: Corpus Curation, Tokenizer & Gold Seed Preparation
**Objective:** Standardize raw corpora (Python, Pandas, SciPy, Power Systems, Godot 4.7) into the unified `(header, full_code, unit_tests)` schema and train the shared 8,192-token Byte-Level BPE tokenizer.

* **Tasks:**
  1. **Tokenizer Training:** Train `ByteLevelBPETokenizer` (`vocab_size=8192`) on a balanced mix of Core Python, NumPy/SciPy, Pandas, and GDScript 4.7 files. Strictly lock special token IDs: `<MASK>=0`, `<PAD>=1`, `<EOS>=2`, plus domain routing tags (`<CALL_SCIMATH>`, `<CALL_PANDAS>`, `<CALL_PWR>`, `<END_CALL>`).
  2. **AST & Structural Slicing:** Filter standalone functions to `4 <= lines <= 40` (`<= 256` tokens). Separate the function signature + docstring/leading `#` comments (`header`) from the full implementation (`full_code`).
  3. **Synthetic Expansion & Verification:** Run module-grounded LLM expansion prompts and pass candidates through the 3-stage verification gate (`ast.parse` / delimiter balance, API symbol allow-list check, and sandbox execution) before committing to `.jsonl`.
* **QA/QC Checklist:**
  * [ ] **Token ID Lock Audit:** Assert `tokenizer.token_to_id("<MASK>") == 0`, `<PAD> == 1`, and `<EOS> == 2`.
  * [ ] **Window Truncation Audit:** Verify 0% of training samples exceed `seq_len = 256` tokens after appending `<EOS>`.
  * [ ] **Leakage Check:** Confirm 0% overlap between held-out evaluation suites (`MBPP` test split, `HumanEval`, held-out Godot tests) and training `.jsonl` files.
* **STOP GATE 0:** Do not initialize model training until `tokenizer.json` passes the special-token audit and each target domain has at least **1,500 verified, deduplicated training windows** (plus held-out test sets with executable assertions).

---

## Phase 1: Stage 1 Shared Multiscale VQ-VAE Training
**Objective:** Train and permanently freeze a single shared `NCMTokenizerVQVAE` across `scales = (2, 4, 8, 16, 32, 64, 128, 256)` (`K=8`) so all Stage 2 specialist generators share an identical latent space.

* **Tasks:**
  1. **Training Configuration:** Train `NCMTokenizerVQVAE` (`dim=256`, `codebook_size=2048`, `vq_layers=4`, `commitment_beta=0.25`) using `EMACodebook` (`decay=0.99`, `threshold=1.0`) and **Nested Dropout**.
  2. **Multi-Domain Batching:** Sample balanced batches across Core Python, SciMath, Pandas, Power Systems, and GDScript so shared syntax and domain identifiers compress equally well.
  3. **Artifact Bundling:** Save `vq_shared.pt` containing `state_dict`, `NCMConfig`, and the SHA-256 hash of `tokenizer.json`.
* **QA/QC Checklist:**
  * [ ] **Level-K Reconstruction Accuracy:** Evaluate token-level reconstruction accuracy at full scale (`l_8 = 256`) on a held-out validation set; must exceed **99.0%** (`recon_loss < 0.02`).
  * [ ] **Coarse-Level Trajectory Check:** Decode intermediate reconstructions `z_hat^(2)` (`l_2=4`) and `z_hat^(4)` (`l_4=16`) to confirm nested dropout produces valid structural skeletons (indentation/control flow) rather than noise.
  * [ ] **Codebook Utilization Audit:** Compute perplexity at every scale `k in {1..8}`; verify perplexity > `0.70 * codebook_size` (> 1,433 active codes out of 2,048) with zero dead-code collapse.
* **STOP GATE 1:** Do not train any Stage 2 specialist generator until `vq_shared.pt` achieves **>= 99.0% token reconstruction accuracy** at level K and **> 70% codebook perplexity** across all 8 scales.

---

## Phase 2: Stage 2 Specialist Generator Training & Checkpoint Registry
**Objective:** Train `ncm-py-core` first, then transfer-train lightweight Stage 2 `NCMGenerator` specialists (`ncm-py-scimath`, `ncm-py-data`, `ncm-py-grid`, `ncm-godot-4_7`) on top of the frozen `vq_shared.pt`.

* **Tasks:**
  1. **Base Specialist (`ncm-py-core`):** Train `NCMGenerator` (`gen_layers=6`, `dim=256`, `nhead=8`) using mixed conditioning: **60% Header Completion** (unmasked signature + docstring, body masked with `0`) and **40% Random Span Infilling** (~35% structural anchors retained, remainder `0`).
  2. **Domain Specialists:** Clone `ncm-py-core` weights and fine-tune on **80% domain-verified records + 20% `ncm-py-core` replay** to preserve general control-flow syntax.
  3. **Registry Serialization:** Save each checkpoint with `tokenizer_sha256`, `vq_sha256`, `NCMConfig`, and register it in `ncm_runtime/registry.json`.
* **QA/QC Checklist:**
  * [ ] **Hash & Config Parity Audit:** Verify `loader.py` rejects mismatched Stage 1/Stage 2 hashes and loads `vq_shared.pt` + 4 specialists in **< 1.5 GB total VRAM**.
  * [ ] **Conditioning Immutability Check:** Assert 100% character-for-character preservation of unmasked `cond_tokens` across 50 test prompts.
  * [ ] **Single-Model Pass@1 Baseline:** Benchmark each specialist on its held-out test set using Best-of-4 (`temperature=0.6`) vs. Greedy (`temperature=0.0`) sandbox selection.
* **STOP GATE 2:** Do not build the runtime API until `ncm-py-core` and at least two domain specialists pass hash-lock verification, achieve **>= 95% AST/static parse validity**, and meet domain Pass@1 targets on held-out unit tests.

---

## Phase 3: Inference Engine, Sandbox Verifiers & FastAPI/MCP Runtime
**Objective:** Wrap the models in a persistent microservice (`api.py`) and Model Context Protocol server (`mcp_bridge.py`) with entropy-based cross-domain branching and isolated execution sandboxes.

* **Tasks:**
  1. **Inference Core (`engine/inference.py`):** Implement batched `K=8` forward passes under `torch.inference_mode()`, Shannon entropy calculation at scale K, and `CrossDomainNCMRouter` infilling hand-offs when masked-span entropy exceeds `tau_branch`.
  2. **Hardened Verifiers (`engine/verifiers.py`):**
     * *Python:* `ast.parse()`, forbidden-import AST blocklist (`os.system`, `subprocess`, `shutil`, `socket`), and isolated subprocess `exec` with a **2.0-second timeout**.
     * *Godot 4.7:* Static rule checker (rejecting `yield(`, `KinematicBody`, untyped `export var`) + optional `godot --headless --check-only`.
  3. **FastAPI & MCP Bridge (`server/api.py`, `server/mcp_bridge.py`):** Expose `/v1/ncm/generate`, `/v1/ncm/infill`, and `/v1/ncm/roster`, plus stdio/SSE MCP tools.
* **QA/QC Checklist:**
  * [ ] **Latency Benchmark:** Confirm end-to-end generation + AST/unit-test verification completes in **< 35 ms median** on GPU (or < 150 ms on CPU).
  * [ ] **Sandbox Escape & Infinite Loop Test:** Feed `while True: pass` and forbidden OS calls; verify clean subprocess termination within 2.0s with zero worker crashes.
  * [ ] **Concurrency & Fuzzing Test:** Fire 20 concurrent mixed-expert requests plus malformed/oversized (`> 256` token) payloads; verify HTTP 400/422 handling and zero CUDA OOMs.
* **STOP GATE 3:** Do not connect the runtime to live LLM agents until it completes **100 consecutive mixed-expert MCP/REST calls with 0% daemon errors** and **100% sandbox containment**.

---

## Phase 4: Orchestrator Integration & Autonomous Knowledge Expansion Loop
**Objective:** Deploy the LLM Orchestrator + NCM Worker system into active workflows and close the continual learning loop via `ncm_knowledge.db`.

* **Tasks:**
  1. **Telemetry & Frontier Logging:** Record every tool invocation `(expert, header, ast_valid, tests_passed, entropy_score, branched_to, latency_ms)` in SQLite.
  2. **Continual Curriculum Loop:** Automatically route verified passes (`tests_passed == True`) into `verified_samples` and repeated failures/high-entropy branches into `frontier_questions` for targeted synthetic dataset generation and periodic Stage 2 replay fine-tuning.
* **QA/QC Checklist:**
  * [ ] **End-to-End Hybrid Benchmark:** Evaluate the full LLM + NCM pipeline on 50 held-out MBPP tasks, 15 Power System (`pandapower`/Y-bus) tasks, and 10 Godot 4.7 tasks.
  * [ ] **Fallback Resilience Audit:** Confirm that when an NCM worker fails a unit test after Best-of-4 sampling, the LLM orchestrator inspects the returned traceback and either refines the docstring/tests or writes the fallback implementation cleanly.
* **STOP GATE 4 (Production Sign-Off):** Promote to daily production use once end-to-end Pass@1 exceeds **>= 75%** on bounded specialist functions with verified wall-clock speedup over monolithic LLM generation.
