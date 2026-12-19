# Specialist Backbone Replacement — Locked Qualification Protocol

- **Authorized By:** Sol (`sol-backbone-confirmation-review.md`)
- **Branch:** `research/us-specialist-backbone`
- **Serving Registry Policy:** Promoted 27-expert registry (`config/registry_v32_15b_27experts.json`) remains pinned and untouched. `OLMo 2 1B` remains closed; `openai/gpt-oss-20b` remains deferred.
- **Policy Scope:** Covers the **specialist backbone** (`google/gemma-4-E2B-it`). Co-resident production API soak runs alongside the incumbent `Qwen3.5-4B-Q4_K_M.gguf` controller; customers whose policy applies to every model still require a separately qualified controller.
- **Confirmation Shortfall Amendment (`confirm_v2`):** The confirmation protocol targeted 40 cases (`20/20`, `60/60` trials) and delivered 33 verified cases (`18/15`, `54/45` trials) after dropping 4 `pilot_v1` function-name overlaps and 3 self-failing references. This qualification protocol restores the planned **40 unique verified cases (`20 regex_parsing`, `20 data`)** and enforces startup failure on malformed blind cases.

---

## 1. Locked Gemma 4 E2B IT Candidate & Serving Configuration

- **Model Repo & Pinned Revision:** `google/gemma-4-E2B-it` @ `4adf15748de9e1a0097b6274cee9c15836c41c37`
- **Quantization / Adapter Dtype / Tokenizer:** 4-bit NF4 (`bfloat16` compute & adapters), `<bos>` prepended when distinct from `<eos>`, `seq_len=512`.
- **Locked Adapters (outside Git under `C:\Users\jmc53\.ncm_backbone_research\adapters_confirm\gemma4_e2b\`):**
  - `regex_parsing`: SHA-256 `29452f0a2dd03e4abf937872ed4c9987c5f91ece3917262715220184ec18bea1`
  - `data`: SHA-256 `9e7e9167973f05801fcd41d6e794033c72b75df86dad6adb9af7448fbe943936`
- **Production Serving API:** FastAPI (`runtime.server.api:create_app` via `uvicorn`), endpoints `GET /health`, `GET /v1/ncm/serving-profile`, `POST /v1/ncm/generate`, `POST /v1/ncm/reload`.
- **Verifier Posture:** `python_ast_exec` / `regex_parsing` subprocess sandbox; runtime posture (`bwrap_verify_enabled`, `benchmark_mode`, `registry_canonical_sha256`) captured directly from `GET /v1/ncm/serving-profile`.
- **Co-Resident Controller:** `Qwen3.5-4B-Q4_K_M.gguf` served via `llama.exe serve -c 8192 -ctk q8_0 -ctv q8_0 -ngl 99 --reasoning-budget 1024 --jinja` (`max_tokens=1536`).

---

## 2. Predeclared Sustained 8K Production-API Soak Acceptance Limits (Frozen Before Run)

The soak exercises the live production HTTP API (`POST /v1/ncm/generate` + `POST /v1/ncm/reload`) driven by the live co-resident `Qwen3.5-4B` controller across **16 alternating routed requests** (8 `regex_parsing`, 8 `data`, including 8K-window-exercising long-context controller prompts), a **mid-soak `POST /v1/ncm/reload`**, **post-reload alternating functional checks**, and a **ranked recovery retention turn** (`incumbent_code` + `public_tests` + `unit_tests`), with **continuous 250 ms telemetry** (`nvidia-smi` GPU VRAM + utilization, and combined host RSS of controller + NCM API server):

| Metric | Predeclared Qualification Limit |
|---|---|
| Continuous peak device VRAM (`nvidia-smi`, 250 ms polling) | **`< 14.5 GiB` (`14,848 MiB`)**, zero OOMs |
| Continuous peak combined host RSS (controller + NCM API) | **`< 8.0 GiB` (`8,192 MiB`)** |
| HTTP / runtime error rate (`5xx` or unhandled exceptions) | **`0.0%` (`0` errors)** |
| End-to-end routed API latency (`controller + POST /v1/ncm/generate`) `p50` | **`≤ 30.0 s`** |
| End-to-end routed API latency (`controller + POST /v1/ncm/generate`) `p95` | **`≤ 60.0 s`** |
| Controller routing accuracy across soak turns | **`100%` (`16/16`)** |
| Mid-soak `POST /v1/ncm/reload` & post-reload functional recovery | **HTTP 200**, in-place reload (`< 200 MiB` VRAM drift), **100% post-reload functional pass** on both `regex_parsing` and `data`, and ranked recovery retention verified |

---

## 3. Fresh Qualification Blind Suite (`qualification_v3.json`) & Case-Clustered Analysis

1. **Independent Authorship & Freezing:** Authored and frozen by **GLM 5.3 Flash (`ncm-qaqc`)** prior to evaluation at `C:\Users\jmc53\.ncm_backbone_research\datasets\qual_v3\qualification_v3.json`.
2. **Balanced Size & Zero Overlap:** Exactly **40 unique verified cases** (**20 `regex_parsing`** + **20 `data`**), zero function-name overlap with `pilot_v1` AND `confirm_v2`, each carrying `public_unit_tests` (1 visible smoke assertion) and `hidden_unit_tests` (3 independent edge-case assertions) verified against a reference implementation.
3. **Fail-Fast Malformed Case Guard:** `validate_blind_cases` raises `ValueError` at startup if any blind case lacks non-empty `hidden_unit_tests` (zero silent fallback to public assertions).
4. **Case-Clustered Inference:** Evaluate across 3 fixed seeds (`42, 137, 271`), aggregate per unique case ID (`n=20` per role), and report:
   - Per-role unique-case mean pass rate ± case-clustered SE / 95% CI
   - Paired unique-case delta vs `qwen_promoted` (case wins / regressions / ties) and exact **case-level paired sign-flip p-value** (never treating repeated seeds on the same cases as independent trials)
   - Predeclared qualification margin gate: **within `−5.0 pp` of `qwen_promoted` on BOTH `regex_parsing` and `data`**.

---

## 4. Ministral 3 3B Targeted `data`-Role Remediation Track (Mistral-Permitted Only)

1. **Failure Classification First:** Compare `ministral3_3b_stock_fixed` vs `ministral3_3b_confirm_fixed` on `confirm_v2` `data` under pinned `fix_mistral_regex=True`, classify failure modes (syntax/truncation, formatting/markdown bleed, logic/edge-case, adapter overfit), and isolate formatting vs QLoRA recipe effects before retraining.
2. **Targeted Remediation & Paired Regression Gate:** Retrain only the `data` adapter with the remediated recipe, keeping the confirmed `regex_parsing` adapter fixed as a paired regression check. Return to Sol only if the remediated candidate clears **both** the `−5.0 pp` blind `data` margin (without regressing `regex_parsing`) and the co-resident routed execution check.

---

## 5. Soak Protocol Amendment (`v1.1` — Authorized by `sol-backbone-qualification-review.md`)

All frozen memory (`< 14.5 GiB` VRAM, `< 8.0 GiB` combined RSS) and latency (`p50 ≤ 30.0 s`, `p95 ≤ 60.0 s`) limits in Section 2 remain **unchanged**. The following instrumentation and posture requirements apply to both follow-up soaks (**Gemma 4 E2B IT** and **remediated Ministral 3 3B**):

1. **Promoted Verifier Posture Mandatory:** Both soaks run with `NCM_BWRAP_VERIFY=1` and `NCM_BENCHMARK_MODE=0` (`benchmark_mode=false`, `bwrap_verify_enabled=true` verified from `GET /v1/ncm/serving-profile`, failing fast at startup if posture differs). Controller GGUF SHA-256 and effective context/token flags are recorded in the receipt.
2. **Host RSS Remediation (No Limit Relaxation):** `hf_backbone_utils.py` uses streaming non-`mmap` safetensors loading on Windows (`_NoMmapSafeOpen`) plus staggered API-first startup (`api_start` → `controller_start`) so Gemma's transient `from_pretrained` RSS drops from `9.66 GiB` to `~5.28 GiB` (settling to `~0.92 GiB` steady-state) while keeping the untouched pinned weights bit-for-bit identical.
3. **Deterministic Reload Isolation + Separate Default-Sampling Workload:** Fixed, publicly verified `T=0.0` checks (`2 regex_parsing` + `2 data`, `4/4` required on both sides of `POST /v1/ncm/reload`) isolate reload integrity from stochastic `T=0.35` sampling variance; the 16-turn default-sampling routed workload and the `W2-RX-001` regression probe are reported separately.
4. **Full Telemetry & Strict Gate Enforcement:** Retain full timestamped `telemetry_samples`, report `achieved_mean_interval_s`, `achieved_max_interval_s`, `invalid_vram_samples`, `invalid_rss_samples`, per-phase/per-process RSS peaks, and actual controller `prompt_tokens` for long-context turns. Gates strictly enforce complete turn counts (`16/16`), valid memory telemetry, and `selected_candidate == "incumbent"` on the recovery turn.

---

## 6. Soak Protocol Amendment (`v1.2` — Authorized by `sol-backbone-soak-remediation-review.md`)

All frozen memory (`< 14.5 GiB` VRAM, `< 8.0 GiB` combined RSS), latency (`p50 ≤ 30.0 s`, `p95 ≤ 60.0 s`), promoted verifier posture (`NCM_BWRAP_VERIFY=1`, `NCM_BENCHMARK_MODE=0`), and `4/4` pre- and post-reload deterministic integrity requirements remain **unchanged**.

1. **Frozen Replacement Deterministic Regex Fixture (`W2-RX-004`):** Independently selected and frozen by **GLM 5.3 Flash (`ncm-qaqc`, `zai-glm-5-3-flash`, session `45546dd8-584b-0f1e-74df-c83548e13534`)** from `public_eval_regex_parsing.jsonl` (SHA-256 `25f41b839c7f603e85475bd7430daa8e5bf2d6162e5ba090398294a46ee8c168`) after `T=0.0` preverification on Gemma (`W2-RX-004` `find_ipv4`, paired with `SOAK-RX-03`, `SOAK-DA-01`, and `SOAK-DA-02`).
2. **Retention of `SOAK-RX-01`:** `SOAK-RX-01` (`extract_ints`) remains unchanged in the 16-turn default-sampling routed workload AND is additionally recorded as a separate greedy `T=0.0` capability regression probe (`capability_regression_soak_rx_01_t0`).
3. **Streaming Loader Serving Hardening:** `_NoMmapSafeOpen` in `hf_backbone_utils.py` now fails closed (`EOFError`) on truncated tensor reads and serializes the Windows `safe_open` patch under `_STREAMING_LOAD_LOCK`.
