import ast
import contextlib
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import torch
import torch.nn.functional as F

from .loader import ExpertSpec, LatentPoolSpec, NCMModelRegistry
from .power_systems import route_for_package
from .verifiers import (
    VerificationResult,
    check_python_ast_safety,
    run_domain_verifier,
    verify_python_candidates_batch,
)


class WindowExceededError(ValueError):
    """Raised when the conditioning prompt exceeds the NCM specialist's fixed sequence window."""


@dataclass
class HFTextCondition:
    prompt_text: str
    prefix_text: str
    suffix_text: str = ""
    num_candidates: int = 1
    is_infill: bool = False


@dataclass
class GenerationResponse:
    code: str
    ast_valid: bool
    tests_passed: bool
    error: Optional[str]
    entropy_score: float
    branched_to: Optional[str]
    latency_ms: float
    candidate_index: int
    pool_id: str = "default"
    executed_expert: Optional[str] = None
    generation_stats: Optional[Dict[str, Any]] = None


class NCMInferenceEngine:
    """
    Multi-Pool Parallel K-Step NCM Inference Engine:
    - Looks up each expert's paired Stage 1 VQ-VAE and tokenizer pool dynamically.
    - Hard-clamps unmasked conditioning tokens (100% signature immutability).
    - Performs entropy-triggered CrossDomainNCMRouter infilling within the same latent pool.
    - Selects the first candidate passing domain sandbox verification (Best-of-N).
    """

    def __init__(self, registry: NCMModelRegistry):
        self.registry = registry
        self._coarse_latent_records: List[Dict[str, Any]] = []
        self._last_hf_coarse_features: List[Dict[str, Any]] = []
        self._last_hf_generation_stats: List[Dict[str, Any]] = []

    def drain_coarse_latent_telemetry(self) -> List[Dict[str, Any]]:
        """Return and clear captured coarse-latent trajectory records."""
        out = list(self._coarse_latent_records)
        self._coarse_latent_records.clear()
        return out

    @staticmethod
    def route_expert(prompt: str, available_experts: Optional[Set[str]] = None) -> str:
        """Deterministic classifier routing arbitrary prompts across all active specialists."""
        text = prompt or ""
        low = text.lower()

        def _pick(cand: str, fallback: str = "core") -> str:
            if available_experts is None:
                return cand
            if cand in available_experts:
                return cand
            if fallback in available_experts:
                return fallback
            return next(iter(available_experts))

        if available_experts is None or "task_planner_router" in available_experts:
            if re.search(r"(?:^|\n)\s*#\s*(?:Plan DAG|Task Plan)\s*:", text, re.IGNORECASE):
                return _pick("task_planner_router")
        if available_experts is None or "code_review_critique" in available_experts:
            if re.search(r"(?:^|\n)\s*#\s*Code Review\s*:", text, re.IGNORECASE):
                return _pick("code_review_critique")
        if available_experts is None or "git_workflow_ops" in available_experts:
            if re.search(r"(?:^|\n)\s*#\s*Git\s*:", text, re.IGNORECASE):
                return _pick("git_workflow_ops")
        if available_experts is None or "shell_cli_ops" in available_experts:
            if (
                re.search(r"(?:^|\n)\s*#\s*(?:PowerShell|Bash|Command|Shell)\s*:", text, re.IGNORECASE)
                or "#!/usr/bin/env bash" in low
                or "#!/bin/bash" in low
                or "get-childitem" in low
            ):
                return _pick("shell_cli_ops")
        if available_experts is None or "devops_config_yaml" in available_experts:
            if (
                re.search(r"(?:^|\n)\s*#\s*(?:YAML|Dockerfile|Compose|Workflow|Config)\s*:", text, re.IGNORECASE)
                or (re.match(r"^\s*FROM\s+\S+", text) and not re.match(r"^\s*from\s+\S+\s+import\b", text, re.IGNORECASE))
                or "docker-compose" in low
                or "github actions" in low
            ):
                return _pick("devops_config_yaml")
        if available_experts is None or "typescript_strict" in available_experts:
            if (
                re.search(r"(?:^|\n)\s*(?://|#)\s*TypeScript\s*:", text, re.IGNORECASE)
                or re.search(r"\b(?:interface|type)\s+[A-Z]\w*", text)
                or re.search(
                    r"(?:export\s+)?(?:async\s+)?function\s+\w+\s*\([^)]*:\s*(?:string|number|boolean|void|unknown|never|Record|Array|Promise|Set|Map|readonly|[A-Z]\w*|\w+\[\])",
                    text,
                )
            ):
                return _pick("typescript_strict")
        if re.search(r"^\s*(?:<!--[\s\S]*?-->\s*)?<[a-z][a-z0-9-]*(?:\s+[^>]*)?>", text, re.IGNORECASE):
            return _pick("web_ui")
        if re.search(r"\bpublic\s+static\b|\bsystem\.out\b|\bint\[\]", text):
            return _pick("java_core")
        if re.search(r"^\s*function\s+(?:(?:\[[^\]]+\]|[a-z_]\w*)\s*=\s*)?[a-z_]\w*\s*\(", text, re.MULTILINE) and not re.search(r"\)\s*(?::[^{]+)?\{", text) and (
            "\n%" in text or re.search(r"\bend\b", low) or "matlab" in low
        ):
            return _pick("matlab_sim")
        if re.search(r"\bfunc\s+[a-z_]\w*\s*\(.*\)\s*->", text) or any(
            k in text for k in ("Vector2", "Vector3", "CharacterBody", "Node2D", "SceneTreeTween", "create_tween")
        ):
            return _pick("godot_4_7")
        if re.search(r"(?:^|\n)\s*(?:/\*\*.*\*/\s*)?(?:export\s+)?(?:async\s+)?function\s+\w+\s*\([^)]*\)\s*\{", text) or (
            "=>" in text and ("const " in low or "let " in low or "document." in low)
        ):
            return _pick("web_js")
        if "-- sqlite" in low or ("create table" in low and ("select" in low or "query:" in low)) or re.search(r"(?:^|\n)\s*--\s*sql", low):
            return _pick("sql_analytics")
        package_route = route_for_package(text, available_experts)
        if package_route is not None:
            return package_route
        if any(
            k in low
            for k in (
                "pandas",
                "dataframe",
                "pd.",
                "series",
                "groupby",
                "rolling",
                "rows: list[dict]",
                "records: list[dict]",
                "by_column",
                "column_name",
            )
        ):
            return _pick("data")
        if any(k in low for k in ("numpy", "scipy", "sympy", "np.", "linalg", "trapezoidal", "polynomial", "matrix_trace")):
            return _pick("scimath")
        if any(k in low for k in ("per-unit", "per_unit", "y-bus", "ybus", "pandapower", "pypsa", "mva", "mvar", "three-phase", "power_factor", "impedance_to_per_unit")):
            return _pick("grid")
        if available_experts is None or "bugfix_diff_patch" in available_experts:
            if (
                re.search(r"(?:^|\n)\s*#\s*(?:Bugfix|Traceback)\s*:", text, re.IGNORECASE)
                or "fix the bug" in low
            ):
                return _pick("bugfix_diff_patch")
        if available_experts is None or "security_sast_hardening" in available_experts:
            if (
                re.search(r"(?:^|\n)\s*#\s*(?:Security|SAST)\s*:", text, re.IGNORECASE)
                or "sql injection" in low
                or "path traversal" in low
                or "sanitize_path" in low
            ):
                return _pick("security_sast_hardening")
        if available_experts is None or "fastapi_backend" in available_experts:
            if (
                re.search(r"(?:^|\n)\s*#\s*FastAPI\s*:", text, re.IGNORECASE)
                or "from fastapi import" in low
                or "fastapi(" in low
                or re.search(r"@(?:app|router)\.(?:get|post|put|delete|patch)\b", low)
            ):
                return _pick("fastapi_backend")
        if available_experts is None or "api_schema_contracts" in available_experts:
            if (
                re.search(r"(?:^|\n)\s*#\s*API Schema\s*:", text, re.IGNORECASE)
                or re.search(r"class\s+\w+\s*\(\s*BaseModel\s*\)", text)
                or "pydantic" in low
            ):
                return _pick("api_schema_contracts")
        if available_experts is None or "structured_data_extract" in available_experts:
            if (
                re.search(r"(?:^|\n)\s*#\s*(?:Extract|Structured Extract)\s*:", text, re.IGNORECASE)
                or "xml.etree" in low
                or "csv.dictreader" in low
            ):
                return _pick("structured_data_extract")
        if available_experts is None or "regex_parsing" in available_experts:
            if re.search(r"(?:^|\n)\s*#\s*Regex\s*:", text, re.IGNORECASE):
                return _pick("regex_parsing")
        if re.search(r"(?:^|\n)\s*def\s+solve\s*\(\s*\)", text):
            return _pick("math_pot")
        if available_experts is None or "unit_test_synth" in available_experts:
            if (
                re.search(r"(?:^|\n)\s*#\s*(?:Pytest|UnitTests)\s*:", text, re.IGNORECASE)
                or re.search(r"(?:^|\n)\s*def\s+test_\w+\s*\(", text)
            ):
                return _pick("unit_test_synth")
        if any(
            k in low
            for k in (
                "knapsack",
                "dijkstra",
                "topological",
                "edit_distance",
                "edit distance",
                "longest_increasing",
                "subsequence",
                "sliding_window",
                "sliding window",
                "dynamic programming",
                "dynamic_programming",
                "backtrack",
                "binary_search",
                "segment_tree",
                "fenwick",
                "union_find",
                "shortest_path",
                "memoiz",
            )
        ):
            return _pick("algo_competitive")
        if re.search(r"(?:^|\n)\s*(?:async\s+def|def|class|import|from)\s+\w+", text):
            return _pick("core")
        if any(k in low for k in ("question:", "premise 1:", "reasoning:", "answer:", "evaluate `")) or re.search(r"\b[A-D]\.\s+", text):
            return _pick("logic_reasoner", fallback="core")
        return _pick("core")

    def resolve_expert_name(self, expert_name: str, prompt_text: str) -> str:
        if expert_name.strip().lower() in ("auto", "ncm-auto", "default"):
            return self.route_expert(prompt_text, set(self.registry.experts.keys()))
        return expert_name

    def pack_header_condition(
        self, expert_name: str, header: str, num_candidates: int = 1
    ) -> Union[torch.Tensor, HFTextCondition]:
        resolved_name = self.resolve_expert_name(expert_name, header)
        expert = self.registry.get_expert(resolved_name)
        pool = self.registry.get_pool_for_expert(resolved_name)
        seq_len = pool.vq_config.seq_len
        if expert.verifier_type.lower() in ("logic_qa", "logic_reasoner", "logic") and header.rstrip().endswith("Answer:"):
            header_norm = header.rstrip()
        else:
            header_norm = header.rstrip() + "\n"
        if pool.backend == "hf_lora":
            prompt_text = header_norm
            if (
                expert.verifier_type.lower() in ("task_planner_router", "task_planner")
                and not header_norm.lstrip().startswith("# Allowed NCM experts")
            ):
                from runtime.engine.verifiers import VALID_NCM_27_EXPERTS
                roster_csv = ", ".join(sorted(VALID_NCM_27_EXPERTS))
                preamble = (
                    f"# Allowed NCM experts (use ONLY exact names from this 27-expert roster): {roster_csv}\n"
                    "# Rules: Decompose the task below into every distinct engineering stage "
                    "(typically 2-4 ordered steps, never collapse multiple stages into 1 step). "
                    "Assign each stage its matching canonical expert, link upstream stages via depends_on, "
                    'and output a single valid JSON object {"steps": [{"id": "s1", "expert": "<canonical_expert>", '
                    '"depends_on": [], "subtask": "<action>"}, ...]}.\n'
                )
                candidate_prompt = preamble + header_norm
                if len(pool.hf_tokenizer.encode(candidate_prompt, add_special_tokens=False)) <= max(64, seq_len - 32):
                    prompt_text = candidate_prompt
            tok_len = len(pool.hf_tokenizer.encode(prompt_text, add_special_tokens=False))
            max_hdr = max(64, seq_len - 32)
            if tok_len > max_hdr:
                raise WindowExceededError(
                    f"Header length ({tok_len} tokens) exceeds max conditioning budget ({max_hdr})."
                )
            return HFTextCondition(
                prompt_text=prompt_text,
                prefix_text=header_norm,
                num_candidates=num_candidates,
                is_infill=False,
            )

        max_header_tokens = seq_len - 24
        header_ids = pool.tokenizer.encode(header_norm).ids

        if len(header_ids) > max_header_tokens:
            raise WindowExceededError(
                f"Header length ({len(header_ids)} tokens) exceeds max conditioning budget "
                f"({max_header_tokens} tokens for seq_len={seq_len}). Split into smaller functions."
            )

        cond = torch.zeros((num_candidates, seq_len), dtype=torch.long, device=self.registry.device)
        if header_ids:
            cond[:, : len(header_ids)] = torch.tensor(header_ids, dtype=torch.long, device=self.registry.device)
        return cond

    def pack_infill_condition(
        self,
        expert_name: str,
        prefix_code: str,
        suffix_code: str,
        num_candidates: int = 1,
        min_gap_tokens: int = 16,
    ) -> Union[torch.Tensor, HFTextCondition]:
        resolved_name = self.resolve_expert_name(expert_name, prefix_code)
        pool = self.registry.get_pool_for_expert(resolved_name)
        seq_len = pool.vq_config.seq_len
        if pool.backend == "hf_lora":
            fim_prompt = f"<|fim_prefix|>{prefix_code}<|fim_suffix|>{suffix_code}<|fim_middle|>"
            return HFTextCondition(
                prompt_text=fim_prompt,
                prefix_text=prefix_code,
                suffix_text=suffix_code,
                num_candidates=num_candidates,
                is_infill=True,
            )

        prefix_ids = pool.tokenizer.encode(prefix_code).ids
        suffix_ids = pool.tokenizer.encode(suffix_code).ids

        if len(prefix_ids) + len(suffix_ids) + min_gap_tokens > seq_len:
            raise WindowExceededError(
                f"Prefix ({len(prefix_ids)}) + Suffix ({len(suffix_ids)}) leaves fewer than "
                f"{min_gap_tokens} infill tokens in seq_len={seq_len}."
            )

        cond = torch.zeros((num_candidates, seq_len), dtype=torch.long, device=self.registry.device)
        if prefix_ids:
            cond[:, : len(prefix_ids)] = torch.tensor(prefix_ids, dtype=torch.long, device=self.registry.device)
        if suffix_ids:
            cond[:, seq_len - len(suffix_ids) :] = torch.tensor(
                suffix_ids, dtype=torch.long, device=self.registry.device
            )
        return cond

    @staticmethod
    def _compute_entropy(logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        log_probs = F.log_softmax(logits, dim=-1)
        return -torch.sum(probs * log_probs, dim=-1)

    @torch.inference_mode()
    def _run_parallel_k_steps(
        self,
        expert: ExpertSpec,
        pool: LatentPoolSpec,
        cond_tokens: torch.Tensor,
        temperature: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        vq = pool.vq_model
        gen = expert.model
        B, L = cond_tokens.shape
        cond_memory = gen.encode_condition(cond_tokens)
        z_hat = torch.zeros((B, L, gen.cfg.dim), device=cond_tokens.device)
        final_entropy = torch.zeros((B, L), device=cond_tokens.device)

        with pool.lock:
            # Skip 8-scale NCM planner forward pass if learned plan_gate is inactive (< 1e-2) to save ~100ms
            plan_active = abs(float(gen.plan_gate.item())) >= 1e-2 if hasattr(gen, "plan_gate") else True
            if plan_active:
                plan_temp = min(0.20, temperature * 0.35) if temperature > 1e-5 else 0.0
                top_k = min(8, gen.cfg.codebook_size)

                for k, l_k in enumerate(gen.cfg.scales):
                    logits = gen.forward_level(z_hat, cond_tokens, k, vq, cond_memory=cond_memory)
                    if plan_temp <= 1e-5:
                        r_k = torch.argmax(logits, dim=-1)
                    else:
                        top_vals, top_idx = torch.topk(logits, top_k, dim=-1)
                        probs = F.softmax(top_vals / plan_temp, dim=-1)
                        sampled_local = torch.multinomial(probs.reshape(-1, top_k), 1).view(B, l_k)
                        r_k = top_idx.gather(-1, sampled_local.unsqueeze(-1)).squeeze(-1)
                        if B > 1:
                            r_k[0] = torch.argmax(logits[0], dim=-1)

                    e_k = F.embedding(r_k, vq.codebooks[k].weight)
                    z_hat = z_hat + vq.upsample(e_k, k)

                    if k == len(gen.cfg.scales) - 1:
                        final_entropy = self._compute_entropy(logits)

            tokens = gen.generate_causal_tokens(
                cond_tokens,
                z_hat,
                cond_memory,
                temperature=temperature,
            top_p=0.90,
            greedy_first_row=(B > 1),
        )
        return tokens, final_entropy

    @staticmethod
    def _decode_token_row(pool: LatentPoolSpec, token_ids: List[int], min_eos_idx: int = 0) -> str:
        mask_id, pad_id, eos_id = 0, 1, 2
        if min_eos_idx < len(token_ids) and eos_id in token_ids[min_eos_idx:]:
            cut = token_ids.index(eos_id, min_eos_idx)
            token_ids = token_ids[:cut]
        clean_ids = [tid for tid in token_ids if tid not in (mask_id, pad_id, eos_id)]
        return pool.tokenizer.decode(clean_ids)

    @staticmethod
    def _scan_code_boundary(verifier_type: str, prefix: str, completion: str) -> tuple[str, bool]:
        """Scans completion against prefix to extract a single unit and report boundary completeness."""
        vtype = verifier_type.lower()
        comp = completion.replace("\r\n", "\n")

        if vtype in (
            "python_ast_exec",
            "python",
            "core",
            "data",
            "scimath",
            "grid",
            "gdscript_static_headless",
            "godot_4_7",
            "gdscript",
            "bugfix_diff_patch",
            "python_patch_exec",
            "api_schema_contracts",
            "api_schema",
            "security_sast_hardening",
            "security_sast",
            "structured_data_extract",
            "structured_extract",
            "unit_test_synth",
            "pytest_synth",
            "unit_tests",
            "regex_parsing",
            "regex",
        ):
            kept: List[str] = []
            in_triple: Optional[str] = None
            bracket_depth = 0
            hit_boundary = False
            allow_edge_asserts = prefix.rstrip().endswith("# Edge-case assertions:")
            for line in comp.splitlines():
                stripped_line = line.strip()
                if (
                    kept
                    and in_triple is None
                    and bracket_depth == 0
                    and stripped_line
                    and not line.startswith((" ", "\t"))
                    and not (allow_edge_asserts and stripped_line.startswith("assert "))
                ):
                    hit_boundary = True
                    break
                kept.append(line)
                i = 0
                n = len(line)
                quote: Optional[str] = None
                escape = False
                while i < n:
                    ch = line[i]
                    if in_triple is not None:
                        if line.startswith(in_triple, i):
                            in_triple = None
                            i += 3
                            continue
                        if ch == "\\":
                            i += 2
                            continue
                        i += 1
                    elif quote is not None:
                        if escape:
                            escape = False
                        elif ch == "\\":
                            escape = True
                        elif ch == quote:
                            quote = None
                        i += 1
                    else:
                        if ch == "#":
                            break
                        if line.startswith('"""', i) or line.startswith("'''", i):
                            in_triple = line[i : i + 3]
                            i += 3
                            continue
                        if ch in ("'", '"'):
                            quote = ch
                        elif ch in "([{":
                            bracket_depth += 1
                        elif ch in ")]}":
                            bracket_depth = max(0, bracket_depth - 1)
                        i += 1
            return (prefix + "\n".join(kept)).rstrip(), hit_boundary

        if vtype in ("web_js", "javascript", "js", "java_core", "java", "typescript_strict", "typescript", "ts"):
            full = prefix + comp
            depth = 0
            found = False
            in_line_comment = False
            in_block_comment = False
            quote: Optional[str] = None
            escape = False
            allow_backtick = vtype in ("web_js", "javascript", "js", "typescript_strict", "typescript", "ts")
            i = 0
            n = len(full)
            while i < n:
                ch = full[i]
                if in_line_comment:
                    if ch == "\n":
                        in_line_comment = False
                elif in_block_comment:
                    if ch == "*" and i + 1 < n and full[i + 1] == "/":
                        in_block_comment = False
                        i += 1
                elif quote is not None:
                    if escape:
                        escape = False
                    elif ch == "\\":
                        escape = True
                    elif ch == quote:
                        quote = None
                else:
                    if ch == "/" and i + 1 < n:
                        nxt = full[i + 1]
                        if nxt == "/":
                            in_line_comment = True
                            i += 2
                            continue
                        if nxt == "*":
                            in_block_comment = True
                            i += 2
                            continue
                    if ch in ("'", '"') or (allow_backtick and ch == "`"):
                        quote = ch
                    elif ch == "{":
                        depth += 1
                        found = True
                    elif ch == "}":
                        depth -= 1
                        if found and depth <= 0 and i >= len(prefix):
                            return full[: i + 1].rstrip(), True
                i += 1
            return full.rstrip(), False

        if vtype in ("matlab_sim", "matlab", "octave"):
            full = prefix + comp
            open_re = re.compile(r"^\s*(function|if|for|while|switch|try|parfor)\b")
            end_re = re.compile(r"^\s*end\b")
            depth = 0
            found = False
            out_lines: List[str] = []
            for line in full.splitlines():
                out_lines.append(line)
                # Strip % comments only outside '...' and "..." literals
                q: Optional[str] = None
                code_chars: List[str] = []
                for ch in line:
                    if q is not None:
                        code_chars.append(ch)
                        if ch == q:
                            q = None
                    else:
                        if ch == "%":
                            break
                        if ch in ("'", '"'):
                            q = ch
                        code_chars.append(ch)
                code_only = "".join(code_chars).strip()
                if open_re.match(code_only):
                    depth += 1
                    found = True
                elif end_re.match(code_only):
                    depth -= 1
                    if found and depth <= 0:
                        return "\n".join(out_lines).rstrip(), True
            return "\n".join(out_lines).rstrip(), False

        if vtype == "web_ui":
            # Stop after balanced closing tag matching the root HTML element (ignores nested tags/comments)
            full = prefix + comp
            cleaned_prefix = re.sub(r"<!--.*?-->", lambda m: " " * len(m.group(0)), prefix, flags=re.DOTALL)
            root_m = re.search(r"<([a-zA-Z][a-zA-Z0-9-]*)\b", cleaned_prefix)
            if root_m:
                tag = root_m.group(1)
                cleaned_full = re.sub(r"<!--.*?-->", lambda m: " " * len(m.group(0)), full, flags=re.DOTALL)
                tag_re = re.compile(rf"<(/?){re.escape(tag)}(?=\s|>|/|$)([^>]*?)(/?)>", re.IGNORECASE | re.DOTALL)
                depth = 0
                found = False
                for m in tag_re.finditer(cleaned_full, pos=root_m.start()):
                    is_close = bool(m.group(1))
                    is_self_close = bool(m.group(3))
                    if is_close:
                        depth -= 1
                        if found and depth <= 0:
                            return full[: m.end()].rstrip(), True
                    elif not is_self_close:
                        depth += 1
                        found = True
            return full.rstrip(), False

        if vtype in ("logic_qa", "logic_reasoner", "logic"):
            lines = comp.splitlines()
            kept: List[str] = []
            # Only stop after 1 line when the prompt actually offers A./B. multiple-choice options;
            # open-ended GSM8K prompts ending in "Answer:" need multi-step reasoning through ####.
            is_direct_ans = prefix.rstrip().endswith("Answer:") and bool(
                re.search(r"(?:^|\n)A\.\s+", prefix) and re.search(r"(?:^|\n)B\.\s+", prefix)
            )
            has_trailing_nl = comp.endswith("\n")
            for idx, line in enumerate(lines):
                stripped_line = line.strip()
                if kept and re.match(r"^(Question|Premise\s+\d+)\s*:", stripped_line, re.IGNORECASE):
                    return (prefix + "\n".join(kept)).rstrip(), True
                kept.append(line)
                line_finished = idx < len(lines) - 1 or has_trailing_nl
                if is_direct_ans and stripped_line and line_finished:
                    return (prefix + "\n".join(kept)).rstrip(), True
                if "####" in stripped_line and re.search(r"####\s*[^\n]+", stripped_line) and line_finished:
                    return (prefix + "\n".join(kept)).rstrip(), True
            return (prefix + "\n".join(kept)).rstrip(), False

        if vtype in ("sql_sqlite", "sql_analytics", "sql"):
            full = prefix + comp
            start_pos = len(prefix)
            i = start_pos
            n = len(full)
            quote: Optional[str] = None
            in_line_comment = False
            in_block_comment = False
            saw_select = bool(re.search(r"\b(?:with|select)\b", comp, re.IGNORECASE))
            while i < n:
                ch = full[i]
                if in_line_comment:
                    if ch == "\n":
                        in_line_comment = False
                elif in_block_comment:
                    if ch == "*" and i + 1 < n and full[i + 1] == "/":
                        in_block_comment = False
                        i += 1
                elif quote is not None:
                    if ch == quote:
                        if i + 1 < n and full[i + 1] == quote:
                            i += 1
                        else:
                            quote = None
                else:
                    if ch == "-" and i + 1 < n and full[i + 1] == "-":
                        in_line_comment = True
                        i += 1
                    elif ch == "/" and i + 1 < n and full[i + 1] == "*":
                        in_block_comment = True
                        i += 1
                    elif ch in ("'", '"'):
                        quote = ch
                    elif ch == ";" and saw_select:
                        return full[: i + 1].rstrip(), True
                i += 1
            return full.rstrip(), False

        if vtype in ("fastapi_backend", "fastapi"):
            for marker in ("\n# END", "\nif __name__", "\nprint(", "\nassert "):
                idx = comp.find(marker)
                if idx >= 0:
                    return (prefix + comp[:idx]).rstrip(), True
            return (prefix + comp).rstrip(), False

        if vtype in ("task_planner_router", "task_planner", "code_review_critique", "code_review"):
            full = prefix + comp
            depth = 0
            found = False
            in_str = False
            esc = False
            for idx in range(len(prefix), len(full)):
                ch = full[idx]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch == "{":
                        depth += 1
                        found = True
                    elif ch == "}":
                        depth -= 1
                        if found and depth <= 0:
                            return full[: idx + 1].rstrip(), True
            return full.rstrip(), False

        if vtype in ("shell_cli_ops", "shell_cli", "devops_config_yaml", "devops_config", "git_workflow_ops", "git_ops", "git"):
            stripped_comp = comp.lstrip("\n")
            if "# END" in stripped_comp:
                cut = stripped_comp.find("# END")
                return (prefix + stripped_comp[:cut]).rstrip(), True
            if "\n\n" in stripped_comp:
                cut = stripped_comp.find("\n\n")
                head = stripped_comp[:cut].rstrip()
                if head:
                    return (prefix + head).rstrip(), True
            return (prefix + comp).rstrip(), False

        return (prefix + comp).rstrip(), False

    @staticmethod
    def _trim_hf_completion(verifier_type: str, prefix: str, completion: str) -> str:
        """Trims trailing unrelated top-level definitions/examples from a single-function completion."""
        trimmed, _ = NCMInferenceEngine._scan_code_boundary(verifier_type, prefix, completion)
        return trimmed

    @staticmethod
    def _extract_doctest_asserts(prefix_text: str) -> List[str]:
        """Extracts AST-validated smoke assertions from `>>>` doctests and `fn(...) == / -> expected` examples."""
        lines = prefix_text.splitlines()
        out: List[str] = []
        seen: Set[str] = set()

        def _try_add(call_expr: str, expected_expr: str) -> None:
            cand = f"assert ({call_expr}) == ({expected_expr})"
            if cand in seen:
                return
            ok_ast, _ = check_python_ast_safety(cand)
            if not ok_ast:
                return
            seen.add(cand)
            out.append(cand)

        fn_m = re.search(r"(?:^|\n)\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(", prefix_text)
        fn_name = fn_m.group(1) if fn_m else None

        # 0. Explicit AST-safe assert lines embedded inside docstring examples (e.g., EvalPlus MBPP+)
        for ln in lines:
            if len(out) >= 4:
                break
            m_asrt = re.match(r"^\s*(assert\s+.+?)(?:\s*#.*)?$", ln)
            if not m_asrt:
                continue
            cand = m_asrt.group(1).strip()
            if fn_name and not re.search(rf"\b{re.escape(fn_name)}\s*\(", cand):
                continue
            if cand in seen:
                continue
            ok_ast, _ = check_python_ast_safety(cand)
            if ok_ast:
                seen.add(cand)
                out.append(cand)

        # 1. Single-line and multi-line >>> doctests
        i = 0
        while i < len(lines):
            m = re.match(r"^\s*>>>\s*(.+)$", lines[i])
            if not m:
                i += 1
                continue
            call_parts = [m.group(1).strip()]
            j = i + 1
            while j < len(lines):
                cm = re.match(r"^\s*\.\.\.\s*(.*)$", lines[j])
                if not cm:
                    break
                call_parts.append(cm.group(1).rstrip())
                j += 1
            call_expr = "\n".join(call_parts).strip() if len(call_parts) > 1 else call_parts[0]
            if j < len(lines):
                exp_line = lines[j].strip()
                if (
                    exp_line
                    and not exp_line.startswith((">>>", "...", '"""', "'''", "Traceback"))
                    and call_expr
                    and not call_expr.startswith(("import ", "from "))
                ):
                    _try_add(call_expr, exp_line)
            i = j

        # 2. Inline docstring examples: fn(args) == expected | fn(args) -> expected | fn(args) => expected
        if fn_m and len(out) < 4:
            assert fn_name is not None
            fn_re = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
            doc_m = re.search(r'(?:"""|\'\'\')([\s\S]*?)(?:"""|\'\'\')', prefix_text)
            search_blob = doc_m.group(1) if doc_m else prefix_text[fn_m.end() :]
            for ln in search_blob.splitlines():
                if len(out) >= 4:
                    break
                if ">>>" in ln or ln.strip().startswith("assert "):
                    continue
                for m_call in fn_re.finditer(ln):
                    # Scan balanced parentheses starting at '('
                    pos = m_call.end() - 1
                    depth = 0
                    quote_ch: Optional[str] = None
                    esc = False
                    end_pos = -1
                    while pos < len(ln):
                        ch = ln[pos]
                        if quote_ch is not None:
                            if esc:
                                esc = False
                            elif ch == "\\":
                                esc = True
                            elif ch == quote_ch:
                                quote_ch = None
                        else:
                            if ch in ("'", '"'):
                                quote_ch = ch
                            elif ch == "(":
                                depth += 1
                            elif ch == ")":
                                depth -= 1
                                if depth == 0:
                                    end_pos = pos + 1
                                    break
                        pos += 1
                    if end_pos == -1:
                        continue
                    call_expr = ln[m_call.start() : end_pos].strip()
                    tail = ln[end_pos:].strip()
                    op_m = re.match(r"^(?:==|->|=>|➞)\s*(.+)$", tail)
                    if not op_m:
                        continue
                    exp_raw = op_m.group(1).strip()
                    # Strip trailing prose note separated by whitespace (e.g. "False # comment" or "True (explanation)")
                    exp_raw = re.split(r"\s+#|\s+//|\s+because\b|\s+since\b", exp_raw, maxsplit=1)[0].strip()
                    if exp_raw:
                        _try_add(call_expr, exp_raw)

        return out[:4]

    @staticmethod
    def _get_eos_token_ids(tokenizer) -> Union[int, List[int], None]:
        ids: List[int] = []
        for tok_name in ("<|endoftext|>", "<|file_sep|>", "<|fim_pad|>"):
            tid = tokenizer.convert_tokens_to_ids(tok_name)
            if isinstance(tid, int) and tid >= 0 and tid not in ids:
                ids.append(tid)
        if isinstance(tokenizer.eos_token_id, int) and tokenizer.eos_token_id >= 0 and tokenizer.eos_token_id not in ids:
            ids.insert(0, tokenizer.eos_token_id)
        if not ids:
            return tokenizer.eos_token_id
        return ids if len(ids) > 1 else ids[0]

    @staticmethod
    def _score_mcq_letters(hf_model, hf_tok, prompt_text: str, present_labels: List[str], device: str) -> List[Tuple[float, str]]:
        """Scores A..D option letters using ChatML framing on Instruct backbones with base-model logits."""
        if getattr(hf_tok, "chat_template", None):
            mc_text = hf_tok.apply_chat_template(
                [
                    {
                        "role": "system",
                        "content": "Answer the multiple-choice question with only the single correct option letter (A, B, C, or D).",
                    },
                    {"role": "user", "content": prompt_text},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            mc_text = prompt_text
        mc_inputs = hf_tok(mc_text, return_tensors="pt", add_special_tokens=False).to(device)
        base_ctx = hf_model.disable_adapter() if hasattr(hf_model, "disable_adapter") else contextlib.nullcontext()
        with base_ctx:
            next_logits = hf_model(**mc_inputs).logits[0, -1]
        scored: List[Tuple[float, str]] = []
        for lbl in present_labels:
            candidate_tids = (
                hf_tok.encode(lbl, add_special_tokens=False)[-1],
                hf_tok.encode(f" {lbl}", add_special_tokens=False)[-1],
            )
            best_logit = max(float(next_logits[tid].item()) for tid in candidate_tids)
            scored.append((best_logit, lbl))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return scored

    @staticmethod
    def _trim_infill_suffix_overlap(comp: str, suffix_text: str, prefix_text: str = "") -> str:
        """Removes FIM stop tokens & trailing infill lines duplicating suffix opening while preserving inline & line joins."""
        if not comp:
            return comp
        for stop_tok in ("<|file_sep|>", "<|fim_pad|>", "<|endoftext|>", "<|im_end|>", "<|repo_name|>"):
            pos = comp.find(stop_tok)
            if pos != -1:
                comp = comp[:pos]
        if not comp:
            return comp
        first_suf = next((ln.strip() for ln in (suffix_text or "").splitlines() if ln.strip()), "")
        lines = comp.splitlines(keepends=True)
        trimmed_overlap = False
        if first_suf:
            idx = len(lines) - 1
            while idx >= 0 and not lines[idx].strip():
                idx -= 1
            if idx >= 0 and lines[idx].strip() == first_suf:
                lines = lines[:idx]
                trimmed_overlap = True
        cleaned = "".join(lines)
        if (
            cleaned
            and suffix_text
            and not suffix_text.startswith(("\n", "\r"))
            and not cleaned.endswith(("\n", "\r"))
        ):
            # Preserve inline joins when `prefix + cleaned + suffix` already parses cleanly;
            # only insert `\n` when the raw join is a SyntaxError and inserting `\n` fixes it
            # (or when overlap trimming removed a trailing newline from a line-aligned fill).
            def _parses(src: str) -> bool:
                try:
                    ast.parse(src)
                    return True
                except SyntaxError:
                    return False

            def _ends_with_comment(src: str) -> bool:
                import io
                import tokenize
                last_tok_type = None
                try:
                    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
                        if tok.type not in (tokenize.ENDMARKER, tokenize.NL, tokenize.NEWLINE, tokenize.DEDENT):
                            last_tok_type = tok.type
                except (tokenize.TokenError, IndentationError, SyntaxError):
                    return False
                return last_tok_type == tokenize.COMMENT

            direct_join = prefix_text + cleaned + suffix_text
            newline_join = prefix_text + cleaned + "\n" + suffix_text
            if _ends_with_comment(prefix_text + cleaned) and _parses(newline_join):
                cleaned += "\n"
            elif not _parses(direct_join) and _parses(newline_join):
                cleaned += "\n"
            elif trimmed_overlap and (not prefix_text or prefix_text.endswith(("\n", "\r"))) and not _parses(direct_join):
                cleaned += "\n"
        return cleaned

    @staticmethod
    def _get_boundary_token_ids(tokenizer) -> Set[int]:
        cached = getattr(tokenizer, "_ncm_boundary_ids", None)
        if cached is not None:
            return cached
        bids: Set[int] = set()
        try:
            vocab = tokenizer.get_vocab()
            for tok_str, tid in vocab.items():
                if any(ch in tok_str for ch in ("\n", "\r", "Ċ", "}", ">", "#", ";")):
                    bids.add(int(tid))
                elif "end" in tok_str.lower():
                    bids.add(int(tid))
        except Exception:
            pass
        try:
            setattr(tokenizer, "_ncm_boundary_ids", bids)
        except Exception:
            pass
        return bids

    @staticmethod
    def _make_boundary_stopper(verifier_type: str, prefix_text: str, prompt_len: int, tokenizer):
        from transformers import StoppingCriteria, StoppingCriteriaList

        is_logic = verifier_type.lower() in ("logic_qa", "logic_reasoner", "logic")
        boundary_ids = NCMInferenceEngine._get_boundary_token_ids(tokenizer)

        class _BoundaryStopper(StoppingCriteria):
            def __init__(self) -> None:
                self.step = 0

            def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
                self.step += 1
                min_step = 2 if is_logic else 6
                if self.step < min_step:
                    return False
                if boundary_ids and self.step % 8 != 0:
                    if not any(int(r[-1].item()) in boundary_ids for r in input_ids):
                        return False
                elif not boundary_ids and self.step % 4 != 0:
                    return False
                for row in input_ids:
                    comp = tokenizer.decode(row[prompt_len:], skip_special_tokens=True)
                    _, complete = NCMInferenceEngine._scan_code_boundary(verifier_type, prefix_text, comp)
                    if not complete:
                        return False
                return True

        return StoppingCriteriaList([_BoundaryStopper()])

    @staticmethod
    def _get_fast_tuner_layers(hf_model: Any) -> Optional[List[Any]]:
        """Caches PEFT BaseTunerLayer references once so eval-mode adapter switches avoid full-tree walks."""
        if hasattr(hf_model, "_ncm_fast_tuner_layers"):
            return getattr(hf_model, "_ncm_fast_tuner_layers")
        cached: Optional[List[Any]] = None
        try:
            from peft.tuners.tuners_utils import BaseTunerLayer
            try:
                from peft.utils.other import ModulesToSaveWrapper
            except ImportError:
                ModulesToSaveWrapper = ()  # type: ignore[assignment,misc]

            if hasattr(hf_model, "modules"):
                tuner_layers: List[Any] = []
                unsafe = False
                for mod in hf_model.modules():
                    if ModulesToSaveWrapper and isinstance(mod, ModulesToSaveWrapper):
                        unsafe = True
                        break
                    if isinstance(mod, BaseTunerLayer):
                        tuner_layers.append(mod)
                if not unsafe and tuner_layers:
                    cached = tuner_layers
        except Exception:
            cached = None
        try:
            setattr(hf_model, "_ncm_fast_tuner_layers", cached)
        except Exception:
            pass
        return cached

    @classmethod
    def _ensure_active_adapter(cls, hf_model: Any, adapter_name: Optional[str]) -> bool:
        """Switches PEFT active adapter in <0.1ms when in eval mode with unmerged BaseTunerLayers."""
        if adapter_name is None or not hasattr(hf_model, "set_adapter"):
            return False
        active_list = getattr(hf_model, "active_adapters", None)
        active_one = getattr(hf_model, "active_adapter", None)
        if isinstance(active_list, (list, tuple)) and list(active_list) == [adapter_name]:
            return False
        if active_list is None and active_one == adapter_name:
            return False

        peft_cfg = getattr(hf_model, "peft_config", None)
        is_eval = not bool(getattr(hf_model, "training", True))
        if (
            is_eval
            and isinstance(peft_cfg, dict)
            and adapter_name in peft_cfg
            and not bool(getattr(peft_cfg[adapter_name], "is_prompt_learning", False))
        ):
            tuner_layers = cls._get_fast_tuner_layers(hf_model)
            if tuner_layers and not any(bool(getattr(layer, "merged", False)) for layer in tuner_layers):
                target = [adapter_name]
                for layer in tuner_layers:
                    layer._active_adapter = target
                try:
                    hf_model.active_adapter = adapter_name
                except AttributeError:
                    pass
                base_m = getattr(hf_model, "base_model", None)
                if base_m is not None:
                    try:
                        base_m.active_adapter = adapter_name
                    except AttributeError:
                        pass
                return True

        try:
            hf_model.set_adapter(adapter_name, inference_mode=True)
        except TypeError:
            hf_model.set_adapter(adapter_name)
        return True

    @staticmethod
    def _extract_hf_step_coarse_features(
        scores: Any,
        batch_size: int,
        k_steps: int = 16,
    ) -> List[Dict[str, Any]]:
        """Extract compact `(k_steps, 4)` coarse trajectory features `[entropy, top1_logp, margin, step_frac]` + `[mean_H, max_H]`."""
        per_cand_steps: List[List[List[float]]] = [[] for _ in range(batch_size)]
        per_cand_ent: List[List[float]] = [[] for _ in range(batch_size)]
        n_steps = min(len(scores), k_steps)
        for t in range(n_steps):
            logits = scores[t].float()
            log_probs = F.log_softmax(logits, dim=-1)
            probs = torch.exp(log_probs)
            # Safe entropy under top_p/top_k -inf logit masking: avoid 0.0 * (-inf) = NaN
            safe_terms = torch.where(probs > 0.0, probs * log_probs, torch.zeros_like(probs))
            ent = -safe_terms.sum(dim=-1)
            top2_lp, _ = torch.topk(log_probs, k=min(2, log_probs.size(-1)), dim=-1)
            top2_lp = torch.clamp(top2_lp, min=-50.0, max=0.0)
            for b in range(min(batch_size, logits.size(0))):
                h_val = float(ent[b].item())
                lp1 = float(top2_lp[b, 0].item())
                lp2 = float(top2_lp[b, 1].item()) if top2_lp.size(-1) >= 2 else lp1
                per_cand_ent[b].append(h_val)
                per_cand_steps[b].append([h_val, lp1, lp1 - lp2, float(t + 1) / float(k_steps)])
        out: List[Dict[str, Any]] = []
        for b in range(batch_size):
            steps = per_cand_steps[b]
            while len(steps) < k_steps:
                steps.append([0.0, 0.0, 0.0, 0.0])
            ents = per_cand_ent[b] or [0.0]
            out.append({
                "z_coarse": steps[:k_steps],
                "level_entropy": [round(sum(ents) / len(ents), 6), round(max(ents), 6)],
            })
        return out

    @torch.inference_mode()
    def _generate_hf_lora_candidates(
        self,
        expert: ExpertSpec,
        pool: LatentPoolSpec,
        cond: HFTextCondition,
        temperature: float,
        num_candidates: Optional[int] = None,
        capture_coarse_latents: bool = False,
    ) -> List[str]:
        hf_model = pool.hf_model
        hf_tok = pool.hf_tokenizer
        B = cond.num_candidates if num_candidates is None else num_candidates
        if cond.is_infill:
            max_new = 64 if len(cond.suffix_text.splitlines()) <= 3 else 128
        elif getattr(expert, "max_new_tokens", None) is not None:
            max_new = max(16, min(1024, int(expert.max_new_tokens)))
        elif expert.verifier_type.lower() == "web_ui":
            max_new = 320
        else:
            max_new = 160

        add_bos = (
            (not cond.is_infill)
            and (getattr(hf_tok, "bos_token_id", None) is not None)
            and (hf_tok.bos_token_id != getattr(hf_tok, "eos_token_id", None))
        )
        inputs = hf_tok(cond.prompt_text, return_tensors="pt", add_special_tokens=False)
        if add_bos and (inputs["input_ids"].size(1) == 0 or int(inputs["input_ids"][0, 0].item()) != int(hf_tok.bos_token_id)):
            bos_t = torch.tensor([[int(hf_tok.bos_token_id)]], dtype=inputs["input_ids"].dtype)
            inputs["input_ids"] = torch.cat([bos_t, inputs["input_ids"]], dim=1)
            if "attention_mask" in inputs:
                ones = torch.ones((1, 1), dtype=inputs["attention_mask"].dtype)
                inputs["attention_mask"] = torch.cat([ones, inputs["attention_mask"]], dim=1)
        inputs = inputs.to(self.registry.device)
        prompt_len = inputs["input_ids"].size(1)

        with pool.lock:
            ctx = contextlib.nullcontext()
            if expert.adapter_name is not None and hasattr(hf_model, "set_adapter"):
                self._ensure_active_adapter(hf_model, expert.adapter_name)
            elif hasattr(hf_model, "disable_adapter"):
                ctx = hf_model.disable_adapter()

            # Multiple-choice A..D fast path: score present option letters using base model next-token logits
            if (
                not cond.is_infill
                and expert.verifier_type.lower() in ("logic_qa", "logic_reasoner", "logic")
                and cond.prefix_text.rstrip().endswith("Answer:")
                and re.search(r"(?:^|\n)A\.\s+", cond.prefix_text)
                and re.search(r"(?:^|\n)B\.\s+", cond.prefix_text)
            ):
                present_labels = [
                    lbl for lbl in ("A", "B", "C", "D") if re.search(rf"(?:^|\n){lbl}\.\s+", cond.prefix_text)
                ]
                if present_labels:
                    with ctx:
                        scored = self._score_mcq_letters(hf_model, hf_tok, cond.prefix_text, present_labels, self.registry.device)
                    return [cond.prefix_text + f" {lbl}" for _, lbl in scored[:B]]

            stopping = (
                None
                if cond.is_infill
                else self._make_boundary_stopper(expert.verifier_type, cond.prefix_text, prompt_len, hf_tok)
            )

            eos_ids = self._get_eos_token_ids(hf_tok)
            if isinstance(eos_ids, int):
                eos_id_set = {eos_ids}
            elif eos_ids:
                eos_id_set = {int(x) for x in eos_ids}
            else:
                eos_id_set = set()
            pad_id = getattr(hf_tok, "pad_token_id", None)
            captured_feats: List[Dict[str, Any]] = []
            gen_stats: List[Dict[str, Any]] = []

            def _record_row_stats(row_tensor: torch.Tensor) -> str:
                gen_slice = row_tensor[prompt_len:].tolist()
                # Strip trailing pad tokens (only if pad_id is distinct from eos_ids)
                trimmed = list(gen_slice)
                if pad_id is not None and pad_id not in eos_id_set:
                    while trimmed and trimmed[-1] == pad_id:
                        trimmed.pop()
                hit_eos = any(tid in eos_id_set for tid in trimmed)
                out_tok_count = len(trimmed)
                if hit_eos:
                    stop_reason = "eos"
                elif out_tok_count >= max_new:
                    stop_reason = "length_cap"
                else:
                    stop_reason = "boundary_stop"
                decoded = hf_tok.decode(row_tensor[prompt_len:], skip_special_tokens=True)
                gen_stats.append({
                    "prompt_tokens": int(prompt_len),
                    "output_tokens": int(out_tok_count),
                    "max_new_tokens": int(max_new),
                    "stop_reason": stop_reason,
                    "raw_chars": len(decoded),
                    "temperature": float(temperature),
                })
                return decoded

            with ctx:
                out_texts: List[str] = []
                if temperature <= 1e-5 or B == 1:
                    gen_kwargs = {
                        "max_new_tokens": max_new,
                        "pad_token_id": hf_tok.pad_token_id,
                        "eos_token_id": eos_ids,
                        "do_sample": temperature > 1e-5,
                        "use_cache": True,
                    }
                    if stopping is not None:
                        gen_kwargs["stopping_criteria"] = stopping
                    if temperature > 1e-5:
                        gen_kwargs.update({"temperature": temperature, "top_p": 0.90})
                    if capture_coarse_latents:
                        gen_kwargs.update({"return_dict_in_generate": True, "output_scores": True})
                        gen_out = hf_model.generate(**inputs, **gen_kwargs)
                        out_ids = gen_out.sequences
                        if getattr(gen_out, "scores", None):
                            captured_feats = self._extract_hf_step_coarse_features(gen_out.scores, int(out_ids.size(0)))
                    else:
                        out_ids = hf_model.generate(**inputs, **gen_kwargs)
                    for row in out_ids:
                        out_texts.append(_record_row_stats(row))
                else:
                    gen_kwargs = {
                        "max_new_tokens": max_new,
                        "do_sample": True,
                        "temperature": temperature,
                        "top_p": 0.90,
                        "num_return_sequences": B,
                        "pad_token_id": hf_tok.pad_token_id,
                        "eos_token_id": eos_ids,
                        "use_cache": True,
                    }
                    if stopping is not None:
                        gen_kwargs["stopping_criteria"] = stopping
                    if capture_coarse_latents:
                        gen_kwargs.update({"return_dict_in_generate": True, "output_scores": True})
                        gen_out = hf_model.generate(**inputs, **gen_kwargs)
                        s_ids = gen_out.sequences
                        if getattr(gen_out, "scores", None):
                            captured_feats = self._extract_hf_step_coarse_features(gen_out.scores, int(s_ids.size(0)))
                    else:
                        s_ids = hf_model.generate(**inputs, **gen_kwargs)
                    for row in s_ids:
                        out_texts.append(_record_row_stats(row))
            if capture_coarse_latents:
                self._last_hf_coarse_features = captured_feats
            self._last_hf_generation_stats = gen_stats

        candidates: List[str] = []
        for idx_c, comp in enumerate(out_texts):
            if cond.is_infill:
                cleaned_mid = self._trim_infill_suffix_overlap(comp, cond.suffix_text, cond.prefix_text)
                assembled = cond.prefix_text + cleaned_mid + cond.suffix_text
            else:
                assembled = self._trim_hf_completion(expert.verifier_type, cond.prefix_text, comp)
            if idx_c < len(self._last_hf_generation_stats):
                self._last_hf_generation_stats[idx_c]["assembled_chars"] = len(assembled)
                self._last_hf_generation_stats[idx_c]["assembly_empty"] = (
                    len(assembled.strip()) <= len(cond.prefix_text.strip())
                )
            candidates.append(assembled)
        return candidates

    def generate_candidates(
        self,
        expert_name: str,
        cond_tokens: Union[torch.Tensor, HFTextCondition],
        unit_tests: Optional[List[str]] = None,
        temperature: Optional[float] = None,
        enable_branching: bool = True,
        required_selectors: Optional[List[str]] = None,
        capture_coarse_latents: bool = False,
        run_id: Optional[str] = None,
    ) -> GenerationResponse:
        t0 = time.perf_counter()
        if isinstance(cond_tokens, HFTextCondition):
            resolved_name = self.resolve_expert_name(expert_name, cond_tokens.prompt_text)
        else:
            resolved_name = self.resolve_expert_name(expert_name, "")
        expert = self.registry.get_expert(resolved_name)
        pool = self.registry.get_pool_for_expert(resolved_name)
        temp = expert.default_temperature if temperature is None else temperature

        eff_tests = list(unit_tests) if unit_tests else []
        if (
            not eff_tests
            and isinstance(cond_tokens, HFTextCondition)
            and expert.verifier_type.lower() in ("python_ast_exec", "python", "core", "data", "scimath", "grid")
            and any(tok in cond_tokens.prefix_text for tok in (">>>", "==", "->", "=>", "➞", "assert "))
        ):
            eff_tests = self._extract_doctest_asserts(cond_tokens.prefix_text)

        def _verify_all(cands: List[str]) -> List[VerificationResult]:
            if expert.verifier_type.lower() in ("python_ast_exec", "python", "core", "data", "scimath", "grid"):
                return verify_python_candidates_batch(cands, unit_tests=eff_tests)
            return [
                run_domain_verifier(
                    expert.verifier_type,
                    cand,
                    unit_tests=eff_tests,
                    required_selectors=required_selectors,
                )
                for cand in cands
            ]

        collected_gen_stats: List[Dict[str, Any]] = []
        if pool.backend == "hf_lora":
            assert isinstance(cond_tokens, HFTextCondition)
            mean_entropy = 0.0
            collected_feats: List[Dict[str, Any]] = []
            # Two-stage speculative verification: check greedy N=1 first when B>1 & temp>0
            if cond_tokens.num_candidates > 1 and temp > 1e-5:
                greedy_cands = self._generate_hf_lora_candidates(
                    expert, pool, cond_tokens, temperature=0.0, num_candidates=1,
                    capture_coarse_latents=capture_coarse_latents,
                )
                collected_gen_stats.extend(self._last_hf_generation_stats)
                if capture_coarse_latents:
                    collected_feats.extend(self._last_hf_coarse_features)
                greedy_ver = _verify_all(greedy_cands)
                if greedy_ver and greedy_ver[0].ast_valid and greedy_ver[0].tests_passed:
                    decoded_candidates = greedy_cands
                    ver_results = greedy_ver
                else:
                    rest_cands = self._generate_hf_lora_candidates(
                        expert, pool, cond_tokens, temperature=temp, num_candidates=cond_tokens.num_candidates - 1,
                        capture_coarse_latents=capture_coarse_latents,
                    )
                    collected_gen_stats.extend(self._last_hf_generation_stats)
                    if capture_coarse_latents:
                        collected_feats.extend(self._last_hf_coarse_features)
                    rest_ver = _verify_all(rest_cands)
                    decoded_candidates = greedy_cands + rest_cands
                    ver_results = greedy_ver + rest_ver
            else:
                decoded_candidates = self._generate_hf_lora_candidates(
                    expert, pool, cond_tokens, temp, capture_coarse_latents=capture_coarse_latents
                )
                collected_gen_stats.extend(self._last_hf_generation_stats)
                if capture_coarse_latents:
                    collected_feats.extend(self._last_hf_coarse_features)
                ver_results = _verify_all(decoded_candidates)

            if capture_coarse_latents and collected_feats:
                import hashlib as _hl
                p_sha = _hl.sha256(cond_tokens.prompt_text.encode("utf-8")).hexdigest()
                for c_idx, (feat, vr) in enumerate(zip(collected_feats, ver_results)):
                    self._coarse_latent_records.append({
                        "run_id": run_id or "default",
                        "expert": resolved_name,
                        "prompt_sha256": p_sha,
                        "candidate_index": c_idx,
                        "z_coarse": feat["z_coarse"],
                        "level_entropy": feat["level_entropy"],
                        "ast_valid": bool(vr.ast_valid),
                        "tests_passed": bool(vr.tests_passed),
                    })
        else:
            assert isinstance(cond_tokens, torch.Tensor)
            tokens, entropy = self._run_parallel_k_steps(expert, pool, cond_tokens, temp)
            masked_positions = cond_tokens == 0
            mean_entropy = float(entropy[masked_positions].mean().item()) if masked_positions.any() else 0.0

            fixed_mask = cond_tokens != 0
            idx_grid = torch.arange(cond_tokens.size(1), device=cond_tokens.device).unsqueeze(0).expand_as(cond_tokens)
            last_fixed = torch.where(fixed_mask, idx_grid, torch.zeros_like(idx_grid)).max(dim=1).values.tolist()
            decoded_candidates = [
                self._decode_token_row(pool, tokens[idx].tolist(), min_eos_idx=int(last_fixed[idx]) + 1)
                for idx in range(tokens.size(0))
            ]
            ver_results = _verify_all(decoded_candidates)

        branched_to: Optional[str] = None

        # Candidate-level CrossDomainNCMRouter fallback:
        # Supports both hf_lora pools (direct fallback when primary fails verification)
        # and ncm_vq pools (entropy-triggered latent fallback).
        any_primary_passed = any(v.ast_valid and v.tests_passed for v in ver_results)
        if (
            not any_primary_passed
            and enable_branching
            and expert.fallback_expert
            and expert.fallback_expert in self.registry.experts
        ):
            fallback_spec = self.registry.get_expert(expert.fallback_expert)
            fb_pool = self.registry.get_pool_for_expert(fallback_spec.name)
            fb_code: Optional[str] = None
            fb_ver: Optional[VerificationResult] = None
            if pool.backend == "hf_lora" and fb_pool.backend == "hf_lora" and isinstance(cond_tokens, HFTextCondition):
                fb_cands = self._generate_hf_lora_candidates(
                    fallback_spec, fb_pool, cond_tokens, temperature=0.0, num_candidates=1
                )
                if fb_cands:
                    fb_code = fb_cands[0]
                    fb_ver = _verify_all([fb_code])[0]
            elif mean_entropy > self.registry.entropy_threshold and fallback_spec.pool_id == expert.pool_id:
                fb_tokens, _ = self._run_parallel_k_steps(fallback_spec, pool, cond_tokens[:1], temperature=0.0)
                fb_code = self._decode_token_row(pool, fb_tokens[0].tolist())
                fb_ver = _verify_all([fb_code])[0]
            if fb_code is not None and fb_ver is not None and (
                (fb_ver.ast_valid and fb_ver.tests_passed)
                or (fb_ver.ast_valid and not any(v.ast_valid for v in ver_results))
            ):
                decoded_candidates.append(fb_code)
                ver_results.append(fb_ver)
                branched_to = fallback_spec.name

        def _summarize_gen_stats(sel_idx: int) -> Optional[Dict[str, Any]]:
            if not collected_gen_stats:
                return None
            sel = collected_gen_stats[sel_idx] if sel_idx < len(collected_gen_stats) else collected_gen_stats[0]
            return {
                "prompt_tokens": sel["prompt_tokens"],
                "max_new_tokens": sel["max_new_tokens"],
                "selected_output_tokens": sel["output_tokens"],
                "selected_stop_reason": sel["stop_reason"],
                "selected_assembly_empty": bool(sel.get("assembly_empty", False)),
                "candidates_generated": len(collected_gen_stats),
                "length_cap_hits": sum(1 for g in collected_gen_stats if g["stop_reason"] == "length_cap"),
                "eos_hits": sum(1 for g in collected_gen_stats if g["stop_reason"] == "eos"),
                "boundary_stop_hits": sum(1 for g in collected_gen_stats if g["stop_reason"] == "boundary_stop"),
                "assembly_empty_count": sum(1 for g in collected_gen_stats if g.get("assembly_empty")),
                "per_candidate": collected_gen_stats,
            }

        best_code = ""
        last_ver = VerificationResult(ast_valid=False, tests_passed=False, error="No candidates")
        selected_idx = 0

        for idx, (candidate_code, ver) in enumerate(zip(decoded_candidates, ver_results)):
            cand_expert = branched_to if (branched_to is not None and idx == len(decoded_candidates) - 1) else resolved_name
            if idx == 0 or (ver.ast_valid and not last_ver.ast_valid):
                best_code = candidate_code
                last_ver = ver
                selected_idx = idx
            if ver.ast_valid and ver.tests_passed:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return GenerationResponse(
                    code=candidate_code,
                    ast_valid=True,
                    tests_passed=True,
                    error=None,
                    entropy_score=round(mean_entropy, 4),
                    branched_to=branched_to,
                    latency_ms=round(elapsed_ms, 2),
                    candidate_index=idx,
                    pool_id=expert.pool_id,
                    executed_expert=cand_expert,
                    generation_stats=_summarize_gen_stats(idx),
                )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        selected_expert = branched_to if (branched_to is not None and selected_idx == len(decoded_candidates) - 1) else resolved_name
        return GenerationResponse(
            code=best_code,
            ast_valid=last_ver.ast_valid,
            tests_passed=last_ver.tests_passed,
            error=last_ver.error,
            entropy_score=round(mean_entropy, 4),
            branched_to=branched_to,
            latency_ms=round(elapsed_ms, 2),
            candidate_index=selected_idx,
            pool_id=expert.pool_id,
            executed_expert=selected_expert,
            generation_stats=_summarize_gen_stats(selected_idx),
        )

    def generate_candidate_pool(
        self,
        expert_name: str,
        cond_tokens: Union[torch.Tensor, HFTextCondition],
        unit_tests: Optional[List[str]] = None,
        temperature: Optional[float] = None,
        required_selectors: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Generates all unique candidates in a batch without early-stopping so ensemble consensus can compare them."""
        t0 = time.perf_counter()
        if isinstance(cond_tokens, HFTextCondition):
            resolved_name = self.resolve_expert_name(expert_name, cond_tokens.prompt_text)
        else:
            resolved_name = self.resolve_expert_name(expert_name, "")
        expert = self.registry.get_expert(resolved_name)
        pool = self.registry.get_pool_for_expert(resolved_name)
        temp = expert.default_temperature if temperature is None else temperature

        eff_tests = list(unit_tests) if unit_tests else []
        if (
            not eff_tests
            and isinstance(cond_tokens, HFTextCondition)
            and expert.verifier_type.lower() in ("python_ast_exec", "python", "core", "data", "scimath", "grid")
            and any(tok in cond_tokens.prefix_text for tok in (">>>", "==", "->", "=>", "➞", "assert "))
        ):
            eff_tests = self._extract_doctest_asserts(cond_tokens.prefix_text)

        if pool.backend == "hf_lora":
            assert isinstance(cond_tokens, HFTextCondition)
            if cond_tokens.num_candidates > 1 and temp > 1e-5:
                greedy_cands = self._generate_hf_lora_candidates(
                    expert, pool, cond_tokens, temperature=0.0, num_candidates=1
                )
                rest_cands = self._generate_hf_lora_candidates(
                    expert, pool, cond_tokens, temperature=temp, num_candidates=cond_tokens.num_candidates - 1
                )
                raw_cands = greedy_cands + rest_cands
            else:
                raw_cands = self._generate_hf_lora_candidates(expert, pool, cond_tokens, temp)
        else:
            single = self.generate_candidates(
                expert_name=expert_name,
                cond_tokens=cond_tokens,
                unit_tests=unit_tests,
                temperature=temperature,
                required_selectors=required_selectors,
            )
            return [
                {
                    "expert": resolved_name,
                    "code": single.code,
                    "ast_valid": single.ast_valid,
                    "tests_passed": single.tests_passed,
                    "error": single.error,
                    "latency_ms": single.latency_ms,
                }
            ]

        unique_cands: List[str] = []
        seen_c: Set[str] = set()
        for c in raw_cands:
            norm = c.strip()
            if norm not in seen_c:
                seen_c.add(norm)
                unique_cands.append(c)

        if expert.verifier_type.lower() in ("python_ast_exec", "python", "core", "data", "scimath", "grid"):
            ver_results = verify_python_candidates_batch(unique_cands, unit_tests=eff_tests)
        else:
            ver_results = [
                run_domain_verifier(
                    expert.verifier_type,
                    c,
                    unit_tests=eff_tests,
                    required_selectors=required_selectors,
                )
                for c in unique_cands
            ]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return [
            {
                "expert": resolved_name,
                "code": cand,
                "ast_valid": bool(ver.ast_valid),
                "tests_passed": bool(ver.tests_passed),
                "error": ver.error,
                "latency_ms": elapsed_ms if idx == 0 else 0.0,
            }
            for idx, (cand, ver) in enumerate(zip(unique_cands, ver_results))
        ]

    @torch.inference_mode()
    def openai_complete(
        self,
        model_name: str,
        prompt: str,
        max_tokens: int = 160,
        temperature: float = 0.0,
        top_p: float = 0.95,
        n: int = 1,
        stop: Optional[List[str]] = None,
        echo: bool = False,
        logprobs: Optional[int] = None,
        use_boundary_stopper: bool = True,
    ) -> Dict:
        """OpenAI-compatible completion and log-likelihood scoring across active NCM adapters."""
        n_samples = max(1, min(int(n), 16))
        raw_name = (model_name or "ncm-auto").strip()
        if raw_name.startswith("ncm-"):
            raw_name = raw_name[4:]

        use_base = raw_name.lower() == "base"
        expert: Optional[ExpertSpec] = None
        if use_base:
            first_exp = next(iter(self.registry.experts.keys()))
            pool = self.registry.get_pool_for_expert(first_exp)
            adapter_name = None
            resolved_expert = "base"
        else:
            resolved_expert = self.resolve_expert_name(raw_name, prompt)
            expert = self.registry.get_expert(resolved_expert)
            pool = self.registry.get_pool_for_expert(resolved_expert)
            adapter_name = expert.adapter_name

        if pool.backend != "hf_lora" or pool.hf_model is None or pool.hf_tokenizer is None:
            cond = self.pack_header_condition(resolved_expert, prompt, num_candidates=n_samples)
            gen_res = self.generate_candidates(resolved_expert, cond, temperature=temperature, enable_branching=False)
            comp = gen_res.code[len(prompt) :] if gen_res.code.startswith(prompt) else gen_res.code
            text_out = (prompt + comp) if echo else comp
            return {
                "text": text_out,
                "texts": [text_out] * n_samples,
                "tokens_prompt": 0,
                "tokens_completion": 0,
                "finish_reason": "stop",
                "finish_reasons": ["stop"] * n_samples,
                "logprobs": None,
                "logprobs_list": [None] * n_samples,
                "resolved_expert": resolved_expert,
            }

        hf_model = pool.hf_model
        hf_tok = pool.hf_tokenizer
        enc = hf_tok(prompt, return_tensors="pt", add_special_tokens=False)
        prompt_ids = enc["input_ids"].to(self.registry.device)
        if prompt_ids.size(1) == 0:
            bos_id = hf_tok.bos_token_id if hf_tok.bos_token_id is not None else hf_tok.eos_token_id
            prompt_ids = torch.tensor([[bos_id]], dtype=torch.long, device=self.registry.device)
        prompt_len = int(prompt_ids.size(1))

        def _build_logprobs(seq_ids: torch.Tensor, start_pos: int) -> Dict:
            logits = hf_model(input_ids=seq_ids).logits[0]
            log_sm = torch.log_softmax(logits[:-1, :].float(), dim=-1)
            ids_list = seq_ids[0].tolist()
            toks: List[str] = []
            tok_lps: List[Optional[float]] = []
            top_lps: List[Optional[Dict[str, float]]] = []
            offsets: List[int] = []
            cur_off = 0
            k_top = max(1, min(int(logprobs or 1), int(log_sm.size(-1))))
            for pos in range(start_pos, len(ids_list)):
                piece = hf_tok.decode([ids_list[pos]], clean_up_tokenization_spaces=False)
                toks.append(piece)
                offsets.append(cur_off)
                cur_off += len(piece)
                if pos == 0:
                    tok_lps.append(None)
                    top_lps.append(None)
                else:
                    tid = ids_list[pos]
                    lp = float(log_sm[pos - 1, tid].item())
                    tok_lps.append(lp)
                    vals, idxs = torch.topk(log_sm[pos - 1], k=k_top)
                    top_dict = {
                        hf_tok.decode([int(i)], clean_up_tokenization_spaces=False): float(v)
                        for v, i in zip(vals.tolist(), idxs.tolist())
                    }
                    top_lps.append(top_dict)
            return {
                "text_offset": offsets,
                "token_logprobs": tok_lps,
                "tokens": toks,
                "top_logprobs": top_lps,
            }

        with pool.lock:
            ctx = contextlib.nullcontext()
            if not use_base and adapter_name is not None and hasattr(hf_model, "set_adapter"):
                self._ensure_active_adapter(hf_model, adapter_name)
            elif hasattr(hf_model, "disable_adapter"):
                ctx = hf_model.disable_adapter()

            with ctx:
                if max_tokens == 0:
                    lp_data = _build_logprobs(prompt_ids, 0) if logprobs is not None else None
                    text_out = prompt if echo else ""
                    return {
                        "text": text_out,
                        "texts": [text_out] * n_samples,
                        "tokens_prompt": prompt_len,
                        "tokens_completion": 0,
                        "finish_reason": "stop",
                        "finish_reasons": ["stop"] * n_samples,
                        "logprobs": lp_data,
                        "logprobs_list": [lp_data] * n_samples,
                        "resolved_expert": resolved_expert,
                    }

                # Multiple-choice A..D fast path for max_tokens > 0 when logprobs aren't explicitly requested
                if (
                    logprobs is None
                    and expert is not None
                    and expert.verifier_type.lower() in ("logic_qa", "logic_reasoner", "logic")
                    and prompt.rstrip().endswith("Answer:")
                    and re.search(r"(?:^|\n)A\.\s+", prompt)
                    and re.search(r"(?:^|\n)B\.\s+", prompt)
                ):
                    present_labels = [
                        lbl for lbl in ("A", "B", "C", "D") if re.search(rf"(?:^|\n){lbl}\.\s+", prompt)
                    ]
                    if present_labels:
                        scored = self._score_mcq_letters(hf_model, hf_tok, prompt, present_labels, self.registry.device)
                        chosen = [scored[0][1]] * n_samples if temperature <= 1e-5 else [scored[i % len(scored)][1] for i in range(n_samples)]
                        texts_mc = [(prompt + f" {lbl}") if echo else f" {lbl}" for lbl in chosen]
                        return {
                            "text": texts_mc[0],
                            "texts": texts_mc,
                            "tokens_prompt": prompt_len,
                            "tokens_completion": n_samples,
                            "finish_reason": "stop",
                            "finish_reasons": ["stop"] * n_samples,
                            "logprobs": None,
                            "logprobs_list": [None] * n_samples,
                            "resolved_expert": resolved_expert,
                        }

                do_sample = temperature > 1e-5
                num_seq = n_samples if (do_sample and n_samples > 1) else 1
                gen_kwargs = {
                    "max_new_tokens": max_tokens,
                    "pad_token_id": hf_tok.pad_token_id,
                    "eos_token_id": self._get_eos_token_ids(hf_tok),
                    "do_sample": do_sample,
                    "use_cache": True,
                }
                if num_seq > 1:
                    gen_kwargs["num_return_sequences"] = num_seq
                if use_boundary_stopper and expert is not None:
                    gen_kwargs["stopping_criteria"] = self._make_boundary_stopper(
                        expert.verifier_type, prompt, prompt_len, hf_tok
                    )
                if do_sample:
                    gen_kwargs.update({"temperature": temperature, "top_p": top_p})
                out_ids = hf_model.generate(input_ids=prompt_ids, **gen_kwargs)

                texts_out: List[str] = []
                finish_reasons: List[str] = []
                logprobs_list: List[Optional[Dict]] = []
                total_comp_tokens = 0
                for row_idx in range(out_ids.size(0)):
                    row_seq = out_ids[row_idx : row_idx + 1]
                    comp_ids = row_seq[:, prompt_len:]
                    comp_len = int(comp_ids.size(1))
                    total_comp_tokens += comp_len
                    fr = "length" if comp_len >= max_tokens else "stop"
                    comp_text = hf_tok.decode(comp_ids[0], skip_special_tokens=True)

                    if stop:
                        earliest = None
                        for st in stop:
                            if st:
                                pos = comp_text.find(st)
                                if pos != -1 and (earliest is None or pos < earliest):
                                    earliest = pos
                        if earliest is not None:
                            comp_text = comp_text[:earliest]
                            fr = "stop"

                    if use_boundary_stopper and expert is not None:
                        trimmed_full = self._trim_hf_completion(expert.verifier_type, prompt, comp_text)
                        if trimmed_full.startswith(prompt):
                            comp_text = trimmed_full[len(prompt) :]
                        elif prompt.rstrip() and trimmed_full.startswith(prompt.rstrip()):
                            comp_text = trimmed_full[len(prompt.rstrip()) :]
                        fr = "stop"

                    lp_data = _build_logprobs(row_seq, 0 if echo else prompt_len) if (logprobs is not None and row_seq.size(1) > 1) else None
                    texts_out.append((prompt + comp_text) if echo else comp_text)
                    finish_reasons.append(fr)
                    logprobs_list.append(lp_data)

                # Duplicate greedy sample to satisfy n > 1 when temperature <= 1e-5
                if len(texts_out) == 1 and n_samples > 1:
                    texts_out = texts_out * n_samples
                    finish_reasons = finish_reasons * n_samples
                    logprobs_list = logprobs_list * n_samples

        return {
            "text": texts_out[0],
            "texts": texts_out,
            "tokens_prompt": prompt_len,
            "tokens_completion": total_comp_tokens,
            "finish_reason": finish_reasons[0],
            "finish_reasons": finish_reasons,
            "logprobs": logprobs_list[0],
            "logprobs_list": logprobs_list,
            "resolved_expert": resolved_expert,
        }
