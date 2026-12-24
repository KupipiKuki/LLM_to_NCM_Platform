"""
Self-Standing Mixture-of-Specialists Orchestrator (`v3.2.1`):
- Uses `task_planner_router` to decompose arbitrary goals into verified JSON DAGs across 27 NCM experts.
- Executes steps in Kahn topological order with domain-native prompt framing and upstream context chaining.
- Verifies every step with `run_domain_verifier`, performs bounded error-guided retries, and optionally runs `code_review_critique`.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import json
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from runtime.engine.inference import NCMInferenceEngine, WindowExceededError
from runtime.engine.verifiers import (
    VALID_NCM_27_EXPERTS,
    _extract_json_block,
    verify_python_candidate,
    verify_task_planner_candidate,
)

PYTHON_CODE_EXPERTS = {
    "core",
    "algo_competitive",
    "data",
    "scimath",
    "grid",
    "api_schema_contracts",
    "fastapi_backend",
    "regex_parsing",
    "structured_data_extract",
    "bugfix_diff_patch",
    "security_sast_hardening",
    "unit_test_synth",
}


@dataclass
class OrchestratorStepResult:
    step_id: str
    expert: str
    depends_on: List[str]
    subtask: str
    prompt: str
    code: str
    ast_valid: bool
    tests_passed: bool
    error: Optional[str]
    latency_ms: float
    attempts: int
    status: str = "passed"
    tests_executed: bool = False
    blocked_by: List[str] = field(default_factory=list)
    executed_expert: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class OrchestratorOutcome:
    goal: str
    plan_raw: str
    plan_steps: List[Dict[str, Any]]
    plan_valid: bool
    plan_error: Optional[str]
    step_results: List[OrchestratorStepResult] = field(default_factory=list)
    final_review: Optional[Dict[str, Any]] = None
    success: bool = False
    total_latency_ms: float = 0.0
    experts_used: List[str] = field(default_factory=list)
    all_syntax_valid: bool = False
    executed_tests_count: int = 0
    all_executed_tests_passed: bool = True
    review_verdict: Optional[str] = None
    integration_executed: bool = False
    integration_passed: Optional[bool] = None
    integration_error: Optional[str] = None
    planner_executor: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "goal": self.goal,
            "plan_raw": self.plan_raw,
            "plan_steps": self.plan_steps,
            "plan_valid": self.plan_valid,
            "plan_error": self.plan_error,
            "planner_executor": self.planner_executor,
            "step_results": [r.to_dict() for r in self.step_results],
            "final_review": self.final_review,
            "success": self.success,
            "total_latency_ms": self.total_latency_ms,
            "experts_used": self.experts_used,
            "all_syntax_valid": self.all_syntax_valid,
            "executed_tests_count": self.executed_tests_count,
            "all_executed_tests_passed": self.all_executed_tests_passed,
            "review_verdict": self.review_verdict,
            "integration_executed": self.integration_executed,
            "integration_passed": self.integration_passed,
            "integration_error": self.integration_error,
        }


def _slug(text: str, default: str = "task") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", (text or "").strip().lower()).strip("_")
    if not cleaned:
        return default
    if cleaned[0].isdigit():
        return f"fn_{cleaned}"
    return cleaned[:32]


def _strip_upstream_comment_header(code: str) -> str:
    """Removes prior wrapped `Upstream context:` blocks before re-chaining into a new step."""
    cleaned = re.sub(
        r"(?:(?:#|--|//|%)\s*Upstream context:[\s\S]*?(?:#|--|//|%)\s*End upstream context(?:\s*\n)?|<!--\s*Upstream context:[\s\S]*?-->\s*\n?)",
        "",
        code or "",
        flags=re.IGNORECASE,
    )
    return cleaned.strip()


_SCAFFOLDING_COMMENT_RE = re.compile(
    r"^\s*#\s*(?:API Schema|FastAPI|Pytest|Regex|Security|Extract|Bugfix|YAML|Git|Bash|Problem|Previous attempt failed with)\s*:.*$",
    re.IGNORECASE,
)


def _strip_scaffolding_comments(code: str) -> str:
    """Removes orchestrator prompt-framing comments before passing code into code_review_critique."""
    lines = [ln for ln in (code or "").splitlines() if not _SCAFFOLDING_COMMENT_RE.match(ln)]
    return "\n".join(lines).strip()


def _parse_review_json(raw_code: str, fallback_err: Optional[str] = None) -> Optional[Dict[str, Any]]:
    raw_json = _extract_json_block(raw_code or "", r"(?:^|\n)\s*#\s*(?:JSON Verdict|Code Review)\s*:\s*\n?")
    if raw_json:
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return {"raw": raw_code, "parse_error": "invalid_json"}
    if fallback_err is not None:
        return {"raw": raw_code, "parse_error": fallback_err}
    return None


def _clip(text: str, max_chars: int) -> str:
    s = (text or "").strip()
    if len(s) <= max_chars:
        return s
    cutoff = s.rfind("\n", 0, max_chars)
    if cutoff >= int(max_chars * 0.5):
        return s[:cutoff].rstrip()
    return s[: max(32, max_chars - 3)].rstrip() + "..."


_NON_SIG_WORDS = {
    "if", "for", "while", "return", "yield", "with", "assert", "raise", "print",
    "int", "float", "str", "bool", "bytes", "list", "dict", "tuple", "set", "any",
    "len", "min", "max", "sum", "range", "enumerate", "zip", "map", "filter", "sorted",
    "super", "type", "isinstance", "hasattr", "getattr", "setattr",
}


_CLAUSE_DOMAIN_HINTS: Dict[str, Tuple[str, ...]] = {
    "core": ("core python", "python"),
    "regex_parsing": ("regex", "regex_parsing", "pattern"),
    "structured_data_extract": ("csv", "xml", "json", "structured_data_extract"),
    "security_sast_hardening": ("security", "sast", "harden", "sanitiz", "alphanumeric", "security_sast_hardening"),
    "api_schema_contracts": ("pydantic", "basemodel", "schema", "api_schema_contracts"),
    "fastapi_backend": ("fastapi", "fastapi_backend", "endpoint", "get /", "post /", "put /", "patch /", "delete /"),
    "unit_test_synth": ("pytest", "unit test", "unit_test_synth"),
    "code_review_critique": ("review", "audit", "critique", "code_review_critique"),
}


def _extract_step_goal_clause(goal: str, subtask: str, expert: str) -> str:
    """Selects the goal clause matching `(subtask, expert)` so full blinded constraints survive planner summarization."""
    raw_goal = (goal or "").strip()
    if not raw_goal:
        return subtask
    clauses = [
        c.strip(" .;\n\t")
        for c in re.split(
            r"(?:,\s*then\s+|\s+then\s+(?=(?:write|build|implement|create|define|add|run|test|review|audit|verify|wrap|expose|check|generate)\b))",
            raw_goal,
            flags=re.IGNORECASE,
        )
        if c.strip(" .;\n\t")
    ]
    if not clauses:
        return subtask
    if len(clauses) == 1:
        single = clauses[0]
        has_contract = bool(re.search(r"->|\bGET\s+/|\bPOST\s+/|\([a-zA-Z_]\w*\s*:", single))
        return single if (has_contract and len(single) > len(subtask)) else subtask

    sub_tokens = {tok for tok in re.split(r"[^a-z0-9]+", (subtask or "").lower()) if len(tok) >= 3}
    sub_stems = {tok[:4] for tok in sub_tokens if len(tok) >= 4}
    exp_low = (expert or "").lower()
    exp_words = exp_low.replace("_", " ")
    hints = _CLAUSE_DOMAIN_HINTS.get(exp_low, ())

    best_clause = ""
    best_score = 0
    for clause in clauses:
        cl_low = clause.lower()
        score = 0
        if exp_low and (exp_low in cl_low or (exp_words and exp_words in cl_low)):
            score += 10
        for kw in hints:
            if kw in cl_low:
                score += 4
        if re.search(r"\b(?:get|post|put|patch|delete)\s+/", cl_low) and exp_low == "fastapi_backend":
            score += 8
        cl_tokens = {tok for tok in re.split(r"[^a-z0-9]+", cl_low) if len(tok) >= 3}
        cl_stems = {tok[:4] for tok in cl_tokens if len(tok) >= 4}
        score += 2 * len(sub_tokens & cl_tokens)
        score += len(sub_stems & cl_stems)
        if score > best_score:
            best_score = score
            best_clause = clause

    return best_clause if best_score >= 3 and len(best_clause) >= len(subtask) else subtask


def _dedupe_subsumed_blocks(blocks: List[str]) -> List[str]:
    """Drops upstream artifacts already inlined verbatim inside a downstream block while preserving order."""
    deduped: List[str] = []
    seen: set[str] = set()
    for b in blocks:
        norm = b.strip()
        if not norm or norm in seen:
            continue
        seen.add(norm)
        deduped.append(b)
    return [
        b
        for idx, b in enumerate(deduped)
        if not any(j != idx and b.strip() in other and len(other.strip()) > len(b.strip()) for j, other in enumerate(deduped))
    ]


def _iter_balanced_fn_signatures(src: str) -> List[Tuple[str, str, Optional[str], bool]]:
    """Scan *src* for Python function signatures with balanced parens/brackets in defaults."""
    text = src or ""
    lead_re = re.compile(r"(`|\bdef\s+)?\b([a-z][a-z0-9_]{1,})\s*\(")
    type_atom = r"[A-Za-z_][A-Za-z0-9_]*(?:\[[^\]\n]+\])?"
    ret_re = re.compile(rf"\s*->\s*({type_atom}(?:\s*\|\s*{type_atom})*)")
    out: List[Tuple[str, str, Optional[str], bool]] = []

    for m in lead_re.finditer(text):
        start_idx = m.start()
        if start_idx > 0 and text[start_idx - 1] == ".":
            continue
        is_explicit = bool(m.group(1))
        fn_name = m.group(2)
        i = m.end()
        depth_paren = 1
        depth_brack = 0
        quote: Optional[str] = None
        escape = False
        limit = min(len(text), i + 240)
        close_idx: Optional[int] = None

        while i < limit:
            ch = text[i]
            if ch == "\n":
                break
            if escape:
                escape = False
                i += 1
                continue
            if quote is not None:
                if ch == "\\":
                    escape = True
                elif ch == quote:
                    quote = None
                i += 1
                continue
            if ch in ("'", '"'):
                quote = ch
            elif ch == "(":
                depth_paren += 1
            elif ch == ")":
                depth_paren -= 1
                if depth_paren == 0 and depth_brack == 0:
                    close_idx = i
                    break
                if depth_paren < 0:
                    break
            elif ch == "[":
                depth_brack += 1
            elif ch == "]":
                depth_brack = max(0, depth_brack - 1)
            i += 1

        if close_idx is None:
            continue
        args_raw = text[m.end() : close_idx].strip()
        rm = ret_re.match(text, close_idx + 1)
        ret_raw = rm.group(1).strip() if rm else None
        out.append((fn_name, args_raw, ret_raw, is_explicit))
    return out


def _extract_explicit_fn_signature(
    subtask: str,
    goal: str,
    expert: str = "",
    goal_clause: Optional[str] = None,
) -> Optional[Tuple[str, str, Optional[str]]]:
    """Extracts an explicit `fn(args) -> ret` signature from subtask, matched goal clause, or goal."""

    def _valid_matches(src: str) -> List[Tuple[str, str, Optional[str]]]:
        by_name: Dict[str, Tuple[str, str, Optional[str], bool]] = {}
        order: List[str] = []
        for fn_name, args_raw, ret_raw, is_explicit in _iter_balanced_fn_signatures(src):
            if fn_name in _NON_SIG_WORDS:
                continue
            has_type_hint = ":" in args_raw or bool(ret_raw)
            has_ident_arg = bool(re.match(r"^(?:[a-zA-Z_*][\w*:\[\], =\.\'\"\(\)]*)?$", args_raw))
            if not has_type_hint and "_" not in fn_name and not has_ident_arg:
                continue
            if not args_raw and "_" not in fn_name and not ret_raw:
                continue
            prev = by_name.get(fn_name)
            cand = (fn_name, args_raw, ret_raw, is_explicit)
            if prev is None:
                by_name[fn_name] = cand
                order.append(fn_name)
            else:
                prev_richness = (int(prev[3]) * 2) + int(":" in prev[1]) + int(bool(prev[2]))
                cand_richness = (int(is_explicit) * 2) + int(":" in args_raw) + int(bool(ret_raw))
                if cand_richness > prev_richness:
                    by_name[fn_name] = cand
        items = [by_name[name] for name in order]
        explicit_items = [item for item in items if item[3]]
        chosen = explicit_items or items
        return [(fn_name, args_raw, ret_raw) for fn_name, args_raw, ret_raw, _ in chosen]

    sub_matches = _valid_matches(subtask)
    if sub_matches:
        return sub_matches[0]

    clause_str = goal_clause if goal_clause is not None else _extract_step_goal_clause(goal, subtask, expert)
    if clause_str and clause_str != subtask:
        clause_matches = _valid_matches(clause_str)
        if len(clause_matches) == 1:
            return clause_matches[0]
        if len(clause_matches) > 1:
            goal_matches = clause_matches
        else:
            goal_matches = _valid_matches(goal)
    else:
        goal_matches = _valid_matches(goal)

    if not goal_matches:
        return None
    sub_tokens = {tok for tok in re.split(r"[^a-z0-9]+", (subtask or "").lower()) if len(tok) >= 3}
    sub_stems = {tok[:4] for tok in sub_tokens if len(tok) >= 4}
    best_match = None
    best_overlap = 0
    for cand in goal_matches:
        fn_tokens = {tok for tok in cand[0].lower().split("_") if len(tok) >= 3}
        fn_stems = {tok[:4] for tok in fn_tokens if len(tok) >= 4}
        overlap = 2 * len(sub_tokens & fn_tokens) + len(sub_stems & fn_stems)
        if overlap > best_overlap:
            best_overlap = overlap
            best_match = cand
    if best_match is not None and best_overlap >= 1:
        return best_match
    if len(goal_matches) == 1 and (
        not (subtask or "").strip()
        or expert
        in (
            "core",
            "algo_competitive",
            "data",
            "scimath",
            "grid",
            "regex_parsing",
            "structured_data_extract",
            "security_sast_hardening",
            "bugfix_diff_patch",
        )
    ):
        return goal_matches[0]
    return None


def _extract_explicit_pydantic_model(
    subtask: str,
    goal: str,
    goal_clause: Optional[str] = None,
) -> Optional[Tuple[str, str]]:
    """Extracts an explicit typed Pydantic model signature like `OrderItem(sku: str, qty: int)`."""
    mod_re = re.compile(r"\b([A-Z][A-Za-z0-9_]{1,})\s*\(([^()\n]{2,140})\)")
    skip_names = {"BaseModel", "FastAPI", "HTTPException", "Field", "TestClient"}
    for src in (subtask or "", goal_clause or "", goal or ""):
        for m in mod_re.finditer(src):
            cls_name, fields_raw = m.group(1), m.group(2).strip()
            if cls_name in skip_names or ":" not in fields_raw:
                continue
            return cls_name, fields_raw
    return None


def _extract_explicit_fastapi_route(subtask: str, goal: str) -> Optional[str]:
    """Extracts explicit HTTP route contract (e.g. `GET /clamp ...`) from goal when subtask omits it."""
    if re.search(r"/[a-zA-Z0-9_{}-]+", subtask or ""):
        return None
    m = re.search(
        r"\b(?:GET|POST|PUT|PATCH|DELETE)\s+/[A-Za-z0-9_/{}-]+(?:[^\n.;]{0,140})",
        goal or "",
    )
    return m.group(0).strip() if m else None


def _comment_lines(text: str, expert: str) -> str:
    lines = [ln.rstrip() for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return ""
    if expert in ("typescript_strict", "web_js", "java_core"):
        return "\n".join(f"// {ln}" for ln in lines)
    if expert == "web_ui":
        body = " | ".join(lines)
        return f"<!-- {body.replace('-->', '-- >')} -->"
    if expert == "matlab_sim":
        return "\n".join(f"% {ln}" for ln in lines)
    if expert == "sql_analytics":
        return "\n".join(f"-- {ln}" for ln in lines)
    return "\n".join(f"# {ln}" for ln in lines)


_SINGLE_FN_DEF_RE = re.compile(r"\bdef\s+[a-zA-Z_]\w*\s*\(")
_SINGLE_FN_PROSE_RE = re.compile(
    r"\b(?:write|implement|create)\s+(?:a\s+)?(?:[\w-]+\s+){0,2}python\s+function\b",
    re.IGNORECASE,
)
_BENCHMARK_TAG_RE = re.compile(r"^\s*\[[A-Za-z0-9_.-]{2,32}\]\s*")
_MULTI_STEP_OR_NON_SINGLE_FN_RE = re.compile(
    r"(?:,\s*then\b|\bthen\s+(?:write|build|implement|create|define|add|run|test|review|audit|verify|wrap|expose|check|generate)\b|\bfastapi\b|\bendpoint\b|\bpydantic\b|\bbasemodel\b|\bpytest\b|\bunit\s+test|\bcode\s+review\b|"
    r"\baudit\b|\bsql\b|\bdocker\b|\byaml\b|\btypescript\b|\bjavascript\b|\bhtml\b|"
    r"\b(?:get|post|put|patch|delete)\s+/|\band\s+(?:write|add|build|run|test|review)\b)",
    re.IGNORECASE,
)


def _strip_benchmark_tag(text: str) -> str:
    """Removes leading benchmark ID prefixes such as `[P4B-RWR-04]` from prompt comments."""
    return _BENCHMARK_TAG_RE.sub("", (text or "").strip()).strip()


def _infer_stdlib_imports(clean_spec: str, existing_hdr: str) -> str:
    """Returns stdlib import lines explicitly referenced in *clean_spec* and absent from *existing_hdr*."""
    spec = clean_spec or ""
    hdr = existing_hdr or ""

    def _has_import(mod: str) -> bool:
        return bool(re.search(rf"(?m)^\s*(?:import\b[^\n#]*\b{mod}\b|from\s+{mod}\s+import\b)", hdr))

    imports: List[str] = []
    if re.search(r"\b(?:hashlib|sha256)\b", spec, re.IGNORECASE) and not _has_import("hashlib"):
        imports.append("import hashlib")
    if re.search(r"\bpathlib\b", spec, re.IGNORECASE) and not _has_import("pathlib"):
        imports.append("from pathlib import Path, PureWindowsPath")
    if re.search(r"\bjson\.loads\b", spec) and not _has_import("json"):
        imports.append("import json")
    if re.search(r"\bre\.\w+\b", spec) and not _has_import("re"):
        imports.append("import re")
    return "\n".join(imports) + ("\n" if imports else "")


def _is_single_function_goal(goal: str) -> bool:
    """Return True when *goal* specifies a single Python function rather than a multi-step DAG."""
    text = goal or ""
    if _MULTI_STEP_OR_NON_SINGLE_FN_RE.search(text):
        return False
    if _SINGLE_FN_DEF_RE.search(text):
        return True
    if _SINGLE_FN_PROSE_RE.search(text):
        return _extract_explicit_fn_signature("", text) is not None
    return False


def _route_single_function_expert(goal: str, available_experts: Optional[set[str]] = None) -> str:
    """Deterministically select the specialist best suited for a single-function Python goal."""
    text = goal or ""
    low = text.lower()
    avail = available_experts or set()

    def _pick_available(cand: str) -> str:
        if not avail or cand in avail:
            return cand
        if "core" in avail:
            return "core"
        return next(iter(avail))

    if (
        any(k in low for k in ("regex", "re.", "non-alphanumeric", "pattern", "slugify"))
        or re.search(r"\[[^\]]*a-z[^\]]*\]", low)
    ):
        return _pick_available("regex_parsing")
    if any(
        k in low
        for k in ("';'-separated", ";-separated", "jsonl", "json.loads", "xml.etree", "csv.dictreader", "structured_data_extract")
    ) or re.search(r"\bparse_kv\b", low):
        return _pick_available("structured_data_extract")
    if any(k in low for k in ("security-hardened", "security", "sast", "containment escape")):
        return _pick_available("security_sast_hardening")
    if any(k in low for k in ("pandas", "dataframe", "summarize_rows")) or (
        "rows" in low and any(k in low for k in ("mean", "total", "count"))
    ):
        return _pick_available("data")
    if any(k in low for k in ("numpy", "scipy", "sympy", "matrix", "linalg")):
        return _pick_available("scimath")

    routed = NCMInferenceEngine.route_expert(text, available_experts=avail or None)
    return _pick_available(routed if routed else "core")


class MixtureOfSpecialistsOrchestrator:
    """Autonomous multi-specialist DAG planner and executor built atop `NCMInferenceEngine`."""

    def __init__(
        self,
        engine: Any,
        max_context_chars: int = 1400,
        *,
        controller_planner_url: Optional[str] = None,
        controller_planner_model: Optional[str] = None,
        controller_planner_executor: Optional[str] = None,
        controller_planner_fn: Optional[Any] = None,
    ) -> None:
        import os

        self.engine = engine
        self.max_context_chars = max_context_chars
        self.controller_planner_url = (
            controller_planner_url
            if controller_planner_url is not None
            else (os.environ.get("NCM_CONTROLLER_PLANNER_URL") or "").strip() or None
        )
        self.controller_planner_model = (
            controller_planner_model
            or (os.environ.get("NCM_CONTROLLER_PLANNER_MODEL") or "Qwen3.5-4B").strip()
        )
        self.controller_planner_executor = (
            controller_planner_executor
            or (os.environ.get("NCM_CONTROLLER_PLANNER_EXECUTOR") or "controller_qwen35_4b").strip()
        )
        self.controller_planner_fn = controller_planner_fn

    def downstream_allowlist(self) -> List[str]:
        """Derive the canonical downstream specialist allowlist from the mounted registry,
        explicitly excluding `task_planner_router` to prevent recursive self-dispatch.
        """
        avail = self._available_experts()
        base = set(avail) if avail else set(VALID_NCM_27_EXPERTS)
        allow = sorted(base - {"task_planner_router"})
        if not allow:
            raise ValueError("Active downstream specialist allowlist is empty.")
        return allow

    def downstream_descriptions(self, allowlist: List[str]) -> Dict[str, str]:
        """Extract canonical one-line descriptions strictly from the mounted registry
        for every role in `allowlist`; fail closed on empty or mismatched entries.
        """
        if not allowlist or "task_planner_router" in allowlist:
            raise ValueError("Invalid downstream allowlist for controller planner descriptions.")
        experts_map = getattr(getattr(self.engine, "registry", None), "experts", None)
        if not isinstance(experts_map, dict) or not experts_map:
            raise ValueError("Mounted registry experts map unavailable for controller descriptions.")
        descs: Dict[str, str] = {}
        for role in allowlist:
            if role not in experts_map:
                raise ValueError(f"Allowlist role {role!r} missing from mounted registry.")
            spec = experts_map[role]
            desc = str(getattr(spec, "description", "") or "").strip()
            if not desc:
                raise ValueError(f"Mounted registry role {role!r} has an empty description.")
            descs[role] = desc
        return descs

    @staticmethod
    def build_controller_planner_messages(
        goal: str,
        allowlist: List[str],
        descriptions: Optional[Dict[str, str]] = None,
    ) -> List[Dict[str, str]]:
        """Pinned user-visible-only prompt for controller-assisted JSON DAG planning.
        When `descriptions` is provided, appends exact canonical one-line registry descriptions
        in stable allowlist order (v5); when None, emits names-only (v4 baseline).
        """
        if not allowlist or "task_planner_router" in allowlist:
            raise ValueError("Controller planner allowlist must be non-empty and exclude task_planner_router.")
        if descriptions is not None:
            if set(descriptions.keys()) != set(allowlist):
                raise ValueError("Controller planner descriptions keys do not match active allowlist.")
            roster_block = "Allowed downstream specialists (use ONLY exact names from this list; NEVER emit task_planner_router):\n" + "\n".join(
                f"- {role}: {descriptions[role]}" for role in allowlist
            )
        else:
            roster_csv = ", ".join(allowlist)
            roster_block = f"Allowed downstream specialists (use ONLY exact names from this list; NEVER emit task_planner_router): {roster_csv}"
        sys_msg = (
            "You are the NCM task planner controller. Decompose the user's engineering goal into a "
            "valid acyclic execution DAG JSON object.\n"
            f"{roster_block}\n"
            "Rules:\n"
            "1. Create ONE separate step per distinct stage or deliverable mentioned in the goal (typically 2-4 ordered steps; never collapse distinct stages into one step).\n"
            "2. Preserve causal ordering via `depends_on` (e.g., ingestion/schema before querying/endpoints before testing/review/CI).\n"
            "3. Every step object must have exact keys: `id` ('s1', 's2', ...), `expert` (from the allowed list), `depends_on` (list of upstream step IDs), and `subtask` (concise non-empty action).\n"
            '4. Return ONLY a single valid JSON object: {"steps": [...]}.'
        )
        return [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": f"# Plan DAG: {goal.strip()}"},
        ]

    def plan_goal_via_controller(
        self,
        goal: str,
        *,
        temperature: float = 0.1,
        max_tokens: int = 1536,
        seed: Optional[int] = None,
        timeout_s: float = 60.0,
        include_descriptions: bool = False,
    ) -> Tuple[List[Dict[str, Any]], str, bool, Optional[str]]:
        """Generate and validate a DAG plan using the pinned external controller planner."""
        allowlist = self.downstream_allowlist()
        valid_set = set(allowlist)
        descs = self.downstream_descriptions(allowlist) if include_descriptions else None
        messages = self.build_controller_planner_messages(goal, allowlist, descriptions=descs)
        if self.controller_planner_fn is not None:
            raw = str(self.controller_planner_fn(goal, allowlist, messages) or "")
        else:
            import httpx

            payload: Dict[str, Any] = {
                "model": self.controller_planner_model,
                "messages": messages,
                "temperature": float(temperature),
                "max_tokens": int(max_tokens),
                "response_format": {"type": "json_object"},
            }
            if seed is not None:
                payload["seed"] = int(seed)
            url = f"{self.controller_planner_url.rstrip('/')}/v1/chat/completions"
            with httpx.Client(timeout=timeout_s, trust_env=False) as client:
                resp = client.post(url, json=payload)
                resp.raise_for_status()
                body = resp.json()
            raw = str(((body.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()

        ver = verify_task_planner_candidate(raw, valid_experts=valid_set)
        if not (ver.ast_valid and ver.tests_passed):
            return [], raw, False, ver.error or "Controller plan failed DAG verification"
        try:
            obj = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
            steps = list(obj.get("steps") or [])
        except Exception as exc:
            return [], raw, False, f"Invalid JSON from controller planner: {exc}"
        return steps, raw, True, None

    @staticmethod
    def topological_sort(steps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Kahn's deterministic topological sort over step objects preserving initial order."""
        if not steps:
            return []
        by_id: Dict[str, Dict[str, Any]] = {}
        order_idx: Dict[str, int] = {}
        for idx, st in enumerate(steps):
            sid = str(st.get("id", "")).strip()
            if not sid:
                raise ValueError("Plan step missing non-empty 'id'")
            if sid in by_id:
                raise ValueError(f"Duplicate step id: {sid!r}")
            by_id[sid] = st
            order_idx[sid] = idx

        indeg: Dict[str, int] = {sid: 0 for sid in by_id}
        children: Dict[str, List[str]] = {sid: [] for sid in by_id}
        for sid, st in by_id.items():
            for raw_dep in st.get("depends_on") or []:
                dep = str(raw_dep).strip()
                if dep not in by_id:
                    raise ValueError(f"Step {sid!r} depends on unknown step {dep!r}")
                if dep == sid:
                    raise ValueError(f"Step {sid!r} cannot depend on itself")
                children[dep].append(sid)
                indeg[sid] += 1

        ready = deque(sorted((sid for sid, d in indeg.items() if d == 0), key=order_idx.__getitem__))
        ordered: List[Dict[str, Any]] = []
        while ready:
            cur = ready.popleft()
            ordered.append(by_id[cur])
            newly_ready: List[str] = []
            for nxt in children[cur]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    newly_ready.append(nxt)
            for nxt in sorted(newly_ready, key=order_idx.__getitem__):
                ready.append(nxt)

        if len(ordered) != len(by_id):
            raise ValueError("DAG cycle detected in orchestrator plan")
        return ordered

    def _available_experts(self) -> set[str]:
        reg = getattr(self.engine, "registry", None)
        if reg is not None and hasattr(reg, "experts"):
            return set(reg.experts.keys())
        return set()

    def _resolve_step_expert(self, requested: str, prompt_hint: str) -> str:
        avail = self._available_experts()
        if not avail or requested in avail:
            return requested
        routed = NCMInferenceEngine.route_expert(prompt_hint, available_experts=avail)
        if routed in avail:
            return routed
        return next(iter(avail))

    def plan_goal(
        self,
        goal: str,
        override_steps: Optional[List[Dict[str, Any]]] = None,
        num_candidates: int = 4,
        temperature: float = 0.1,
    ) -> Tuple[List[Dict[str, Any]], str, bool, Optional[str]]:
        avail = self._available_experts()
        valid_set = (avail | VALID_NCM_27_EXPERTS) if avail else None

        if override_steps is not None:
            raw = json.dumps({"steps": override_steps})
            ver = verify_task_planner_candidate(raw, valid_experts=valid_set)
            return list(override_steps), raw, bool(ver.ast_valid and ver.tests_passed), ver.error

        if avail and "task_planner_router" not in avail:
            routed = (
                _route_single_function_expert(goal, available_experts=avail)
                if _is_single_function_goal(goal)
                else NCMInferenceEngine.route_expert(goal, available_experts=avail)
            )
            fallback_steps = [
                {"id": "s1", "expert": routed, "depends_on": [], "subtask": goal.strip()}
            ]
            return fallback_steps, json.dumps({"steps": fallback_steps}), True, None

        if _is_single_function_goal(goal):
            routed = _route_single_function_expert(goal, available_experts=avail)
            single_steps = [
                {"id": "s1", "expert": routed, "depends_on": [], "subtask": goal.strip()}
            ]
            return (
                single_steps,
                json.dumps({"steps": single_steps, "routing_mode": "single_function_deterministic"}),
                True,
                None,
            )

        def _deterministic_fallback(reason: str, raw_out: str) -> Tuple[List[Dict[str, Any]], str, bool, Optional[str]]:
            routed = NCMInferenceEngine.route_expert(goal, available_experts=avail or None)
            if avail and routed not in avail:
                routed = "core" if "core" in avail else next(iter(avail))
            fallback_steps = [
                {"id": "s1", "expert": routed, "depends_on": [], "subtask": goal.strip()}
            ]
            payload = {
                "steps": fallback_steps,
                "routing_mode": "deterministic_fallback",
                "fallback_reason": reason,
                "planner_raw": raw_out,
            }
            return fallback_steps, json.dumps(payload), True, None

        planner_header = f"# Plan DAG: {' '.join((goal or '').splitlines()).strip()}"
        try:
            cond = self.engine.pack_header_condition(
                "task_planner_router", planner_header, num_candidates=num_candidates
            )
            res = self.engine.generate_candidates(
                expert_name="task_planner_router",
                cond_tokens=cond,
                unit_tests=[],
                temperature=temperature,
                enable_branching=False,
            )
        except Exception as exc:
            return _deterministic_fallback(f"Planner inference failed: {exc}", "")

        raw_code = res.code or ""
        ver = verify_task_planner_candidate(raw_code, valid_experts=valid_set)
        raw_json = _extract_json_block(raw_code, r"(?:^|\n)\s*#\s*(?:Plan DAG|Task Plan)\s*:\s*\n?")
        if not raw_json:
            return _deterministic_fallback(ver.error or "Missing JSON Plan DAG object", raw_code)
        try:
            obj = json.loads(raw_json)
            steps = obj.get("steps") if isinstance(obj, dict) else None
        except json.JSONDecodeError as exc:
            return _deterministic_fallback(f"Invalid JSON Plan DAG: {exc}", raw_code)

        if not (ver.ast_valid and ver.tests_passed) or not isinstance(steps, list):
            return _deterministic_fallback(ver.error or "Task plan validation failed", raw_code)
        return steps, raw_code, True, None

    def build_step_prompt(
        self,
        step: Dict[str, Any],
        upstream_outputs: Dict[str, str],
        upstream_experts: Dict[str, str],
        goal: str,
        step_prompt_overrides: Optional[Dict[str, str]] = None,
    ) -> str:
        sid = str(step.get("id", "s1"))
        expert = str(step.get("expert", "core"))
        subtask = str(step.get("subtask", goal)).strip()
        deps = [str(d) for d in (step.get("depends_on") or [])]

        if step_prompt_overrides:
            if sid in step_prompt_overrides:
                return step_prompt_overrides[sid]
            if expert in step_prompt_overrides:
                return step_prompt_overrides[expert]

        py_blocks: List[str] = []
        note_blocks: List[str] = []
        for dep_id in deps:
            art = _strip_upstream_comment_header(upstream_outputs.get(dep_id, ""))
            if not art:
                continue
            dep_exp = upstream_experts.get(dep_id, "")
            if dep_exp in PYTHON_CODE_EXPERTS:
                py_blocks.append(art)
            else:
                note_blocks.append(art)
        py_blocks = _dedupe_subsumed_blocks(py_blocks)

        if expert == "code_review_critique":
            cleaned_blocks = [_strip_scaffolding_comments(b) for b in (py_blocks + note_blocks)]
            combined = "\n\n".join(b for b in cleaned_blocks if b) or subtask
            return f"# Code Review:\n{_clip(combined, self.max_context_chars)}\n# JSON Verdict:"

        inline_py = ""
        if expert in ("fastapi_backend", "unit_test_synth", "bugfix_diff_patch", "security_sast_hardening") and py_blocks:
            inline_py = _clip("\n\n".join(py_blocks), self.max_context_chars) + "\n"

        ctx_comment = ""
        remaining_notes = note_blocks if inline_py else (py_blocks + note_blocks)
        if remaining_notes:
            note_body = _clip("\n".join(remaining_notes), min(450, self.max_context_chars))
            ctx_comment = _comment_lines(f"Upstream context:\n{note_body}\nEnd upstream context", expert)
            if ctx_comment:
                ctx_comment += "\n"

        fn_slug = _slug(subtask)
        step_spec = _strip_benchmark_tag(_extract_step_goal_clause(goal, subtask, expert))
        explicit_fn = _extract_explicit_fn_signature(subtask, goal, expert=expert, goal_clause=step_spec)
        explicit_model = _extract_explicit_pydantic_model(subtask, goal, goal_clause=step_spec)
        explicit_route = _extract_explicit_fastapi_route(step_spec, goal)
        if explicit_fn is not None:
            fn_name, fn_args, fn_ret = explicit_fn
            explicit_sig = f"def {fn_name}({fn_args})" + (f" -> {fn_ret}" if fn_ret else "") + ":"
        else:
            explicit_sig = None

        if expert == "api_schema_contracts":
            if explicit_model is not None:
                cls_name, fields_raw = explicit_model
                extra_fields = "" if fields_raw in step_spec else f" ({fields_raw})"
                hdr = f"from pydantic import BaseModel, Field\n# API Schema: {step_spec}{extra_fields}\nclass {cls_name}(BaseModel):"
            else:
                hdr = f"from pydantic import BaseModel, Field\n# API Schema: {step_spec}\nclass {fn_slug.title().replace('_', '')}Model(BaseModel):"
        elif expert == "fastapi_backend":
            route_note = f"{step_spec} ({explicit_route})" if explicit_route else step_spec
            hdr = f"{inline_py}from fastapi import FastAPI, HTTPException\napp = FastAPI()\n# FastAPI: {route_note}"
        elif expert == "unit_test_synth":
            tc_import = "from fastapi.testclient import TestClient\n" if ("FastAPI" in inline_py and "TestClient" not in inline_py) else ""
            hdr = f"{inline_py}{tc_import}# Pytest: {step_spec}\ndef test_{fn_slug}():"
        elif expert == "regex_parsing":
            sig_line = explicit_sig or f"def parse_{fn_slug}(text: str):"
            hdr = f"import re\n# Regex: {step_spec}\n{sig_line}"
        elif expert == "typescript_strict":
            hdr = f"// TypeScript: {step_spec}\nfunction {fn_slug}(input: string): string {{"
        elif expert == "git_workflow_ops":
            hdr = f"# Git: {step_spec}"
        elif expert == "devops_config_yaml":
            hdr = f"# YAML: {step_spec}"
        elif expert == "shell_cli_ops":
            hdr = f"# Bash: {step_spec}"
        elif expert == "sql_analytics":
            hdr = f"-- SQL: {step_spec}\nSELECT"
        elif expert == "bugfix_diff_patch":
            if not inline_py and explicit_sig is not None:
                hdr = f"# Bugfix: {step_spec}\n{explicit_sig}"
            else:
                hdr = f"{inline_py}# Bugfix: {step_spec}"
        elif expert == "security_sast_hardening":
            sig_line = explicit_sig or f"def harden_{fn_slug}(value: str) -> str:"
            hdr = f"{inline_py}# Security: {step_spec}\n{sig_line}"
        elif expert == "structured_data_extract":
            sig_line = explicit_sig or f"def extract_{fn_slug}(raw: str):"
            hdr = f"import json, csv, xml.etree.ElementTree as ET\n# Extract: {step_spec}\n{sig_line}"
        elif expert == "math_pot":
            hdr = f"# Problem: {step_spec}\ndef solve():"
        elif expert == "logic_reasoner":
            hdr = f"Problem: {step_spec}\nReasoning:"
        elif expert == "stem_mcq_cot":
            hdr = f"Question: {step_spec}\nAnswer:"
        elif expert == "web_ui":
            hdr = f"<!-- WebUI: {step_spec} -->\n<div class=\"panel\">"
        elif expert == "web_js":
            hdr = f"/** JavaScript: {step_spec} */\nfunction {fn_slug}(input) {{"
        elif expert == "java_core":
            hdr = f"// Java: {step_spec}\npublic class Solution {{"
        elif expert == "matlab_sim":
            hdr = f"% MATLAB: {step_spec}\nfunction y = {fn_slug}(x)"
        elif expert == "godot_4_7":
            hdr = f"# Godot 4 GDScript: {step_spec}\nfunc {fn_slug}(delta: float) -> void:"
        else:
            sig_line = explicit_sig or f"def {fn_slug}(data):"
            hdr = f"{sig_line}\n    \"\"\"{step_spec}\"\"\""

        if not inline_py and explicit_sig is not None and expert in {
            "core",
            "security_sast_hardening",
            "bugfix_diff_patch",
            "structured_data_extract",
            "regex_parsing",
        }:
            extra_imports = _infer_stdlib_imports(step_spec, hdr)
            if extra_imports:
                hdr = f"{extra_imports}{hdr}"

        return f"{ctx_comment}{hdr}" if not inline_py else hdr

    def _with_retry_feedback(self, base_prompt: str, expert: str, err: Optional[str]) -> str:
        if expert == "code_review_critique":
            return base_prompt
        msg = _clip(err or "verification failed", 160).replace("\n", " ")
        note = _comment_lines(f"Previous attempt failed with: {msg}", expert)
        return f"{note}\n{base_prompt}"

    def execute_goal(
        self,
        goal: str,
        step_unit_tests: Optional[Dict[str, List[str]]] = None,
        step_prompt_overrides: Optional[Dict[str, str]] = None,
        override_steps: Optional[List[Dict[str, Any]]] = None,
        num_candidates: int = 4,
        max_retries_per_step: int = 2,
        run_final_review: bool = False,
        temperature: Optional[float] = None,
        integration_tests: Optional[List[str]] = None,
        max_steps: int = 8,
        max_total_runtime_s: float = 120.0,
    ) -> OrchestratorOutcome:
        t0 = time.perf_counter()
        use_controller = (
            override_steps is None
            and (self.controller_planner_fn is not None or self.controller_planner_url is not None)
        )
        if override_steps is not None:
            planner_exec = "override_steps"
            raw_steps, plan_raw, plan_valid, plan_error = self.plan_goal(
                goal=goal,
                override_steps=override_steps,
                num_candidates=num_candidates,
                temperature=0.1 if temperature is None else min(0.3, temperature),
            )
        elif use_controller:
            planner_exec = self.controller_planner_executor
            raw_steps, plan_raw, plan_valid, plan_error = self.plan_goal_via_controller(
                goal=goal,
                temperature=0.1 if temperature is None else min(0.3, temperature),
            )
        else:
            planner_exec = "task_planner_router"
            raw_steps, plan_raw, plan_valid, plan_error = self.plan_goal(
                goal=goal,
                override_steps=None,
                num_candidates=num_candidates,
                temperature=0.1 if temperature is None else min(0.3, temperature),
            )
        if not plan_valid:
            return OrchestratorOutcome(
                goal=goal,
                plan_raw=plan_raw,
                plan_steps=raw_steps,
                plan_valid=False,
                plan_error=plan_error,
                planner_executor=planner_exec,
                success=False,
                total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                experts_used=[planner_exec],
            )

        try:
            ordered_steps = self.topological_sort(raw_steps)
        except ValueError as exc:
            return OrchestratorOutcome(
                goal=goal,
                plan_raw=plan_raw,
                plan_steps=raw_steps,
                plan_valid=False,
                plan_error=str(exc),
                planner_executor=planner_exec,
                success=False,
                total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                experts_used=[planner_exec],
            )

        if len(ordered_steps) > max_steps:
            return OrchestratorOutcome(
                goal=goal,
                plan_raw=plan_raw,
                plan_steps=ordered_steps,
                plan_valid=False,
                plan_error=f"Plan exceeds max_steps ({len(ordered_steps)} > {max_steps})",
                planner_executor=planner_exec,
                success=False,
                total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                experts_used=[planner_exec] if override_steps is None else [],
            )

        step_results: List[OrchestratorStepResult] = []
        upstream_outputs: Dict[str, str] = {}
        upstream_experts: Dict[str, str] = {}
        failed_or_blocked: set[str] = set()
        experts_used: List[str] = [planner_exec] if override_steps is None else []

        for step in ordered_steps:
            sid = str(step["id"])
            deps = [str(d) for d in (step.get("depends_on") or [])]
            subtask = str(step.get("subtask", goal))
            requested_exp = str(step["expert"])

            failed_deps = [d for d in deps if d in failed_or_blocked]
            if failed_deps:
                failed_or_blocked.add(sid)
                step_results.append(
                    OrchestratorStepResult(
                        step_id=sid,
                        expert=requested_exp,
                        depends_on=deps,
                        subtask=subtask,
                        prompt="",
                        code="",
                        ast_valid=False,
                        tests_passed=False,
                        error=f"Blocked by failed upstream step(s): {', '.join(failed_deps)}",
                        latency_ms=0.0,
                        attempts=0,
                        status="blocked",
                        tests_executed=False,
                        blocked_by=failed_deps,
                    )
                )
                continue

            if (time.perf_counter() - t0) > max_total_runtime_s:
                failed_or_blocked.add(sid)
                step_results.append(
                    OrchestratorStepResult(
                        step_id=sid,
                        expert=requested_exp,
                        depends_on=deps,
                        subtask=subtask,
                        prompt="",
                        code="",
                        ast_valid=False,
                        tests_passed=False,
                        error=f"Orchestrator runtime budget exceeded ({max_total_runtime_s:.1f}s)",
                        latency_ms=0.0,
                        attempts=0,
                        status="blocked",
                        tests_executed=False,
                        blocked_by=[],
                    )
                )
                continue

            base_prompt = self.build_step_prompt(
                step=step,
                upstream_outputs=upstream_outputs,
                upstream_experts=upstream_experts,
                goal=goal,
                step_prompt_overrides=step_prompt_overrides,
            )
            eff_expert = self._resolve_step_expert(requested_exp, base_prompt)
            if eff_expert not in experts_used:
                experts_used.append(eff_expert)

            tests: List[str] = []
            if step_unit_tests:
                tests = list(step_unit_tests.get(sid) or step_unit_tests.get(eff_expert) or [])

            step_t0 = time.perf_counter()
            best_res = None
            used_prompt = base_prompt
            attempts = 0
            last_err: Optional[str] = None
            for attempt_idx in range(1, max(1, max_retries_per_step) + 1):
                attempts = attempt_idx
                used_prompt = (
                    base_prompt
                    if attempt_idx == 1
                    else self._with_retry_feedback(base_prompt, eff_expert, last_err)
                )
                if eff_expert == "code_review_critique":
                    eff_temp = (0.0 if temperature is None else temperature) if attempt_idx == 1 else max(0.2, temperature or 0.2)
                else:
                    eff_temp = temperature if attempt_idx == 1 else max(0.25, temperature or 0.3)
                try:
                    cond = self.engine.pack_header_condition(
                        eff_expert, used_prompt, num_candidates=num_candidates
                    )
                    cand_res = self.engine.generate_candidates(
                        expert_name=eff_expert,
                        cond_tokens=cond,
                        unit_tests=tests,
                        temperature=eff_temp,
                        enable_branching=True,
                    )
                except WindowExceededError as exc:
                    last_err = str(exc)
                    break
                best_res = cand_res
                if cand_res.ast_valid and cand_res.tests_passed:
                    break
                last_err = cand_res.error

            step_ms = round((time.perf_counter() - step_t0) * 1000.0, 2)
            out_code = best_res.code if best_res is not None else ""
            step_ok = bool(best_res is not None and best_res.ast_valid and best_res.tests_passed)
            has_intrinsic_checks = bool(tests) or eff_expert in (
                "unit_test_synth",
                "task_planner_router",
                "code_review_critique",
                "git_workflow_ops",
                "devops_config_yaml",
            ) or bool(NCMInferenceEngine._extract_doctest_asserts(used_prompt))
            if step_ok:
                upstream_outputs[sid] = out_code
                upstream_experts[sid] = eff_expert
            else:
                failed_or_blocked.add(sid)
            step_results.append(
                OrchestratorStepResult(
                    step_id=sid,
                    expert=eff_expert,
                    depends_on=deps,
                    subtask=subtask,
                    prompt=used_prompt,
                    code=out_code,
                    ast_valid=bool(best_res.ast_valid) if best_res is not None else False,
                    tests_passed=bool(best_res.tests_passed) if best_res is not None else False,
                    error=best_res.error if best_res is not None else last_err,
                    latency_ms=step_ms,
                    attempts=attempts,
                    status="passed" if step_ok else "failed",
                    tests_executed=has_intrinsic_checks,
                    blocked_by=[],
                    executed_expert=(
                        getattr(best_res, "executed_expert", None)
                        or getattr(best_res, "branched_to", None)
                        or eff_expert
                        if best_res is not None
                        else None
                    ),
                )
            )

        final_review: Optional[Dict[str, Any]] = None
        last_expert = step_results[-1].expert if step_results else None
        if last_expert == "code_review_critique" and step_results[-1].code.strip():
            final_review = _parse_review_json(step_results[-1].code, step_results[-1].error)
        elif (
            run_final_review
            and "code_review_critique" in self._available_experts()
            and last_expert != "code_review_critique"
            and any(r.status == "passed" and r.code.strip() for r in step_results)
        ):
            artifacts = "\n\n".join(
                _dedupe_subsumed_blocks([
                    _strip_scaffolding_comments(_strip_upstream_comment_header(r.code))
                    for r in step_results
                    if r.status == "passed" and r.code.strip() and r.expert != "code_review_critique"
                ])
            )
            review_prompt = f"# Code Review:\n{_clip(artifacts, self.max_context_chars)}\n# JSON Verdict:"
            rev_cond = self.engine.pack_header_condition(
                "code_review_critique", review_prompt, num_candidates=min(2, num_candidates)
            )
            rev_res = self.engine.generate_candidates(
                expert_name="code_review_critique",
                cond_tokens=rev_cond,
                unit_tests=[],
                temperature=0.0,
                enable_branching=False,
            )
            if "code_review_critique" not in experts_used:
                experts_used.append("code_review_critique")
            final_review = _parse_review_json(rev_res.code or "", rev_res.error)

        review_verdict: Optional[str] = None
        if isinstance(final_review, dict) and final_review.get("verdict"):
            review_verdict = str(final_review["verdict"]).upper()

        integration_executed = False
        integration_passed: Optional[bool] = None
        integration_error: Optional[str] = None
        clean_int_tests = [t.strip() for t in (integration_tests or []) if isinstance(t, str) and t.strip()]
        if clean_int_tests:
            integration_executed = True
            py_artifacts = "\n\n".join(
                _dedupe_subsumed_blocks([
                    _strip_upstream_comment_header(r.code)
                    for r in step_results
                    if r.status == "passed" and r.expert in PYTHON_CODE_EXPERTS and r.code.strip()
                ])
            )
            if not py_artifacts.strip():
                integration_passed = False
                integration_error = "No passing Python step artifacts available for integration tests"
            else:
                int_res = verify_python_candidate(py_artifacts, unit_tests=clean_int_tests, timeout_sec=6.0)
                integration_passed = bool(int_res.ast_valid and int_res.tests_passed)
                integration_error = int_res.error

        all_syntax_valid = bool(step_results) and all(r.ast_valid for r in step_results)
        tested_steps = [r for r in step_results if r.tests_executed]
        executed_tests_count = len(tested_steps) + (1 if integration_executed else 0)
        all_executed_tests_passed = all(r.tests_passed for r in tested_steps) and (
            not integration_executed or bool(integration_passed)
        )
        review_ok = (final_review is None) or (review_verdict == "PASS")
        all_ok = (
            plan_valid
            and bool(step_results)
            and all(r.status == "passed" for r in step_results)
            and review_ok
            and (not integration_executed or bool(integration_passed))
        )
        return OrchestratorOutcome(
            goal=goal,
            plan_raw=plan_raw,
            plan_steps=ordered_steps,
            plan_valid=plan_valid,
            plan_error=plan_error,
            planner_executor=planner_exec,
            step_results=step_results,
            final_review=final_review,
            success=all_ok,
            total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            experts_used=experts_used,
            all_syntax_valid=all_syntax_valid,
            executed_tests_count=executed_tests_count,
            all_executed_tests_passed=all_executed_tests_passed,
            review_verdict=review_verdict,
            integration_executed=integration_executed,
            integration_passed=integration_passed,
            integration_error=integration_error,
        )
