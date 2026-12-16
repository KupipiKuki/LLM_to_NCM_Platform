"""Production Serving Recovery & Header Assembly Policy (Promoted from Milestone 1 @ 3243611).

Implements the Sol-verified engineering qualification controls for production `/v1/ncm/generate`
and `/v1/ncm/serving-profile`:
  - Authoritative source-contract preservation (`assemble_authoritative_header`)
  - Prompt-free deterministic `import re` for `regex_parsing` under the clean empty `bwrap` namespace
  - Lexicographic ranked incumbent retention `(ast_valid, public_tests_passed, all_available_checks_passed)`
    preferring the route-qualified incumbent on a tie (zero hidden-test leakage)
  - AST-validated literal-equality regression assertion filtering (`extract_safe_regression_tests`)
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

DEFAULT_SERVING_PROFILE_PATH = Path(__file__).resolve().parents[2] / "config" / "serving_profile_m1_qwen35_4b.json"

ALLOWED_STDLIB_IMPORTS = frozenset({
    "re", "json", "math", "hmac", "hashlib", "collections", "itertools",
    "functools", "heapq", "bisect", "string", "datetime", "decimal",
    "fractions", "statistics", "operator",
})


def load_serving_profile(path: Optional[Path | str] = None) -> Dict[str, Any]:
    """Load the promoted serving profile JSON and attach its live SHA-256 digest."""
    target = Path(path) if path is not None else DEFAULT_SERVING_PROFILE_PATH
    raw = target.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    data["profile_path"] = str(target)
    data["profile_sha256"] = hashlib.sha256(raw).hexdigest()
    return data


def extract_source_contract(instruction: str) -> str:
    """Extract the verbatim authoritative source contract after the em-dash separator."""
    raw = (instruction or "").strip()
    for sep in (" — ", "—", " -- "):
        if sep in raw:
            tail = raw.split(sep, 1)[1].strip()
            if tail:
                return tail
    return raw


def assemble_authoritative_header(
    source_signature: str,
    *,
    guidance: str = "",
    source_contract: str = "",
    specialist: str = "",
    deterministic_regex_import: bool = True,
    imports: str = "",
) -> str:
    """Deterministically compose a valid multi-line Python header preserving exact source signature,
    optional authoritative source contract, and prompt-free deterministic `import re` for `regex_parsing`.
    """
    clean_sig = (source_signature or "").strip()
    if clean_sig.startswith("def "):
        clean_sig = clean_sig[4:].strip()
    if clean_sig.endswith(":"):
        clean_sig = clean_sig[:-1].strip()

    def _norm(txt: str) -> str:
        s = (
            (txt or "")
            .replace("\u2011", "-")
            .replace("\u2013", "-")
            .replace("\u2014", "-")
            .replace('"""', "'")
        )
        return " ".join(s.split()).strip()

    clean_guidance = _norm(guidance)
    clean_contract = _norm(source_contract)
    if clean_contract:
        if clean_guidance and clean_guidance.lower() != clean_contract.lower():
            clean_doc = f"{clean_contract}\n\n    Guidance: {clean_guidance}"
        else:
            clean_doc = clean_contract
    else:
        clean_doc = clean_guidance or f"Implement {clean_sig}."

    imp_lines: List[str] = [ln.strip() for ln in (imports or "").splitlines() if ln.strip()]
    if deterministic_regex_import and (specialist or "").strip() == "regex_parsing":
        if "import re" not in imp_lines:
            imp_lines.insert(0, "import re")
    prefix = ("\n".join(imp_lines) + "\n\n") if imp_lines else ""
    return f'{prefix}def {clean_sig}:\n    """{clean_doc}"""'


def _is_safe_literal_ast(node: Any) -> bool:
    """Allow ONLY pure Python literals (Constants, unary +/- numbers, and literal containers)."""
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (type(None), bool, int, float, str))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float))
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return len(node.elts) <= 16 and all(_is_safe_literal_ast(e) for e in node.elts)
    if isinstance(node, ast.Dict):
        return (
            len(node.keys) <= 16
            and all(k is not None and _is_safe_literal_ast(k) for k in node.keys)
            and all(_is_safe_literal_ast(v) for v in node.values)
        )
    return False


def extract_safe_regression_tests(
    parsed: Optional[Mapping[str, Any]],
    *,
    target_fn_name: Optional[str] = None,
    max_tests: int = 2,
) -> Tuple[List[str], int]:
    """Extract up to `max_tests` restricted literal-equality assertions: `assert fn(lit, ...) ==|is lit`."""
    if not isinstance(parsed, Mapping):
        return [], 0
    args = parsed.get("arguments")
    if not isinstance(args, Mapping):
        return [], 0
    raw_list = args.get("regression_tests")
    if not isinstance(raw_list, list):
        return [], 0
    proposed = len(raw_list)
    if not target_fn_name or not target_fn_name.strip():
        return [], proposed
    clean_target = target_fn_name.strip()
    out: List[str] = []
    for item in raw_list:
        if not isinstance(item, str):
            continue
        stmt = item.strip()
        if not stmt.startswith("assert ") or "\n" in stmt or len(stmt) > 160:
            continue
        try:
            tree = ast.parse(stmt, mode="exec")
            if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
                continue
            assert_node = tree.body[0]
            if assert_node.msg is not None:
                continue
            test_node = assert_node.test
            if (
                not isinstance(test_node, ast.Compare)
                or len(test_node.ops) != 1
                or len(test_node.comparators) != 1
                or not isinstance(test_node.ops[0], (ast.Eq, ast.Is))
            ):
                continue
            call_node = test_node.left
            if not isinstance(call_node, ast.Call) or not isinstance(call_node.func, ast.Name):
                continue
            if call_node.func.id != clean_target:
                continue
            if not all(_is_safe_literal_ast(a) for a in call_node.args):
                continue
            if not all(kw.arg is not None and _is_safe_literal_ast(kw.value) for kw in call_node.keywords):
                continue
            if not _is_safe_literal_ast(test_node.comparators[0]):
                continue
            out.append(ast.unparse(ast.Assert(test=test_node, msg=None)))
        except SyntaxError:
            continue
        if len(out) >= max_tests:
            break
    return out, proposed


def select_ranked_recovery_candidate(
    *,
    incumbent_code: Optional[str],
    incumbent_route_ok: bool,
    new_code: Optional[str],
    available_checks: Sequence[str],
    verifier_fn: Callable[[str, List[str]], Tuple[bool, Optional[str]]],
    public_tests: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Rank route-qualified incumbent and new candidate lexicographically by:
      (ast_valid, original_public_tests_passed, all_available_checks_passed)
    preferring the incumbent on a tie. Never accesses hidden tests.
    """
    def _is_ast_valid(src: Optional[str]) -> bool:
        if not src or not src.strip():
            return False
        try:
            ast.parse(src)
            return True
        except SyntaxError:
            return False

    all_checks = [c for c in available_checks if isinstance(c, str) and c.strip()]
    pub_checks = [c for c in (public_tests if public_tests is not None else available_checks) if isinstance(c, str) and c.strip()]
    t0 = time.perf_counter()

    inc_ast = bool(incumbent_route_ok and _is_ast_valid(incumbent_code))
    inc_pub = False
    inc_all = False
    if inc_ast and incumbent_code:
        inc_pub = verifier_fn(incumbent_code, pub_checks)[0] if pub_checks else True
        if pub_checks == all_checks:
            inc_all = inc_pub
        elif inc_pub:
            inc_all = verifier_fn(incumbent_code, all_checks)[0] if all_checks else True

    new_ast = _is_ast_valid(new_code)
    new_pub = False
    new_all = False
    if new_ast and new_code:
        new_pub = verifier_fn(new_code, pub_checks)[0] if pub_checks else True
        if pub_checks == all_checks:
            new_all = new_pub
        elif new_pub:
            new_all = verifier_fn(new_code, all_checks)[0] if all_checks else True

    overhead_s = round(time.perf_counter() - t0, 4)

    inc_rank = (int(inc_ast), int(inc_pub), int(inc_all)) if (incumbent_code and incumbent_route_ok) else (-1, -1, -1)
    new_rank = (int(new_ast), int(new_pub), int(new_all)) if new_code else (-1, -1, -1)
    incumbent_eligible = bool(incumbent_code and incumbent_route_ok and inc_all)

    if inc_rank >= new_rank and incumbent_code and incumbent_route_ok:
        selected_code = incumbent_code
        selected_candidate = "incumbent"
        selected_passed_recovery_assertions = inc_all
    else:
        selected_code = new_code
        selected_candidate = "new_recovery_candidate"
        selected_passed_recovery_assertions = new_all

    return {
        "selected_code": selected_code,
        "selected_candidate": selected_candidate,
        "incumbent_eligible": incumbent_eligible,
        "incumbent_rank": list(inc_rank),
        "new_candidate_rank": list(new_rank),
        "new_candidate_avail_checks_passed": bool(new_code and new_all),
        "selected_passed_recovery_assertions": bool(selected_passed_recovery_assertions),
        "verification_overhead_s": overhead_s,
    }
