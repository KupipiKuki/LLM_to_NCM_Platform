"""
Pool A Structural Slicers:
- Python AST function slicer (`4 <= lines <= 40`, signature + docstring in `header`).
- Godot 4.7 GDScript function slicer (leading `#` comments + `func ...:` in `header`).
"""
import ast
import builtins
import re
import warnings
from typing import Dict, List, Optional, Set


REPO_COUPLED_TOKENS = (
    "self.",
    "cls.",
    "super(",
    "tf.",
    "tensorflow",
    "torch.nn",
    "django.",
    "flask.",
    "pytest.",
    "unittest.",
    "argparse.",
    "logging.",
)

EDIT_OR_VAGUE_PROMPT_RE = re.compile(
    r"\b("
    r"perform this action|rewrite the|modify the|fix the|debug the|optimize the|"
    r"given code|following code|below code|provided code|above code|refactor the"
    r")\b",
    flags=re.IGNORECASE,
)

PREAMBLE_STRIP_RE = re.compile(
    r"^(?:#+\s*(?:problem|task|instruction|description)\s*#*\s*:?\s*|"
    r"you are tasked with (?:implementing|writing|creating)\s+|"
    r"please\s+(?:write|create|implement)\s+)",
    flags=re.IGNORECASE,
)

ALLOWED_RUNTIME_GLOBALS: Set[str] = set(dir(builtins)) | {
    "math", "re", "heapq", "bisect", "itertools", "collections",
    "functools", "operator", "statistics", "string",
    "Counter", "defaultdict", "deque",
    "List", "Dict", "Tuple", "Set", "Optional", "Any",
}


def count_unbound_symbols_in_code(code: str, extra_allowed: Optional[Set[str]] = None) -> int:
    """Counts referenced `ast.Name(ctx=Load)` identifiers not bound locally, by imports, or safe stdlib prelude."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(code)
    except SyntaxError:
        return 999

    defined: Set[str] = set(ALLOWED_RUNTIME_GLOBALS)
    if extra_allowed:
        defined |= extra_allowed

    for node in tree.body:
        if isinstance(node, ast.Import):
            for al in node.names:
                defined.add((al.asname or al.name).split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for al in node.names:
                defined.add(al.asname or al.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defined.add(node.name)
            for a in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
                defined.add(a.arg)
            if node.args.vararg:
                defined.add(node.args.vararg.arg)
            if node.args.kwarg:
                defined.add(node.args.kwarg.arg)
        elif isinstance(node, ast.Lambda):
            for a in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
                defined.add(a.arg)
            if node.args.vararg:
                defined.add(node.args.vararg.arg)
            if node.args.kwarg:
                defined.add(node.args.kwarg.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            defined.add(node.id)
        elif isinstance(node, ast.Import):
            for al in node.names:
                defined.add((al.asname or al.name).split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for al in node.names:
                defined.add(al.asname or al.name)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            defined.add(node.name)
        elif isinstance(node, ast.Global):
            defined.update(node.names)
        elif isinstance(node, ast.Nonlocal):
            defined.update(node.names)

    unbound: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in defined:
                unbound.add(node.id)
    return len(unbound)


def _extract_module_imports(tree: ast.Module, lines: List[str]) -> List[tuple]:
    """Returns `(bound_names_set, source_line)` for top-level import statements."""
    imports: List[tuple] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)) and node.end_lineno is not None:
            names: Set[str] = set()
            for al in node.names:
                if al.name == "*":
                    continue
                if isinstance(node, ast.Import):
                    names.add((al.asname or al.name).split(".")[0])
                else:
                    names.add(al.asname or al.name)
            src = "\n".join(lines[node.lineno - 1 : node.end_lineno]).strip()
            if names and src:
                imports.append((names, src))
    return imports


def _strip_docstring_for_scan(node: ast.AST, func_text: str) -> str:
    if (
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
        and isinstance(node.body[0].value.value, str)
    ):
        doc = node.body[0].value.value
        return func_text.replace(doc, "")
    return func_text


def is_standalone_python_function(node: ast.AST, func_text: str) -> bool:
    """Rejects class methods (`self`/`cls`), repo-coupled framework glue, and print-only functions without return/yield."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        args = [a.arg for a in node.args.args]
        if args and args[0] in ("self", "cls"):
            return False
        has_value_return = any(
            isinstance(n, (ast.Return, ast.Yield)) and n.value is not None
            for n in ast.walk(node)
        )
        if not has_value_return:
            return False
    body_only = _strip_docstring_for_scan(node, func_text).lower()
    if any(tok in body_only for tok in REPO_COUPLED_TOKENS):
        return False
    return True


def _clean_fallback_docstring(text: str, max_chars: int = 450) -> str:
    # Strip embedded markdown code blocks from chat prompts before forming a concise docstring
    cleaned = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    cleaned = re.sub(r"\s+", " ", cleaned.strip()).replace('"""', "'''")
    cleaned = PREAMBLE_STRIP_RE.sub("", cleaned).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    window = cleaned[:max_chars]
    # Prefer truncating at a sentence boundary rather than mid-sentence
    for sep in (". ", "? ", "! "):
        cut = window.rfind(sep)
        if cut >= int(max_chars * 0.45):
            return window[: cut + 1].strip()
    return window.rstrip(" ,;:-") + "."


def slice_python_functions(
    py_source: str,
    domain: str = "core",
    min_lines: int = 4,
    max_lines: int = 40,
    standalone_only: bool = False,
    fallback_docstring: Optional[str] = None,
) -> List[Dict]:
    """
    Extracts standalone top-level Python functions using `ast.parse`, separating
    `def ...:` + docstring into `header` and the full function into `full_code`.
    If `fallback_docstring` is provided and the function has no inline docstring,
    injects a concise single-line docstring immediately below the `def ...:` line.
    When `standalone_only=True`, auto-inlines referenced top-level imports inside the
    function body and rejects functions with unbound external symbols or edit-only prompts.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(py_source)
    except SyntaxError:
        return []

    lines = py_source.splitlines()
    module_imports = _extract_module_imports(tree, lines)
    records: List[Dict] = []

    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        start_line = node.lineno - 1
        end_line = node.end_lineno
        if end_line is None or not node.body:
            continue

        func_lines = list(lines[start_line:end_line])
        non_empty = [l for l in func_lines if l.strip()]
        if not (min_lines <= len(non_empty) <= max_lines):
            continue

        full_text = "\n".join(func_lines).rstrip()
        if standalone_only and not is_standalone_python_function(node, full_text):
            continue

        has_inline_doc = (
            isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
            and node.body[0].end_lineno is not None
        )

        if has_inline_doc:
            header_end_rel = node.body[0].end_lineno - start_line
            header_text = "\n".join(func_lines[:header_end_rel]).rstrip()
            body_start_rel = header_end_rel
        else:
            def_end_rel = node.body[0].lineno - 1 - start_line
            sig_rel = max(1, def_end_rel)
            while sig_rel > 1 and (not func_lines[sig_rel - 1].strip() or func_lines[sig_rel - 1].lstrip().startswith("#")):
                sig_rel -= 1
            if fallback_docstring and fallback_docstring.strip():
                if standalone_only and EDIT_OR_VAGUE_PROMPT_RE.search(fallback_docstring):
                    continue
                body_indent = re.match(r"^(\s*)", func_lines[def_end_rel]).group(1) if def_end_rel < len(func_lines) else "    "
                body_indent = body_indent or "    "
                cleaned_doc = _clean_fallback_docstring(fallback_docstring)
                if standalone_only and len(cleaned_doc) < 12:
                    continue
                doc_line = f'{body_indent}"""{cleaned_doc}"""'
                func_lines = func_lines[:sig_rel] + [doc_line] + func_lines[sig_rel:]
                full_text = "\n".join(func_lines).rstrip()
                header_text = "\n".join(func_lines[: sig_rel + 1]).rstrip()
                body_start_rel = sig_rel + 1
            else:
                header_text = "\n".join(func_lines[:def_end_rel]).rstrip()
                body_start_rel = def_end_rel

        if standalone_only:
            # Inline any referenced module-level imports right after header so the function is self-contained
            loaded_names = {
                n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
            }
            needed_imports = [
                src for names, src in module_imports
                if (names & loaded_names) and not (names <= ALLOWED_RUNTIME_GLOBALS)
            ]
            # Auto-inject standard data/scimath aliases (np, pd) when snippet omitted top-level import
            existing_imp_str = "\n".join(needed_imports) + "\n" + full_text
            if "np" in loaded_names and "import numpy as np" not in existing_imp_str:
                needed_imports.append("import numpy as np")
            if "pd" in loaded_names and "import pandas as pd" not in existing_imp_str:
                needed_imports.append("import pandas as pd")
            if needed_imports and body_start_rel < len(func_lines):
                body_indent = re.match(r"^(\s*)", func_lines[body_start_rel]).group(1) or "    "
                indented_imps = [f"{body_indent}{imp}" for imp in needed_imports if imp not in full_text]
                if indented_imps:
                    func_lines = func_lines[:body_start_rel] + indented_imps + func_lines[body_start_rel:]
                    full_text = "\n".join(func_lines).rstrip()

            if '"""' not in header_text and "'''" not in header_text:
                continue
            if count_unbound_symbols_in_code(full_text) > 0:
                continue

        if not header_text or len(header_text) >= len(full_text):
            continue

        records.append({
            "domain": domain,
            "header": header_text,
            "full_code": full_text,
            "unit_tests": [],
        })

    return records


def slice_gdscript_functions(
    gd_source: str,
    min_lines: int = 3,
    max_lines: int = 40,
) -> List[Dict]:
    """
    Extracts standalone Godot 4.7 `func ...:` blocks along with contiguous leading `#`
    doc-comments as `header`.
    """
    lines = gd_source.splitlines()
    records: List[Dict] = []
    func_re = re.compile(r"^(static\s+)?func\s+[A-Za-z_][A-Za-z0-9_]*\s*\(")

    i = 0
    while i < len(lines):
        line = lines[i]
        if func_re.match(line) and not line.startswith((" ", "\t")):
            doc_start = i
            while doc_start > 0 and lines[doc_start - 1].strip().startswith("#"):
                doc_start -= 1

            end = i + 1
            while end < len(lines):
                nxt = lines[end]
                if nxt.strip() and not nxt.startswith((" ", "\t")):
                    break
                end += 1

            # Trim trailing blank lines
            while end > i + 1 and not lines[end - 1].strip():
                end -= 1

            block_lines = lines[doc_start:end]
            non_empty = [l for l in block_lines if l.strip()]
            if min_lines <= len(non_empty) <= max_lines:
                header_lines = lines[doc_start : i + 1]
                records.append({
                    "domain": "godot_4_7",
                    "header": "\n".join(header_lines).strip(),
                    "full_code": "\n".join(block_lines).strip(),
                    "unit_tests": [],
                })
            i = max(end, i + 1)
        else:
            i += 1
    return records
