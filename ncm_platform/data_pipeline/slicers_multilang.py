"""
Unified Structural Slicers across Pool A (Python, Godot 4.7) and Pool B
(HTML/CSS Web UI, JavaScript, Java, MATLAB/Octave).
"""
import re
from pathlib import Path
from typing import Dict, List

from .slicers_py_gd import slice_gdscript_functions, slice_python_functions


def _extract_brace_blocks(
    source: str,
    signature_pattern: re.Pattern,
    domain: str,
    doc_prefix: str,
    max_lines: int,
) -> List[Dict]:
    lines = source.splitlines()
    records: List[Dict] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if signature_pattern.match(line.strip()):
            doc_start = i
            in_block_comment = False
            while doc_start > 0:
                prev = lines[doc_start - 1].strip()
                if prev.endswith("*/"):
                    in_block_comment = True
                    doc_start -= 1
                elif in_block_comment:
                    doc_start -= 1
                    if prev.startswith("/*"):
                        in_block_comment = False
                elif prev.startswith(doc_prefix):
                    doc_start -= 1
                else:
                    break

            brace_depth = 0
            found_open = False
            end = i
            while end < len(lines):
                for ch in lines[end]:
                    if ch == "{":
                        brace_depth += 1
                        found_open = True
                    elif ch == "}":
                        brace_depth -= 1
                if found_open and brace_depth == 0:
                    end += 1
                    break
                end += 1

            block_lines = lines[doc_start:end]
            non_empty = [l for l in block_lines if l.strip()]
            if found_open and brace_depth == 0 and 3 <= len(non_empty) <= max_lines:
                header_lines = lines[doc_start : i + 1]
                records.append({
                    "domain": domain,
                    "header": "\n".join(header_lines).strip(),
                    "full_code": "\n".join(block_lines).strip(),
                    "unit_tests": [],
                })
            i = max(end, i + 1)
        else:
            i += 1
    return records


def slice_js_functions(js_source: str, max_lines: int = 40) -> List[Dict]:
    sig_re = re.compile(r"^(export\s+)?(async\s+)?function\s+[A-Za-z_$][A-Za-z0-9_$]*\s*\([^)]*\)\s*\{")
    return _extract_brace_blocks(js_source, sig_re, domain="web_js", doc_prefix="//", max_lines=max_lines)


def slice_java_methods(java_source: str, max_lines: int = 35) -> List[Dict]:
    sig_re = re.compile(
        r"^(public|private|protected)\s+(static\s+)?(final\s+)?[A-Za-z0-9_<>,\[\]\s]+\s+[a-zA-Z_][a-zA-Z0-9_]*\s*\([^;]*\)\s*(throws\s+[A-Za-z0-9_,\s]+)?\{"
    )
    return _extract_brace_blocks(java_source, sig_re, domain="java_core", doc_prefix="//", max_lines=max_lines)


def slice_matlab_functions(m_source: str, max_lines: int = 40) -> List[Dict]:
    lines = m_source.splitlines()
    records: List[Dict] = []
    block_open_re = re.compile(r"^\s*(function|if|for|while|switch|try|parfor)\b")
    block_end_re = re.compile(r"^\s*end\b")

    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if stripped.startswith("function "):
            doc_start = i
            while doc_start > 0 and lines[doc_start - 1].strip().startswith("%"):
                doc_start -= 1

            depth = 0
            end = i
            while end < len(lines):
                code_only = lines[end].split("%", 1)[0].strip()
                if block_open_re.match(code_only):
                    depth += 1
                elif block_end_re.match(code_only):
                    depth -= 1
                    if depth == 0:
                        end += 1
                        break
                end += 1

            header_end = i + 1
            while header_end < end and lines[header_end].strip().startswith("%"):
                header_end += 1

            block_lines = lines[doc_start:end]
            non_empty = [l for l in block_lines if l.strip()]
            if depth == 0 and 3 <= len(non_empty) <= max_lines:
                records.append({
                    "domain": "matlab_sim",
                    "header": "\n".join(lines[doc_start:header_end]).strip(),
                    "full_code": "\n".join(block_lines).strip(),
                    "unit_tests": [],
                })
            i = max(end, i + 1)
        else:
            i += 1
    return records


def slice_html_css_component(html_source: str, max_lines: int = 45) -> List[Dict]:
    lines = [l.rstrip() for l in html_source.strip().splitlines() if l.strip()]
    if not (4 <= len(lines) <= max_lines):
        return []

    header_lines: List[str] = []
    for line in lines:
        s = line.strip()
        header_lines.append(line)
        if not s.startswith("<!--"):
            break

    if not header_lines or len(header_lines) >= len(lines):
        return []

    return [{
        "domain": "web_ui",
        "header": "\n".join(header_lines).strip(),
        "full_code": "\n".join(lines).strip(),
        "unit_tests": [],
    }]


def slice_by_extension(file_path: str, content: str, python_domain: str = "core") -> List[Dict]:
    ext = Path(file_path).suffix.lower()
    if ext == ".py":
        return slice_python_functions(content, domain=python_domain)
    if ext == ".gd":
        return slice_gdscript_functions(content)
    if ext in {".html", ".htm"}:
        return slice_html_css_component(content)
    if ext in {".js", ".mjs"}:
        return slice_js_functions(content)
    if ext == ".java":
        return slice_java_methods(content)
    if ext == ".m":
        return slice_matlab_functions(content)
    return []
