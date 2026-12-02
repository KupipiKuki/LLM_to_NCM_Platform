"""
Multi-Language Dataset Freshness Auditors:
Audits Godot 4.7 GDScript, JavaScript, Java, and MATLAB/Octave NCM dataset records.
"""
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


GODOT_3_DEPRECATED_TOKENS = (
    "KinematicBody2D",
    "KinematicBody3D",
    "Spatial",
    "yield(",
    "export var",
    "onready var",
    "instance()",
    "OS.window_size",
    "OS.get_ticks_msec",
    "TileMap.set_cell(",
    "interpolate_property",
    "interpolate_method",
    "tween.start(",
    "deg2rad(",
    "rad2deg(",
    "rand_range(",
    "PoolVector2Array",
    "PoolVector3Array",
    "PoolStringArray",
)

JS_DEPRECATED_TOKENS = (
    "document.write(",
    "substr(",
    "escape(",
    "unescape(",
    "__proto__",
    "arguments.callee",
)

JAVA_DEPRECATED_TOKENS = (
    "new Integer(",
    "new Double(",
    "new Boolean(",
    "Vector<",
    "Hashtable<",
    "SimpleDateFormat",
    "Date.getYear(",
)

MATLAB_DEPRECATED_TOKENS = (
    "findstr(",
    "str2mat(",
    "isstr(",
    "setstr(",
    "wavread(",
    "wavwrite(",
)


def audit_gdscript_record(
    record: Dict,
    valid_godot_symbols: Optional[Set[str]] = None,
) -> Tuple[str, List[str]]:
    code = record.get("full_code", "").strip()
    reasons: List[str] = []

    if "func " not in code:
        return "BROKEN", ["Missing `func` declaration"]

    for bad in GODOT_3_DEPRECATED_TOKENS:
        if bad == "export var":
            if re.search(r"(?<!@)\bexport\s+var\b", code):
                reasons.append(f"Legacy Godot 3 syntax detected: {bad}")
        elif bad == "onready var":
            if re.search(r"(?<!@)\bonready\s+var\b", code):
                reasons.append(f"Legacy Godot 3 syntax detected: {bad}")
        elif bad in code:
            reasons.append(f"Legacy Godot 3 syntax detected: {bad}")

    pairs = {"(": ")", "[": "]", "{": "}"}
    stack = []
    for ch in code:
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in pairs.values():
            if not stack or stack.pop() != ch:
                return "BROKEN", ["Unbalanced brackets/parentheses"]
    if stack:
        return "BROKEN", ["Unclosed brackets/parentheses"]

    if valid_godot_symbols:
        used_tokens = set(re.findall(r"\b[A-Z][A-Za-z0-9_]{2,}\b", code))
        unknown_classes = used_tokens - valid_godot_symbols
        if unknown_classes:
            reasons.append(f"Unrecognized Godot 4.7 class identifiers: {sorted(unknown_classes)}")

    return ("DEPRECATED" if reasons else "FRESH"), reasons


def audit_js_record(record: Dict, run_node_check: bool = True) -> Tuple[str, List[str]]:
    code = record.get("full_code", "").strip()
    tests = record.get("unit_tests", [])
    reasons: List[str] = []

    for bad in JS_DEPRECATED_TOKENS:
        if bad in code:
            reasons.append(f"Deprecated JS pattern detected: {bad}")

    if run_node_check and not reasons and shutil.which("node"):
        with tempfile.TemporaryDirectory() as tmp:
            js_file = Path(tmp) / "audit_check.js"
            script = "const assert = require('assert');\n" + code + "\n" + "\n".join(tests)
            js_file.write_text(script, encoding="utf-8")
            proc = subprocess.run(["node", str(js_file)], capture_output=True, text=True, timeout=3.0)
            if proc.returncode != 0:
                err = proc.stderr.strip().splitlines()[-1] if proc.stderr else "Node execution failed"
                return "BROKEN", [err]

    return ("DEPRECATED" if reasons else "FRESH"), reasons


def audit_java_record(record: Dict) -> Tuple[str, List[str]]:
    code = record.get("full_code", "").strip()
    reasons: List[str] = []

    for bad in JAVA_DEPRECATED_TOKENS:
        if bad in code:
            reasons.append(f"Legacy/deprecated Java API detected: {bad}")

    if code.count("{") != code.count("}") or code.count("(") != code.count(")"):
        return "BROKEN", ["Unbalanced braces or parentheses"]

    return ("DEPRECATED" if reasons else "FRESH"), reasons


def audit_matlab_record(record: Dict) -> Tuple[str, List[str]]:
    code = record.get("full_code", "").strip()
    reasons: List[str] = []

    if not re.search(r"^\s*function\b", code, flags=re.MULTILINE):
        return "BROKEN", ["Missing `function` declaration"]

    for bad in MATLAB_DEPRECATED_TOKENS:
        if bad in code:
            reasons.append(f"Deprecated MATLAB/Octave function detected: {bad}")

    opens = len(re.findall(r"^\s*(function|if|for|while|switch|try|parfor)\b", code, flags=re.MULTILINE))
    ends = len(re.findall(r"^\s*end\b", code, flags=re.MULTILINE))
    if opens != ends:
        return "BROKEN", [f"Unbalanced MATLAB blocks: {opens} opens vs {ends} ends"]

    return ("DEPRECATED" if reasons else "FRESH"), reasons


def audit_multilang_record(record: Dict, valid_symbols: Optional[Set[str]] = None) -> Tuple[str, List[str]]:
    domain = record.get("domain", "python").lower()
    if domain in ("godot", "godot_4_7", "gdscript"):
        return audit_gdscript_record(record, valid_godot_symbols=valid_symbols)
    elif domain in ("web_js", "javascript", "js"):
        return audit_js_record(record)
    elif domain in ("java", "java_core"):
        return audit_java_record(record)
    elif domain in ("matlab", "matlab_sim", "octave"):
        return audit_matlab_record(record)
    raise ValueError(f"Unsupported domain for multilang auditor: {domain}")
