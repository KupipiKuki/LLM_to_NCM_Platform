"""Replay Wave 3 compiler and runtime controls, without loading an NCM model."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def command_output(command):
    result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=20)
    return (result.stdout.strip() or result.stderr.strip()).splitlines()[0]


def inspect_tool(path, *version_args):
    with path.open("rb") as file:
        checksum = hashlib.sha256()
        for block in iter(lambda: file.read(1024 * 1024), b""):
            checksum.update(block)
    return {
        "path": str(path), "version": command_output([str(path), *version_args]),
        "sha256": checksum.hexdigest(),
    }


def run(research, jdk_bin, octave, godot):
    pkg = research / "ncm_platform"
    git = ["git", "-C", str(research)]
    head = command_output([*git, "rev-parse", "HEAD"])
    verifier_path = pkg / "runtime/engine/verifiers.py"
    source_digest = hashlib.sha256(verifier_path.read_bytes()).hexdigest()
    sys.path.insert(0, str(pkg))
    os.chdir(pkg)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["PATH"] = os.pathsep.join((str(jdk_bin), str(octave.parent), os.environ.get("PATH", "")))
    os.environ["NCM_GODOT_HEADLESS"] = "1"
    os.environ["NCM_GODOT_BIN"] = str(godot)
    from runtime.engine import verifiers

    if Path(verifiers.__file__).resolve() != verifier_path.resolve():
        raise ValueError("Expected the research worktree verifier")
    for name, path in (("java", jdk_bin / "java.exe"), ("javac", jdk_bin / "javac.exe"), ("octave-cli", octave)):
        resolved = shutil.which(name)
        if not resolved or Path(resolved).resolve() != path.resolve():
            raise ValueError(f"{name} did not resolve to the pinned executable")

    tools = {
        "jdk": inspect_tool(jdk_bin / "javac.exe", "-version"),
        "java": inspect_tool(jdk_bin / "java.exe", "-version"),
        "octave": inspect_tool(octave, "--no-init-file", "--no-site-file", "--version"),
        "godot": inspect_tool(godot, "--headless", "--version"),
    }
    controls = {}

    def check(name, verifier, code, tests, ast_valid, passed, error_contains=None):
        result = verifiers.run_domain_verifier(verifier, code, unit_tests=tests, timeout_sec=15)
        matches_error = error_contains is None or error_contains.lower() in (result.error or "").lower()
        controls[name] = {
            **asdict(result), "expected_ast_valid": ast_valid, "expected_pass": passed,
            "matched_expectation": result.ast_valid == ast_valid and result.tests_passed == passed,
            "diagnostic_ok": matches_error,
        }

    java = "public static int square(int value) { return value * value; }"
    java_test = ["assert square(4) == 16;"]
    check("java_exec", "java_core", java, java_test, True, True)
    check("java_wrong_result", "java_core", java.replace("value * value", "value"), java_test, True, False, "AssertionError")
    check("java_invalid_type", "java_core", java.replace("value * value", '"invalid"'), java_test, False, False, "error:")

    matlab = "function y = square_scalar(x)\n  y = x * x;\nend\n"
    matlab_test = ["assert(isequal(square_scalar(3), 9))"]
    check("octave_exec", "matlab_sim", matlab, matlab_test, True, True)
    check("octave_wrong_result", "matlab_sim", matlab.replace("x * x", "x"), matlab_test, True, False, "assert")

    script = "func squared_length(offset: Vector2) -> float:\n    return offset.length_squared()\n"
    bad_script = script.replace("    return", '    var bad: Vector2 = "invalid"\n    return')
    check("godot_compile", "gdscript_static_headless", script, [], True, True)
    check("godot_invalid_type", "gdscript_static_headless", bad_script, [], False, False, "parse error")
    os.environ["NCM_GODOT_HEADLESS"] = "0"
    check("godot_static_only_countercontrol", "gdscript_static_headless", bad_script, [], True, True)
    os.environ["NCM_GODOT_HEADLESS"] = "1"
    with tempfile.TemporaryDirectory(prefix="ncm-wave3-missing-") as scratch:
        os.environ["NCM_GODOT_BIN"] = str(Path(scratch) / "missing-godot.exe")
        check("godot_missing_executable", "gdscript_static_headless", script, [], False, False, "GodotHeadlessUnavailable")

    if (command_output([*git, "rev-parse", "HEAD"]) != head or
            hashlib.sha256(verifier_path.read_bytes()).hexdigest() != source_digest):
        raise ValueError("Research worktree changed during the preflight")
    return {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "research_commit": head, "verifier_sha256": source_digest,
        "verifier_source": str(verifier_path), "tools": tools, "controls": controls,
        "all_ok": all(row["matched_expectation"] for row in controls.values()),
        "diagnostics_ok": all(row["diagnostic_ok"] for row in controls.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("research-root", "jdk-bin", "octave", "godot", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    research = args.research_root.resolve(strict=True)
    target = args.out.resolve()
    if target.exists() or target.is_relative_to(research):
        parser.error("Use a new output file outside the research worktree")
    with tempfile.TemporaryDirectory(prefix="ncm-wave3-preflight-") as scratch:
        os.environ.update(APPDATA=scratch, LOCALAPPDATA=scratch)
        report = run(research, args.jdk_bin.resolve(strict=True), args.octave.resolve(strict=True),
                     args.godot.resolve(strict=True))
    with target.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(json.dumps(report, indent=2))
    return 0 if report["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
