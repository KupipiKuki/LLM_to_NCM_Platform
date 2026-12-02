"""
Unified Dataset Freshness Auditor & Release Reviser (llama.cpp default):
- Audits Python (AST + `-W error::DeprecationWarning`) and multi-language records
  (Godot 4.7, JS, Java, MATLAB/Octave).
- Revises flagged records using grounded release docs via local `llama.cpp`
  (`http://127.0.0.1:8080/v1`) or hosted OpenAI-compatible APIs.
- Re-verifies every revised candidate before saving; logs quarantined items to
  `quarantine.jsonl` and optionally `ncm_knowledge.db`.
"""
import argparse
import ast
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from .multilang_auditors import audit_multilang_record
from runtime.telemetry.knowledge_db import NCMKnowledgeDB


REVISION_SYSTEM_PROMPT = """You are a precise code-migration engineer updating NCM training datasets to match current release documentation.
Rules:
1. Replace deprecated APIs, arguments, and types using ONLY the provided Current Release Documentation.
2. Preserve the exact algorithmic intent and keep the function standalone (4 to 40 lines).
3. Update `header`, `full_code`, and `unit_tests` together so all assertions pass on the current release.
4. Return strictly valid JSON with keys: "header", "full_code", "unit_tests", "migration_notes".
"""


def audit_python_record(
    record: Dict,
    deprecated_symbols: Set[str],
    valid_release_symbols: Optional[Set[str]] = None,
    run_strict_deprecation_check: bool = True,
    timeout_sec: float = 5.0,
) -> Tuple[str, List[str]]:
    full_code = record.get("full_code", "")
    tests = record.get("unit_tests", [])
    reasons: List[str] = []

    if not full_code.strip():
        return "BROKEN", ["Empty full_code"]

    try:
        tree = ast.parse(full_code)
    except SyntaxError as e:
        return "BROKEN", [f"SyntaxError: {e}"]

    used_symbols = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used_symbols.add(node.id)
        elif isinstance(node, ast.Attribute):
            used_symbols.add(node.attr)
            if isinstance(node.value, ast.Name):
                used_symbols.add(f"{node.value.id}.{node.attr}")

    flagged_deprecated = used_symbols.intersection(deprecated_symbols)
    if flagged_deprecated:
        reasons.append(f"Deprecated symbols found: {sorted(flagged_deprecated)}")

    if valid_release_symbols:
        aliases = set(record.get("library_aliases", []))
        if aliases:
            unknown_attrs = {
                n.attr
                for n in ast.walk(tree)
                if isinstance(n, ast.Attribute)
                and isinstance(n.value, ast.Name)
                and n.value.id in aliases
                and n.attr not in valid_release_symbols
            }
            if unknown_attrs:
                reasons.append(f"Symbols absent from current release docs: {sorted(unknown_attrs)}")

    if run_strict_deprecation_check and not reasons and tests:
        test_script = full_code + "\n" + "\n".join(tests)
        try:
            proc = subprocess.run(
                [sys.executable, "-W", "error::DeprecationWarning", "-c", test_script],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            if proc.returncode != 0:
                stderr_lines = proc.stderr.strip().splitlines()
                err = stderr_lines[-1] if stderr_lines else "Execution error"
                status = "DEPRECATED" if "DeprecationWarning" in proc.stderr else "BROKEN"
                reasons.append(err)
                return status, reasons
        except subprocess.TimeoutExpired:
            return "BROKEN", [f"TimeoutError: execution exceeded {timeout_sec}s"]

    return ("DEPRECATED" if reasons else "FRESH"), reasons


def audit_record_by_domain(
    record: Dict,
    domain: str,
    deprecated_symbols: Set[str],
    valid_release_symbols: Optional[Set[str]] = None,
    run_strict_deprecation_check: bool = True,
) -> Tuple[str, List[str]]:
    dom = (domain or record.get("domain", "python")).lower()
    if dom in ("python", "core", "data", "scimath", "grid", "python_core", "python_data", "python_ncm"):
        return audit_python_record(
            record,
            deprecated_symbols=deprecated_symbols,
            valid_release_symbols=valid_release_symbols,
            run_strict_deprecation_check=run_strict_deprecation_check,
        )
    rec_copy = dict(record)
    rec_copy["domain"] = dom
    return audit_multilang_record(rec_copy, valid_symbols=valid_release_symbols)


def call_openai_compatible_reviser(
    record: Dict,
    reasons: List[str],
    release_doc_snippet: str,
    model: str = "qwen2.5-coder:14b",
    base_url: str = "http://127.0.0.1:8080/v1",
    api_key: str = "local-no-key-required",
    timeout_sec: float = 60.0,
) -> Dict:
    user_payload = (
        f"### Audit Findings\n{json.dumps(reasons)}\n\n"
        f"### Current Release Documentation & Migration Reference\n{release_doc_snippet}\n\n"
        f"### Outdated Dataset Record\n"
        f"Header:\n{record.get('header', '')}\n\n"
        f"Full Code:\n{record.get('full_code', '')}\n\n"
        f"Unit Tests:\n{json.dumps(record.get('unit_tests', []))}"
    )

    body = json.dumps({
        "model": model,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": REVISION_SYSTEM_PROMPT},
            {"role": "user", "content": user_payload},
        ],
    }).encode("utf-8")

    url = f"{base_url.rstrip('/')}/chat/completions"
    req = urllib.request.Request(
        url=url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    is_local = any(h in url for h in ("127.0.0.1", "localhost", "::1"))
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if is_local else urllib.request.build_opener()
    with opener.open(req, timeout=timeout_sec) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        return json.loads(content)


def audit_only_jsonl(
    input_jsonl: Path,
    domain: str = "python",
    deprecated_symbols: Optional[Set[str]] = None,
    valid_release_symbols: Optional[Set[str]] = None,
    run_strict_deprecation_check: bool = True,
) -> Dict[str, int]:
    dep_set = deprecated_symbols or set()
    stats = {"total": 0, "fresh": 0, "deprecated": 0, "broken": 0}
    with open(input_jsonl, "r", encoding="utf-8") as fin:
        for idx, line in enumerate(fin, start=1):
            if not line.strip():
                continue
            stats["total"] += 1
            rec = json.loads(line)
            status, reasons = audit_record_by_domain(
                rec,
                domain=domain,
                deprecated_symbols=dep_set,
                valid_release_symbols=valid_release_symbols,
                run_strict_deprecation_check=run_strict_deprecation_check,
            )
            stats[status.lower()] += 1
            if status != "FRESH":
                print(f"[Line {idx}] {status}: {reasons}")
    print(f"Audit Summary: {stats}")
    return stats


def revise_dataset_jsonl(
    input_jsonl: Path,
    output_jsonl: Path,
    quarantine_jsonl: Path,
    release_doc_snippet: str,
    deprecated_symbols: Set[str],
    domain: str = "python",
    valid_release_symbols: Optional[Set[str]] = None,
    model: str = "qwen2.5-coder:14b",
    base_url: str = "http://127.0.0.1:8080/v1",
    api_key: Optional[str] = None,
    max_attempts: int = 2,
    knowledge_db_path: Optional[Path] = None,
) -> Dict[str, int]:
    resolved_key = api_key or os.getenv("LLM_API_KEY", "local-no-key")
    stats = {"fresh": 0, "revised_ok": 0, "quarantined": 0}
    kdb = NCMKnowledgeDB(knowledge_db_path) if knowledge_db_path else None

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    quarantine_jsonl.parent.mkdir(parents=True, exist_ok=True)

    with (
        open(input_jsonl, "r", encoding="utf-8") as fin,
        open(output_jsonl, "w", encoding="utf-8") as fout,
        open(quarantine_jsonl, "w", encoding="utf-8") as fquar,
    ):
        for line in fin:
            if not line.strip():
                continue
            rec = json.loads(line)
            rec_domain = rec.get("domain", domain)
            status, reasons = audit_record_by_domain(
                rec,
                domain=rec_domain,
                deprecated_symbols=deprecated_symbols,
                valid_release_symbols=valid_release_symbols,
            )

            if status == "FRESH":
                fout.write(json.dumps(rec) + "\n")
                stats["fresh"] += 1
                continue

            upgraded = None
            for _ in range(max_attempts):
                try:
                    candidate = call_openai_compatible_reviser(
                        record=rec,
                        reasons=reasons,
                        release_doc_snippet=release_doc_snippet,
                        model=model,
                        base_url=base_url,
                        api_key=resolved_key,
                    )
                    new_status, new_reasons = audit_record_by_domain(
                        candidate,
                        domain=rec_domain,
                        deprecated_symbols=deprecated_symbols,
                        valid_release_symbols=valid_release_symbols,
                    )
                    if new_status == "FRESH":
                        upgraded = candidate
                        break
                    reasons = new_reasons
                except Exception as exc:
                    reasons = [f"Revision call error: {exc}"]

            if upgraded:
                upgraded["domain"] = rec_domain
                fout.write(json.dumps(upgraded) + "\n")
                stats["revised_ok"] += 1
            else:
                rec["audit_failures"] = reasons
                fquar.write(json.dumps(rec) + "\n")
                stats["quarantined"] += 1
                if kdb is not None:
                    kdb.log_frontier_question(
                        domain=rec_domain,
                        header=rec.get("header", ""),
                        reason="; ".join(reasons),
                        source="freshness_quarantine",
                    )

    print(f"Dataset Revision Complete: {stats}")
    return stats


def main():
    parser = argparse.ArgumentParser(description="Audit and revise NCM datasets against current release docs.")
    parser.add_argument("--mode", choices=["audit", "revise"], default="audit")
    parser.add_argument("--domain", type=str, default="python")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str)
    parser.add_argument("--quarantine", type=str, default="quarantine.jsonl")
    parser.add_argument("--docs", type=str)
    parser.add_argument("--release-spec", type=str)
    parser.add_argument("--deprecated", type=str, default="")
    parser.add_argument("--model", type=str, default="qwen2.5-coder:14b")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8080/v1")
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--knowledge-db", type=str, default=None)
    args = parser.parse_args()

    dep_set = {s.strip() for s in args.deprecated.split(",") if s.strip()}
    valid_syms = None
    if args.release_spec:
        spec_data = json.loads(Path(args.release_spec).read_text(encoding="utf-8"))
        valid_syms = set(spec_data.get("symbols", {}).keys())

    if args.mode == "audit":
        audit_only_jsonl(
            Path(args.input),
            domain=args.domain,
            deprecated_symbols=dep_set,
            valid_release_symbols=valid_syms,
        )
    else:
        if not args.output or not args.docs:
            raise ValueError("--output and --docs are required when --mode revise is selected")
        doc_text = Path(args.docs).read_text(encoding="utf-8")
        revise_dataset_jsonl(
            input_jsonl=Path(args.input),
            output_jsonl=Path(args.output),
            quarantine_jsonl=Path(args.quarantine),
            release_doc_snippet=doc_text,
            deprecated_symbols=dep_set,
            domain=args.domain,
            valid_release_symbols=valid_syms,
            model=args.model,
            base_url=args.base_url,
            api_key=args.api_key,
            knowledge_db_path=Path(args.knowledge_db) if args.knowledge_db else None,
        )


if __name__ == "__main__":
    main()
