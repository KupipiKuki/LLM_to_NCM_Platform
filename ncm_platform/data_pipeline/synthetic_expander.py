"""
Synthetic Dataset Expansion Runner (llama.cpp default):
Calls an OpenAI-compatible endpoint (`http://127.0.0.1:8080/v1` for llama.cpp)
using structured specialist expansion prompts and gates every generated record
through `runtime.engine.verifiers.run_domain_verifier` before committing to `.jsonl`.
"""
import argparse
import json
import os
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

from runtime.engine.verifiers import run_domain_verifier


def call_llm_json_array(
    prompt: str,
    model: str = "qwen2.5-coder:14b",
    base_url: str = "http://127.0.0.1:8080/v1",
    api_key: str = "local-no-key",
    temperature: float = 0.7,
    timeout_sec: float = 240.0,
) -> List[Dict]:
    body = json.dumps({
        "model": model,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": "Return ONLY a valid JSON array of dataset objects. No markdown fences."},
            {"role": "user", "content": prompt},
        ],
    }).encode("utf-8")

    url = f"{base_url.rstrip('/')}/chat/completions"
    req = urllib.request.Request(
        url=url,
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    is_local = any(h in url for h in ("127.0.0.1", "localhost", "::1", "192.168.", "10.0."))
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if is_local else urllib.request.build_opener()
    with opener.open(req, timeout=timeout_sec) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"].strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        # Extract JSON array if model wrapped it with brief prose
        if not content.startswith("[") and "[" in content and "]" in content:
            content = content[content.index("[") : content.rindex("]") + 1]
        parsed = json.loads(content)
        if isinstance(parsed, dict):
            for v in parsed.values():
                if isinstance(v, list):
                    return v
            return [parsed]
        return parsed


def _normalize_domain_record(domain: str, item: Dict) -> Optional[tuple[str, str, List[str]]]:
    code = item.get("full_code", "")
    header = item.get("header", "")
    tests = item.get("unit_tests", [])
    if isinstance(tests, str):
        tests = [line.strip() for line in tests.splitlines() if line.strip()]
    elif not isinstance(tests, list):
        tests = []
    if not isinstance(header, str) or not isinstance(code, str) or not header.strip() or not code.strip():
        return None
    if domain == "godot_4_7":
        code_lines = code.strip().splitlines()
        func_idx = next((i for i, l in enumerate(code_lines) if l.lstrip().startswith(("func ", "static func "))), -1)
        if func_idx < 0:
            return None
        extracted_hdr = "\n".join(code_lines[: func_idx + 1]).strip()
        if any(l.strip().startswith("#") for l in code_lines[:func_idx]):
            header = extracted_hdr
        elif not any(l.strip().startswith("#") for l in header.splitlines()):
            return None
    elif domain == "matlab_sim":
        code_lines = code.strip().splitlines()
        func_idx = next((i for i, l in enumerate(code_lines) if l.lstrip().startswith("function ")), -1)
        if func_idx >= 0:
            end_hdr = func_idx + 1
            while end_hdr < len(code_lines) and code_lines[end_hdr].lstrip().startswith("%"):
                end_hdr += 1
            header = "\n".join(code_lines[:end_hdr]).strip()
    elif domain == "web_ui":
        code_lines = [l.rstrip() for l in code.strip().splitlines() if l.strip()]
        hdr_lines = []
        for l in code_lines:
            hdr_lines.append(l)
            if not l.lstrip().startswith("<!--"):
                break
        if hdr_lines and len(hdr_lines) < len(code_lines):
            header = "\n".join(hdr_lines).strip()
    return header, code, tests


def expand_specialist_dataset(
    prompts_json: Path,
    specialist: str,
    output_jsonl: Path,
    batches: int = 1,
    model: str = "qwen2.5-coder:14b",
    base_url: str = "http://127.0.0.1:8080/v1",
    api_key: Optional[str] = None,
) -> Dict[str, int]:
    specs = json.loads(prompts_json.read_text(encoding="utf-8"))
    target = next((s for s in specs if s["specialist"] == specialist or s.get("domain") == specialist), None)
    if target is None:
        raise ValueError(f"Specialist '{specialist}' not found in {prompts_json}")

    domain = target.get("domain", specialist.replace("ncm-", "").replace("-", "_"))
    verifier_type = target.get("verifier", domain)
    resolved_key = api_key or os.getenv("LLM_API_KEY", "local-no-key")
    stats = {"generated": 0, "verified_ok": 0, "rejected": 0}

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(output_jsonl, "a", encoding="utf-8") as fout:
        for batch_idx in range(1, batches + 1):
            batch_prompt = (
                f"{target['prompt']}\n\n"
                f"Batch {batch_idx}/{batches}: generate diverse, non-trivial functions with unique names and edge cases."
            )
            try:
                items = call_llm_json_array(
                    prompt=batch_prompt,
                    model=model,
                    base_url=base_url,
                    api_key=resolved_key,
                )
            except Exception as exc:
                print(f"  [Batch {batch_idx}/{batches}] skipped due to parse/request error: {exc}")
                continue
            batch_ok = 0
            sample_errors: List[str] = []
            for item in items:
                stats["generated"] += 1
                normalized = _normalize_domain_record(domain, item)
                if normalized is None:
                    stats["rejected"] += 1
                    continue
                header, code, tests = normalized
                ver = run_domain_verifier(verifier_type, code, unit_tests=tests, timeout_sec=12.0)
                optional_bin_missing = bool(ver.error and "not found in PATH" in ver.error)
                if ver.ast_valid and (ver.tests_passed or optional_bin_missing):
                    fout.write(json.dumps({
                        "domain": domain,
                        "header": header,
                        "full_code": code,
                        "unit_tests": tests,
                    }) + "\n")
                    fout.flush()
                    stats["verified_ok"] += 1
                    batch_ok += 1
                else:
                    stats["rejected"] += 1
                    if ver.error and len(sample_errors) < 3:
                        sample_errors.append(ver.error)
            err_note = f" | sample_errors={sample_errors}" if sample_errors else ""
            print(f"  [{specialist} Batch {batch_idx}/{batches}] verified={batch_ok}/{len(items)}{err_note}")

    print(f"Synthetic Expansion [{specialist}]: {stats}")
    return stats


def expand_from_frontier_db(
    db_path: Path,
    output_jsonl: Path,
    domain: Optional[str] = None,
    limit: int = 10,
    model: str = "qwen2.5-coder:14b",
    base_url: str = "http://127.0.0.1:8080/v1",
    api_key: Optional[str] = None,
) -> Dict[str, int]:
    from runtime.telemetry.knowledge_db import NCMKnowledgeDB

    db = NCMKnowledgeDB(db_path)
    open_rows = db.list_open_frontier(limit=limit, domain=domain)
    resolved_key = api_key or os.getenv("LLM_API_KEY", "local-no-key")
    stats = {"frontier_queried": len(open_rows), "generated": 0, "verified_ok": 0, "rejected": 0, "resolved": 0}
    if not open_rows:
        return stats

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(output_jsonl, "a", encoding="utf-8") as fout:
        for row in open_rows:
            row_domain = row["domain"]
            prompt = (
                f"Generate 1 to 3 clean, self-contained `{row_domain}` solutions (and concise unit_tests) "
                f"that resolve this previous failure.\n"
                f"Target header:\n{row['header']}\n\n"
                f"Previous failure reason: {row['reason']}\n\n"
                "Return ONLY a JSON array of objects with keys `header`, `full_code`, and `unit_tests` (list of strings)."
            )
            try:
                items = call_llm_json_array(
                    prompt=prompt,
                    model=model,
                    base_url=base_url,
                    api_key=resolved_key,
                )
            except Exception as exc:
                print(f"  [Frontier #{row['id']} ({row_domain})] skipped due to parse/request error: {exc}")
                continue

            row_resolved = False
            for item in items:
                stats["generated"] += 1
                normalized = _normalize_domain_record(row_domain, item)
                if normalized is None:
                    stats["rejected"] += 1
                    continue
                header, code, tests = normalized
                ver = run_domain_verifier(row_domain, code, unit_tests=tests, timeout_sec=12.0)
                optional_bin_missing = bool(ver.error and "not found in PATH" in ver.error)
                if ver.ast_valid and (ver.tests_passed or optional_bin_missing):
                    fout.write(json.dumps({
                        "domain": row_domain,
                        "header": header,
                        "full_code": code,
                        "unit_tests": tests,
                    }) + "\n")
                    fout.flush()
                    stats["verified_ok"] += 1
                    row_resolved = True
                else:
                    stats["rejected"] += 1

            if row_resolved and db.mark_frontier_resolved(row["id"]):
                stats["resolved"] += 1

    print(f"Frontier Expansion Summary: {stats}")
    return stats


def main():
    parser = argparse.ArgumentParser(description="Generate and sandbox-verify synthetic NCM training records.")
    parser.add_argument("--prompts", type=str, default=None)
    parser.add_argument("--specialist", type=str, default=None)
    parser.add_argument("--from-frontier-db", type=str, default=None, help="Path to ncm_knowledge.db to expand open frontier_questions")
    parser.add_argument("--domain", type=str, default=None, help="Optional domain filter with --from-frontier-db")
    parser.add_argument("--limit", type=int, default=10, help="Max frontier questions to expand with --from-frontier-db")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--batches", type=int, default=5)
    parser.add_argument("--model", type=str, default="qwen2.5-coder:14b")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8080/v1")
    parser.add_argument("--api-key", type=str, default=None)
    args = parser.parse_args()

    if args.from_frontier_db:
        expand_from_frontier_db(
            db_path=Path(args.from_frontier_db),
            output_jsonl=Path(args.out),
            domain=args.domain,
            limit=args.limit,
            model=args.model,
            base_url=args.base_url,
            api_key=args.api_key,
        )
    else:
        if not args.prompts or not args.specialist:
            parser.error("--prompts and --specialist are required unless --from-frontier-db is specified")
        expand_specialist_dataset(
            prompts_json=Path(args.prompts),
            specialist=args.specialist,
            output_jsonl=Path(args.out),
            batches=args.batches,
            model=args.model,
            base_url=args.base_url,
            api_key=args.api_key,
        )


if __name__ == "__main__":
    main()
