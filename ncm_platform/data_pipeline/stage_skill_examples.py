"""Stage explicitly selected skill evidence for corpus review without running it."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

if __package__ and __package__.startswith("ncm_platform."):
    from ..runtime.io_contract import VERSION, io_contract_digest, validate_io_contract, validate_training_io
else:
    from runtime.io_contract import VERSION, io_contract_digest, validate_io_contract, validate_training_io


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _required_text(record: dict, key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value


def _select_text(text: str, pointer: str) -> str:
    if not pointer:
        return text
    if not pointer.startswith("/") or re.search(r"~(?![01])", pointer):
        raise ValueError("selector must be an RFC 6901 JSON pointer")
    value = json.loads(text)
    for token in pointer[1:].split("/"):
        key = token.replace("~1", "/").replace("~0", "~")
        if isinstance(value, list):
            if not re.fullmatch(r"0|[1-9][0-9]*", key):
                raise ValueError(f"invalid JSON array index: {key!r}")
            value = value[int(key)]
        elif isinstance(value, dict):
            value = value[key]
        else:
            raise ValueError("selector traverses a JSON scalar")
    if not isinstance(value, str):
        raise ValueError("selector must resolve to a string")
    return value


def _git_read(root: Path, *args: str) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, check=False
    )
    if result.returncode:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"could not read pinned skill revision: {detail[:350]}")
    return result.stdout


def stage_examples(
    selection_path: Path, skill_root: Path, output: Path, *, from_git: bool = False,
    legacy_replay: bool = False,
) -> dict:
    """Produce an immutable-by-convention packet for Corpus Architect review."""
    selection_bytes = selection_path.read_bytes()
    selection = json.loads(selection_bytes)
    if not isinstance(selection, dict) or type(selection.get("schema_version")) is not int:
        raise ValueError("expected a versioned skill selection object")
    schema_version = selection["schema_version"]
    if schema_version != 2 and not (schema_version == 1 and legacy_replay):
        raise ValueError("new selections require schema_version 2; replay version 1 explicitly")
    repository = _required_text(selection, "repository")
    revision = _required_text(selection, "revision")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("revision must be a full Git commit SHA")
    target_version = _required_text(selection, "target_version")
    entries = selection.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("entries must be a non-empty list")

    root = skill_root.resolve(strict=True)
    if from_git and _git_read(root, "cat-file", "-t", revision).strip() != b"commit":
        raise ValueError("revision must identify a Git commit")
    inventory = []
    candidates = []
    seen_ids = set()
    seen_training_content = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("each entry must be an object")
        entry_id = _required_text(entry, "id")
        if entry_id in seen_ids:
            raise ValueError(f"duplicate entry id: {entry_id}")
        seen_ids.add(entry_id)
        relative = _required_text(entry, "path")
        source_path = Path(relative)
        if source_path.anchor or ".." in source_path.parts:
            raise ValueError(f"{entry_id}: expected a repository-relative path")
        if from_git:
            raw = _git_read(root, "cat-file", "blob", f"{revision}:{source_path.as_posix()}")
        else:
            resolved = (root / source_path).resolve(strict=True)
            if not resolved.is_relative_to(root) or not resolved.is_file():
                raise ValueError(f"{entry_id}: source must be a file inside the skill root")
            raw = resolved.read_bytes()
        sha256 = _digest(raw)
        if sha256 != _required_text(entry, "sha256"):
            raise ValueError(f"{entry_id}: source SHA-256 mismatch")
        use = _required_text(entry, "use")
        if use not in {"reference", "training_candidate"}:
            raise ValueError(f"{entry_id}: unknown use {use!r}")
        item = {
            "id": entry_id,
            "path": source_path.as_posix(),
            "sha256": sha256,
            "use": use,
            "evidence_level": _required_text(entry, "evidence_level"),
            "execution_status": _required_text(entry, "execution_status"),
            "rights_disposition": _required_text(entry, "rights_disposition"),
        }
        if schema_version == 2:
            contract = entry.get("io_contract")
            if use == "reference" and contract is None:
                item["io_context_reason"] = _required_text(entry, "io_context_reason")
            else:
                try:
                    validate_io_contract(contract)
                except ValueError as exc:
                    raise ValueError(f"{entry_id}: {exc}") from exc
                item["io_contract"] = contract
                item["io_contract_sha256"] = io_contract_digest(contract)
        inventory.append(item)
        if use == "reference":
            continue
        selector = entry.get("selector", "")
        if not isinstance(selector, str):
            raise ValueError(f"{entry_id}: selector must be a string")
        try:
            code = _select_text(raw.decode("utf-8"), selector).replace("\r\n", "\n")
        except (KeyError, IndexError, ValueError) as exc:
            raise ValueError(f"{entry_id}: cannot read source example: {exc}") from exc
        header = _required_text(entry, "header").replace("\r\n", "\n").rstrip()
        if not code.startswith(header + "\n") or not code[len(header):].strip():
            raise ValueError(f"{entry_id}: header must match complete leading lines and leave a body")
        code_sha256 = _digest(code.encode("utf-8"))
        if code_sha256 in seen_training_content:
            raise ValueError(f"{entry_id}: duplicate training content")
        seen_training_content.add(code_sha256)
        candidate = {
            "domain": _required_text(entry, "domain"),
            "header": header,
            "full_code": code,
            "source_dataset": repository,
            "sha": revision,
            "lineage_group": _required_text(entry, "lineage_group"),
            "rights_disposition": item["rights_disposition"],
            "skill_evidence": {**item, "selector": selector, "code_sha256": code_sha256},
        }
        if schema_version == 2:
            candidate["io_contract"] = item["io_contract"]
            validate_training_io(candidate, require_verified=False)
        candidates.append(candidate)

    rows = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in candidates).encode("utf-8")
    manifest = {
        "schema_version": schema_version,
        "status": "pending_corpus_review",
        "repository": repository,
        "revision": revision,
        "target_version": target_version,
        "selection_sha256": _digest(selection_bytes),
        "candidate_count": len(candidates),
        "candidates_sha256": _digest(rows),
        "entries": inventory,
    }
    if schema_version == 2:
        manifest["io_standard"] = VERSION
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".skill-intake-", dir=output.parent) as temp:
        packet = Path(temp) / "packet"
        packet.mkdir()
        (packet / "candidates.jsonl").write_bytes(rows)
        (packet / "manifest.json").write_bytes(
            (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        )
        output.mkdir()
        try:
            (packet / "candidates.jsonl").replace(output / "candidates.jsonl")
            (packet / "manifest.json").replace(output / "manifest.json")
        except OSError:
            (output / "candidates.jsonl").unlink(missing_ok=True)
            output.rmdir()
            raise
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--skill-root", type=Path, required=True)
    parser.add_argument("--from-git", action="store_true", help="read blobs from the selected commit")
    parser.add_argument("--legacy-replay", action="store_true", help="reproduce a historical version 1 selection")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        manifest = stage_examples(
            args.selection, args.skill_root, args.output, from_git=args.from_git,
            legacy_replay=args.legacy_replay,
        )
    except (UnicodeError, OSError, ValueError) as exc:
        parser.exit(1, f"skill intake: {exc}\n")
    print(f"Staged {manifest['candidate_count']} candidates for Corpus Architect review at {args.output}")


if __name__ == "__main__":
    main()
