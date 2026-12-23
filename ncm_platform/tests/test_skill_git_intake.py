import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from data_pipeline.stage_skill_examples import stage_examples


def test_intake_uses_pinned_commit_even_with_a_modified_checkout(tmp_path: Path) -> None:
    skill = tmp_path / "skill"
    skill.mkdir()
    git = ["git", "-C", str(skill), "-c", "core.autocrlf=false"]
    subprocess.run([*git, "init", "-q"], check=True)
    source = skill / "example.py"
    blob = b"def result():\n    return 1\n"
    source.write_bytes(blob)
    subprocess.run([*git, "add", "example.py"], check=True)
    subprocess.run(
        [*git, "-c", "user.name=Skill Fixture", "-c", "user.email=fixture@example.invalid",
         "commit", "-qm", "Pin fixture"],
        check=True,
    )
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    source.write_bytes(b"def result():\r\n    return 2\r\n")
    selection = tmp_path / "selection.json"
    spec = {
        "schema_version": 1,
        "repository": "skill-fixture",
        "revision": revision,
        "target_version": "Python fixture",
        "entries": [{
            "id": "one",
            "path": "example.py",
            "sha256": hashlib.sha256(blob).hexdigest(),
            "use": "training_candidate",
            "evidence_level": "Example-only",
            "execution_status": "inspected-only",
            "rights_disposition": "fixture",
            "domain": "grid",
            "header": "def result():",
            "lineage_group": "fixture",
        }],
    }
    selection.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version 2"):
        stage_examples(selection, skill, tmp_path / "new-intake")
    with pytest.raises(ValueError, match="source SHA-256 mismatch"):
        stage_examples(selection, skill, tmp_path / "working", legacy_replay=True)
    output = tmp_path / "pinned"
    manifest = stage_examples(selection, skill, output, from_git=True, legacy_replay=True)
    row = json.loads((output / "candidates.jsonl").read_bytes())
    assert manifest["revision"] == revision
    assert row["full_code"] == blob.decode("utf-8")

    spec["revision"] = subprocess.check_output([*git, "rev-parse", "HEAD^{tree}"], text=True).strip()
    selection.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(ValueError, match="revision must identify a Git commit"):
        stage_examples(selection, skill, tmp_path / "invalid", from_git=True, legacy_replay=True)
    assert not (tmp_path / "invalid").exists()
