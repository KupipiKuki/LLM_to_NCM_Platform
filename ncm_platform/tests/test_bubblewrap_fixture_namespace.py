"""Regression checks for the Python worker's candidate and fixture globals."""

import subprocess
import sys

import pytest

from benchmarks import wsl_sandboxed_evalplus


@pytest.mark.parametrize(
    ("candidate", "expected", "error"),
    [
        ("def answer():\n    return sqrt(81)", False, "NameError: name 'sqrt' is not defined"),
        ("from math import sqrt\ndef answer():\n    return sqrt(81)", True, None),
    ],
)
def test_fixture_import_does_not_supply_candidate_global(monkeypatch, candidate, expected, error):
    run = subprocess.run

    def run_worker(argv, **kwargs):
        # Run the exact worker payload locally so this test also runs without WSL.
        assert argv[-2] == "-c"
        return run([sys.executable, "-I", "-B", "-c", argv[-1]], **kwargs)

    monkeypatch.setattr(wsl_sandboxed_evalplus.subprocess, "run", run_worker)
    result = wsl_sandboxed_evalplus.verify_python_candidate_bwrap(
        candidate, ["from math import sqrt\nexpected = sqrt(81)", "assert answer() == expected"],
    )
    assert result["ast_valid"]
    assert result["tests_passed"] is expected
    assert result["error"] == error
