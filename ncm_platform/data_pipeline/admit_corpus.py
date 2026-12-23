"""Freeze contract-verified library and Dataset Harvester examples for NCM training."""

import argparse
import json
from pathlib import Path

from training.specialist_factory import promote_and_freeze_corpus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skill-rows", type=Path, action="append", default=[])
    parser.add_argument("--harvester-rows", type=Path)
    parser.add_argument("--approved-source", action="append", default=[], help="Corpus Architect approved dataset ID")
    parser.add_argument("--holdout", type=Path, action="append", default=[])
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.skill_rows and not args.harvester_rows:
        parser.error("provide reviewed skill or Harvester rows")
    if args.harvester_rows and not args.approved_source:
        parser.error("Harvester rows require the approved contributor IDs")
    try:
        if args.harvester_rows and not args.harvester_rows.is_file():
            raise ValueError(f"Harvester rows file not found: {args.harvester_rows}")
        for path in args.holdout:
            if not path.is_file():
                raise ValueError(f"Holdout file not found: {path}")
        rows = [
            json.loads(line) for path in args.skill_rows
            for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        manifest = promote_and_freeze_corpus(
            args.harvester_rows, rows, args.holdout, args.out,
            allowed_harvester_sources=set(args.approved_source), tokenizer_path=args.tokenizer,
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"corpus admission: {exc}\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
