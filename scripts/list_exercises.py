#!/usr/bin/env python
"""List the exercises in ``topics/``.

Usage:
    python scripts/list_exercises.py
    python scripts/list_exercises.py --chapter 3
    python scripts/list_exercises.py --format json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys

from _common import ROOT, Exercise, find_exercises


def as_row(exercise: Exercise) -> dict[str, object]:
    return {
        "chapter": exercise.chapter,
        "exercise": exercise.number,
        "topic": exercise.topic,
        "name": exercise.name,
        "extra": exercise.is_extra,
        "complete": not exercise.missing,
        "path": exercise.path.relative_to(ROOT).as_posix(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="List the exercises")
    parser.add_argument("--chapter", "-c", type=int, help="only this chapter")
    parser.add_argument("--format", "-f", choices=["table", "json", "csv"], default="table")
    parser.add_argument("--incomplete-only", action="store_true", help="only unfinished folders")
    args = parser.parse_args(argv)

    rows = [as_row(e) for e in find_exercises(chapter=args.chapter)]
    if args.incomplete_only:
        rows = [row for row in rows if not row["complete"]]

    if args.format == "json":
        print(json.dumps(rows, indent=2))
    elif args.format == "csv":
        fields = ["chapter", "exercise", "topic", "name", "extra", "complete", "path"]
        writer = csv.DictWriter(sys.stdout, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    else:
        print(f"{'Exercise':<9} {'Name':<36} {'Files':<8} Path")
        print("-" * 110)
        for row in rows:
            label = f"{row['chapter']}.{row['exercise']}" + (" *" if row["extra"] else "")
            files = "ok" if row["complete"] else "MISSING"
            print(f"{label:<9} {row['name']:<36} {files:<8} {row['path']}")
        print(f"\nTotal: {len(rows)} exercises (* = repository extra, not in the book)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
