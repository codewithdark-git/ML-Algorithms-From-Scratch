#!/usr/bin/env python
"""Check that all 89 exercises are present exactly once and have all their files.

Usage:
    python scripts/check_exercise_coverage.py
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

from _common import (
    EXERCISES_PER_CHAPTER,
    REPOSITORY_EXTRAS,
    TOPICS_DIR,
    TOTAL_EXERCISES,
    find_exercises,
)


def check_coverage(topics_dir: Path = TOPICS_DIR) -> list[str]:
    """Return one message per problem; an empty list means full coverage."""
    exercises = find_exercises(topics_dir)
    errors = [f"{e.path}: missing {name}" for e in exercises for name in e.missing]

    seen = Counter((e.chapter, e.number) for e in exercises)
    expected = {(ch, n) for ch, count in EXERCISES_PER_CHAPTER.items() for n in range(1, count + 1)}
    errors += [f"Exercise {ch}.{n} exists {k} times" for (ch, n), k in seen.items() if k > 1]
    errors += [f"Exercise {ch}.{n} is missing" for ch, n in sorted(expected - set(seen))]
    errors += [f"Exercise {ch}.{n} is not expected" for ch, n in sorted(set(seen) - expected)]
    return errors


def main() -> int:
    errors = check_coverage()
    if errors:
        print(f"FAILED: {len(errors)} problem(s)")
        for error in errors:
            print(f"  - {error}")
        return 1
    extras = len(REPOSITORY_EXTRAS)
    print(
        f"OK: {TOTAL_EXERCISES} exercises "
        f"({TOTAL_EXERCISES - extras} in the book, {extras} repository extras)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
