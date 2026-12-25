#!/usr/bin/env python
"""Scaffold a new exercise folder with a README, starter, solution and test.

Existing files are never overwritten, so finished exercises are safe.

Usage:
    python scripts/new_exercise.py --chapter 10 --exercise 7 --title "Random Forest"

After writing the exercise, raise its chapter's count and the total in
``scripts/_common.py`` so that the coverage check expects it.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from _common import TOPICS_DIR, find_exercises

README = """\
# Exercise {chapter}.{number}: {title}

**Chapter:** {chapter} - {topic}
**Difficulty:** {difficulty}
**Path:** `{path}`

---

## Task Description

TODO: state the task.

---

## Learning Objectives

- TODO: one observable skill per line.

---

## Starter Guide

TODO: say what `starter.py` provides and what each TODO asks for.

### Run Commands

```bash
python scripts/run_exercise.py --chapter {chapter} --exercise {number} --variant starter
python scripts/run_exercise.py --chapter {chapter} --exercise {number} --variant solution
python -m pytest {path}/{test_name} -v
```

---

## Acceptance Criteria

- TODO: the checks and tolerances used in the test.

---

## Common Pitfalls

- TODO

---

## Further Exploration

- TODO (optional work)
"""

STARTER = '''\
"""Starter for Exercise {chapter}.{number}: {title}."""


def solve():
    """TODO: say what to compute and return."""
    # TODO: implement this function
    raise NotImplementedError("TODO: implement solve()")


def main() -> None:
    print(solve())


if __name__ == "__main__":
    main()
'''

SOLUTION = STARTER.replace("Starter for", "Solution for")

TEST = '''\
"""Tests for Exercise {chapter}.{number}: {title}."""

# The ``solution`` and ``starter`` fixtures come from topics/conftest.py. They load
# the files next to this test by path, so never write ``from solution import ...``.


def test_solution_is_correct(solution) -> None:
    raise AssertionError("TODO: check solution.solve() against a known answer")


def test_starter_is_importable(starter) -> None:
    assert starter.__doc__
'''


def scaffold(
    chapter: int, number: int, title: str, difficulty: str, topics_dir: Path = TOPICS_DIR
) -> list[Path]:
    """Create the missing files of one exercise and return their paths."""
    chapters = sorted(topics_dir.glob(f"ch{chapter:02d}_*"))
    if not chapters:
        raise ValueError(f"no topics folder for chapter {chapter}")
    slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
    if not slug:
        raise ValueError("the title must contain letters or digits")
    folder = chapters[0] / "exercises" / f"ex{number:02d}_{slug}"
    taken = [e.path for e in find_exercises(topics_dir, chapter, number) if e.path != folder]
    if taken:
        raise ValueError(f"exercise {chapter}.{number} already exists: {taken[0]}")

    test_name = f"test_ch{chapter:02d}_{folder.name}.py"
    fields = {
        "chapter": chapter,
        "number": number,
        "title": title,
        "difficulty": difficulty,
        "topic": chapters[0].name[5:].replace("_", " ").title(),
        "path": f"topics/{chapters[0].name}/exercises/{folder.name}",
        "test_name": test_name,
    }
    templates = {
        "README.md": README,
        "starter.py": STARTER,
        "solution.py": SOLUTION,
        test_name: TEST,
    }
    folder.mkdir(parents=True, exist_ok=True)
    created = []
    for name, template in templates.items():
        path = folder / name
        if not path.exists():
            path.write_text(template.format(**fields), encoding="utf-8")
            created.append(path)
    return created


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scaffold a new exercise")
    parser.add_argument("--chapter", "-c", type=int, required=True)
    parser.add_argument("--exercise", "-e", type=int, required=True)
    parser.add_argument("--title", "-t", required=True)
    parser.add_argument("--difficulty", choices=["Easy", "Medium", "Hard"], default="Medium")
    args = parser.parse_args(argv)
    try:
        created = scaffold(args.chapter, args.exercise, args.title, args.difficulty)
    except ValueError as error:
        print(f"Error: {error}")
        return 1
    for path in created:
        print(f"created {path}")
    if not created:
        print("Nothing to do: all four files already exist.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
