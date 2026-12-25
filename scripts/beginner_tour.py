#!/usr/bin/env python
"""Guided tour of five starter exercises, one from each of Chapters 3 to 7.

Usage:
    python scripts/beginner_tour.py
    python scripts/beginner_tour.py --yes    # run every starter without asking
"""

from __future__ import annotations

import argparse
import subprocess
import sys

from _common import ROOT, find_exercises, use_utf8_output

STOPS = [
    (3, 1, "one loop for batch, stochastic and mini-batch gradient descent"),
    (4, 1, "what a learning rate that is too large does to linear regression"),
    (5, 1, "a regression with a third feature"),
    (6, 1, "how the Ridge penalty shrinks the weights"),
    (7, 1, "how the decision threshold trades precision for recall"),
]
PREVIEW_LINES = 30


def visit(chapter: int, number: int, description: str, ask: bool) -> None:
    """Show the start of one starter file and offer to run it."""
    exercise = find_exercises(chapter=chapter, number=number)[0]
    folder = exercise.path.relative_to(ROOT).as_posix()
    print(f"\n{'=' * 60}\nExercise {chapter}.{number}: {exercise.name}")
    print(f"Topic: {description}\nFolder: {folder}\n{'=' * 60}")
    lines = exercise.files["starter"].read_text(encoding="utf-8").splitlines()
    for line_number, line in enumerate(lines[:PREVIEW_LINES], 1):
        print(f"{line_number:4}  {line}")
    if len(lines) > PREVIEW_LINES:
        print(f"      ... {len(lines) - PREVIEW_LINES} more lines")

    if ask and input("\nRun this starter? [Y/n]: ").strip().lower() in {"n", "no"}:
        return
    command = ["--chapter", str(chapter), "--exercise", str(number), "--variant", "starter"]
    print(flush=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "run_exercise.py"), *command])
    print("\nA starter stops at its first TODO until you fill it in. That is expected.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Guided tour of five starter exercises")
    parser.add_argument("--yes", "-y", action="store_true", help="do not ask before each run")
    args = parser.parse_args(argv)
    use_utf8_output()

    print("This tour shows five starter files, one each from Chapters 3 to 7.")
    try:
        for chapter, number, description in STOPS:
            visit(chapter, number, description, ask=not args.yes)
    except (EOFError, KeyboardInterrupt):
        print("\nTour stopped.")
        return 1

    print("\nWhat to do next:")
    print("  1. Edit topics/ch03_gradient_descent/exercises/ex01_unified_optimizer/starter.py")
    print("  2. python scripts/run_exercise.py --chapter 3 --exercise 1 --variant starter")
    print("  3. Compare: python scripts/run_exercise.py --chapter 3 --exercise 1 "
          "--variant solution")
    print("  4. Continue with Chapters 4 to 16; docs/LEARNING_PATHS.md shows the order.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
