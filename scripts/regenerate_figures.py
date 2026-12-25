#!/usr/bin/env python
"""Rebuild the plots in ``figures/generated/`` by running the exercise solutions.

The solutions are the versioned source of these plots. (The figures printed in
the book are LaTeX/pgfplots files and are not touched.)

Usage:
    python scripts/regenerate_figures.py --list
    python scripts/regenerate_figures.py --chapter 6
    python scripts/regenerate_figures.py --chapter 6 --exercise 1
    python scripts/regenerate_figures.py              # everything; takes several minutes
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

from _common import ROOT, Exercise, find_exercises

FIGURES_DIR = ROOT / "figures" / "generated"


def makes_figures(exercise: Exercise) -> bool:
    solution = exercise.files["solution"]
    return solution.is_file() and "savefig(" in solution.read_text(encoding="utf-8")


def snapshot() -> dict[str, int]:
    """Relative path and modification time of every generated image."""
    return {
        path.relative_to(ROOT).as_posix(): path.stat().st_mtime_ns
        for path in FIGURES_DIR.rglob("*.png")
    }


def regenerate(exercise: Exercise, timeout: float) -> bool:
    """Run one solution and report the images it wrote. Returns True on success."""
    before = snapshot()
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
    label = f"{exercise.chapter}.{exercise.number} {exercise.name}"
    try:
        result = subprocess.run(
            [sys.executable, str(exercise.files["solution"])],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        print(f"FAIL {label}: no result after {timeout:.0f} s")
        return False
    if result.returncode != 0:
        last_line = (result.stderr.strip().splitlines() or ["no error message"])[-1]
        print(f"FAIL {label}: {last_line}")
        return False
    written = sorted(path for path, mtime in snapshot().items() if before.get(path) != mtime)
    if not written:
        print(f"FAIL {label}: the solution ran but wrote no image to figures/generated/")
        return False
    print(f"OK   {label}: {', '.join(written)}", flush=True)
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rebuild figures/generated/")
    parser.add_argument("--chapter", "-c", type=int, help="only this chapter")
    parser.add_argument("--exercise", "-e", type=int, help="only this exercise number")
    parser.add_argument("--list", action="store_true", help="list the solutions, run nothing")
    parser.add_argument("--timeout", type=float, default=300, help="seconds per solution")
    args = parser.parse_args(argv)

    exercises = [e for e in find_exercises(chapter=args.chapter, number=args.exercise)]
    exercises = [e for e in exercises if makes_figures(e)]
    if not exercises:
        print("No solution with a figure matches this selection.")
        return 1
    if args.list:
        for e in exercises:
            print(f"{e.chapter}.{e.number} {e.name}")
        return 0

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    failed = sum(not regenerate(e, args.timeout) for e in exercises)
    print(f"\n{len(exercises) - failed} succeeded, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
