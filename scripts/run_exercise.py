#!/usr/bin/env python
"""Run the starter or the solution of one exercise.

Usage:
    python scripts/run_exercise.py --chapter 3 --exercise 1 --variant starter
    python scripts/run_exercise.py --chapter 3 --exercise 1 --variant solution

The file runs as ``__main__`` with the repository root as working directory, so
data paths such as ``data/raw/heart.csv`` resolve and figures are written to
``figures/generated/``. Figures are saved, not shown; add ``--show`` for windows.
"""

from __future__ import annotations

import argparse
import os
import runpy
import sys
import traceback

from _common import ROOT, find_exercises, use_utf8_output


def run_exercise(chapter: int, number: int, variant: str) -> int:
    """Run one exercise file. Returns 0 on success and 1 on any failure."""
    matches = find_exercises(chapter=chapter, number=number)
    if not matches:
        print(f"Error: there is no exercise {chapter}.{number}. See scripts/list_exercises.py.")
        return 1
    path = matches[0].files[variant]
    if not path.is_file():
        print(f"Error: {path} does not exist")
        return 1

    print(f"Running {path.relative_to(ROOT).as_posix()}")
    print("-" * 60, flush=True)
    os.chdir(ROOT)
    old_argv, sys.argv = sys.argv, [str(path)]
    try:
        runpy.run_path(str(path), run_name="__main__")
    except NotImplementedError as error:
        print(f"Unfinished step: {error or 'NotImplementedError'}")
        print(f"Open {path.relative_to(ROOT).as_posix()} and fill in the next TODO.")
        return 1
    except SystemExit as error:
        return 0 if error.code in (None, 0) else 1
    except Exception:  # report the learner's error, whatever it is
        traceback.print_exc()
        return 1
    finally:
        sys.argv = old_argv
    print("-" * 60)
    print(f"The {variant} ran to the end.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one exercise")
    parser.add_argument("--chapter", "-c", type=int, required=True)
    parser.add_argument("--exercise", "-e", type=int, required=True)
    parser.add_argument("--variant", "-v", choices=["starter", "solution"], required=True)
    parser.add_argument("--show", action="store_true", help="open figure windows")
    args = parser.parse_args(argv)

    use_utf8_output()
    if not args.show:
        os.environ.setdefault("MPLBACKEND", "Agg")
    return run_exercise(args.chapter, args.exercise, args.variant)


if __name__ == "__main__":
    sys.exit(main())
