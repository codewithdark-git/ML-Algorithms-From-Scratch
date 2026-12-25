#!/usr/bin/env python
"""Find a learning path with the self-check from Chapter 2.

Usage:
    python scripts/self_assess.py                 # answer the 24 questions
    python scripts/self_assess.py --total 80      # you already added up your ratings
    python scripts/self_assess.py --before 14     # what to read before Chapter 14
"""

from __future__ import annotations

import argparse
import sys

CHAPTERS = {
    1: "Introduction",
    2: "Prerequisites",
    3: "Gradient Descent",
    4: "Linear Regression",
    5: "Multiple and Polynomial Regression",
    6: "Regularized Regression",
    7: "Logistic Regression",
    8: "Naive Bayes",
    9: "Support Vector Machines",
    10: "Decision Trees",
    11: "K-Means Clustering",
    12: "Gaussian Mixture Models",
    13: "Neural Networks",
    14: "Physics-Informed Neural Networks",
    15: "Building Complete Pipelines",
    16: "From Scratch to Production",
}

PARTS = {
    "Part I: Foundations": range(1, 4),
    "Part II: Supervised Learning": range(4, 11),
    "Part III: Unsupervised Learning": range(11, 13),
    "Part IV: Advanced Topics": range(13, 15),
    "Part V: Integration and Production": range(15, 17),
}

# Chapters each chapter builds on (the arrows of the book's chapter roadmap).
PREREQUISITES: dict[int, tuple[int, ...]] = {
    1: (),
    2: (1,),
    3: (2,),
    4: (3,),
    5: (4,),
    6: (5,),
    7: (4,),
    8: (7,),
    9: (7,),
    10: (7,),
    11: (3,),
    12: (11,),
    13: (7,),
    14: (13,),
    15: tuple(range(4, 15)),  # assembles models from Parts II to IV
    16: (15,),
}

QUESTIONS = {
    "Mathematics": [
        "Matrix multiplication and broadcasting",
        "Gradient descent intuition (optimization, loss functions)",
        "Gaussian distribution and log-likelihood",
        "Eigenvalues and eigenvectors",
        "Chain rule and partial derivatives",
        "Bayes' theorem",
        "Convexity and stationary points",
        "Solving a system of two linear equations by hand",
    ],
    "Python programming": [
        "NumPy array manipulation (broadcasting, slicing, axis operations)",
        "Writing classes with __init__, fit and predict methods",
        "Reading a NumPy shape error and fixing the shapes",
        "Running pytest and reading test output",
        "Virtual environments (venv/conda)",
        "Installing packages with pip install -e .",
        "Jupyter notebooks for exploration",
        "Reading a Python error traceback to find the failing line",
    ],
    "Machine learning concepts": [
        "Supervised vs unsupervised learning",
        "Bias-variance tradeoff",
        "Cross-validation purpose",
        "Regularization (L1/L2)",
        "Decision boundaries",
        "Clustering vs classification",
        "Neural network forward/backward pass",
        "Hyperparameter tuning",
    ],
}

N_QUESTIONS = sum(len(questions) for questions in QUESTIONS.values())
MIN_TOTAL, MAX_TOTAL = N_QUESTIONS, 5 * N_QUESTIONS

# Path name -> chapters in reading order, each marked "read" or "skim".
READING_ORDER: dict[str, list[tuple[int, str]]] = {
    "Beginner": [(chapter, "read") for chapter in CHAPTERS],
    "Intermediate": [
        (1, "read"),
        *((chapter, "skim") for chapter in range(2, 7)),
        *((chapter, "read") for chapter in (7, 8, 9, 10, 11, 12, 13, 15, 16)),
    ],
    "Expert": [
        (1, "read"),
        *((chapter, "skim") for chapter in (2, 3, 4, 7, 13)),
        *((chapter, "read") for chapter in (14, 15, 16)),
    ],
}

NOTES = {
    "Beginner": (
        "Do the exercises of a chapter before you move on. Chapters 11 and 12 need only\n"
        "Part I, so you may read them right after Chapter 3."
    ),
    "Intermediate": (
        "Chapters 8 to 10 work in any order. Add Chapter 14 after 13 if you want\n"
        "physics-informed networks."
    ),
    "Expert": (
        "Chapter 15 assembles models from Parts II to IV. When it points back to a\n"
        "chapter you skipped, open that chapter."
    ),
}

FIRST_COMMANDS = {
    "Beginner": "python scripts/beginner_tour.py",
    "Intermediate": "python scripts/run_exercise.py --chapter 7 --exercise 1 --variant starter",
    "Expert": "python scripts/run_exercise.py --chapter 14 --exercise 1 --variant starter",
}


def recommend_path(total: int) -> str:
    """Map a total score (24 to 120) to a path, with the score bands of Chapter 2."""
    if not MIN_TOTAL <= total <= MAX_TOTAL:
        raise ValueError(f"the total must be between {MIN_TOTAL} and {MAX_TOTAL}, got {total}")
    if total < 72:
        return "Beginner"
    return "Intermediate" if total < 96 else "Expert"


def chapters_before(chapter: int) -> list[int]:
    """Every chapter that ``chapter`` builds on, directly or indirectly."""
    if chapter not in PREREQUISITES:
        raise ValueError(f"the book has Chapters 1 to 16, got {chapter}")
    needed: set[int] = set()
    stack = list(PREREQUISITES[chapter])
    while stack:
        current = stack.pop()
        if current not in needed:
            needed.add(current)
            stack.extend(PREREQUISITES[current])
    return sorted(needed)


def ask_ratings() -> int:
    """Ask for one rating from 1 to 5 per skill and return the total."""
    print("Rate yourself on each skill: 1 = unfamiliar, 5 = comfortable.")
    print("Score what you can do today; the total only decides where you start.")
    total = 0
    for section, questions in QUESTIONS.items():
        print(f"\n{section}")
        for number, question in enumerate(questions, 1):
            while True:
                answer = input(f"  [{number}/{len(questions)}] {question}: ").strip()
                if answer in {"1", "2", "3", "4", "5"}:
                    total += int(answer)
                    break
                print("    Please enter a whole number from 1 to 5.")
    return total


def print_recommendation(total: int) -> None:
    path = recommend_path(total)
    print(f"\nTotal: {total} of {MAX_TOTAL}. Recommended path: {path}\n")
    if total < 36:
        print("Read Chapter 2 slowly and keep Appendix A (math refresher) open. If Python")
        print("functions, loops and lists are new to you, do a Python tutorial first.\n")
    elif total < 72:
        print("Read Chapter 2 and look up anything unfamiliar in Appendix A.\n")

    plan = dict(READING_ORDER[path])
    for part, chapters in PARTS.items():
        chosen = [chapter for chapter in chapters if chapter in plan]
        if chosen:
            print(part)
            for chapter in chosen:
                print(f"  {plan[chapter]}  Chapter {chapter:>2}  {CHAPTERS[chapter]}")
    print(f"\n{NOTES[path]}")
    print(f"\nFirst command: {FIRST_COMMANDS[path]}")
    print("All exercises: python scripts/list_exercises.py")


def print_chapters_before(chapter: int) -> None:
    needed = chapters_before(chapter)
    if not needed:
        print(f"Chapter {chapter} ({CHAPTERS[chapter]}) needs no other chapter.")
        return
    print(f"Before Chapter {chapter} ({CHAPTERS[chapter]}), read:")
    for number in needed:
        print(f"  Chapter {number:>2}  {CHAPTERS[number]}")
    if chapter >= 15:
        print("Chapter 15 uses models from Parts II to IV; you can read only the")
        print("chapters whose models you want to put in a pipeline.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Find a learning path through the book")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--total", type=int, help="total of the 24 ratings (24 to 120)")
    group.add_argument("--before", type=int, metavar="CHAPTER", help="list what a chapter needs")
    args = parser.parse_args(argv)
    try:
        if args.before is not None:
            print_chapters_before(args.before)
        else:
            print_recommendation(ask_ratings() if args.total is None else args.total)
    except ValueError as error:
        print(f"Error: {error}")
        return 1
    except (EOFError, KeyboardInterrupt):
        print("\nSelf-assessment cancelled.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
