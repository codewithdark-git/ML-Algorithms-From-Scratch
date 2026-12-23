"""Starter for Chapter 16, Exercise 6: What Mattered Most (reflection).

Write a one-page note on the two or three algorithms that you found most valuable to
implement yourself. For each one, say what you learned from writing it that calling the
library function would not have shown you. Replace the empty strings below, then run::

    python scripts/run_exercise.py --chapter 16 --exercise 6 --variant starter

``review`` checks only the form (two or three entries, about one page, no empty field). It
cannot judge the content. Ask yourself of each entry: does it name one concrete thing that
went wrong or surprised you?
"""

from __future__ import annotations

# TODO: fill in two or three entries. Useful questions:
#   - Which bug took you longest to find, and what did it look like from the outside?
#   - Which line of the code did the formula in the book not prepare you for?
#   - What would you check first if the library version misbehaved?
NOTES: list[dict[str, str]] = [
    {"algorithm": "", "what I learned from writing it": ""},
    {"algorithm": "", "what I learned from writing it": ""},
]


def review(notes: list[dict[str, str]]) -> list[str]:
    """Return what is still missing. Provided."""
    problems = []
    if not 2 <= len(notes) <= 3:
        problems.append(f"write about two or three algorithms, not {len(notes)}")
    for i, note in enumerate(notes, start=1):
        problems += [
            f"entry {i}: '{key}' is empty" for key, text in note.items() if not text.strip()
        ]
    words = sum(len(text.split()) for note in notes for text in note.values())
    if words > 600:
        problems.append(f"{words} words is more than one page; keep the strongest points")
    return problems


def main() -> None:
    print("Chapter 16, Exercise 6 (starter): what mattered most")
    problems = review(NOTES)
    for problem in problems:
        print(f"  TODO: {problem}")
    if not problems:
        for note in NOTES:
            print("\n" + "\n".join(f"{key}: {text}" for key, text in note.items()))


if __name__ == "__main__":
    main()
