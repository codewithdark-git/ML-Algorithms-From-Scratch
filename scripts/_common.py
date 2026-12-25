"""Code shared by the scripts in this folder: repository paths and exercise discovery."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOPICS_DIR = ROOT / "topics"

# Number of exercises in each chapter folder. Chapters 1 and 2 have none.
EXERCISES_PER_CHAPTER = {
    3: 5,
    4: 6,
    5: 6,
    6: 6,
    7: 7,
    8: 7,
    9: 7,
    10: 6,
    11: 6,
    12: 6,
    13: 6,
    14: 7,
    15: 7,
    16: 7,
}
TOTAL_EXERCISES = 89

# (chapter, exercise) pairs that Appendix B marks as "repository extra".
REPOSITORY_EXTRAS = frozenset({(8, 7), (9, 7), (14, 7), (15, 7), (16, 7)})


@dataclass(frozen=True)
class Exercise:
    """One ``topics/chNN_topic/exercises/exMM_slug`` folder."""

    chapter: int
    number: int
    path: Path

    @property
    def topic(self) -> str:
        return self.path.parents[1].name[5:]

    @property
    def slug(self) -> str:
        return self.path.name[5:]

    @property
    def name(self) -> str:
        return self.slug.replace("_", " ").title()

    @property
    def is_extra(self) -> bool:
        return (self.chapter, self.number) in REPOSITORY_EXTRAS

    @property
    def files(self) -> dict[str, Path]:
        """The four files every exercise must have."""
        return {
            "starter": self.path / "starter.py",
            "solution": self.path / "solution.py",
            "test": self.path / f"test_ch{self.chapter:02d}_{self.path.name}.py",
            "readme": self.path / "README.md",
        }

    @property
    def missing(self) -> list[str]:
        return [path.name for path in self.files.values() if not path.is_file()]


def find_exercises(
    topics_dir: Path = TOPICS_DIR, chapter: int | None = None, number: int | None = None
) -> list[Exercise]:
    """All exercise folders, sorted by chapter and number, optionally filtered."""
    found = []
    for path in topics_dir.glob("ch[0-9][0-9]_*/exercises/ex[0-9][0-9]_*"):
        if path.is_dir():
            exercise = Exercise(int(path.parents[1].name[2:4]), int(path.name[2:4]), path)
            if chapter in (None, exercise.chapter) and number in (None, exercise.number):
                found.append(exercise)
    return sorted(found, key=lambda e: (e.chapter, e.number, e.path.name))


def use_utf8_output() -> None:
    """Let exercises print symbols such as λ on consoles with a legacy code page."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")
