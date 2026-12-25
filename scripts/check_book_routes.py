#!/usr/bin/env python
r"""Check that every \codepath{...} printed in the manuscript points at something real.

The book uses \codepath for four things, and each is checked differently:

- files and folders, given from the repository root, from ``src/ml_from_scratch/``
  or relative to a chapter folder: the path must exist (``NN`` and ``MM`` are
  placeholders for a chapter and an exercise number);
- exercise folders in Appendix B, given by name only: the folder must exist in the
  chapter named by the last ``Exercise 4.1:`` heading, and carry that number;
- notebook names without a suffix, as in Appendix C: the notebook must exist;
- pieces of code such as ``fit_transform``: the text must appear in the package, in
  an exercise solution or in one of the book's own listings.

Usage:
    python scripts/check_book_routes.py
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from _common import ROOT

BOOK_DIR = ROOT / "Book"
PACKAGE_DIR = ROOT / "src" / "ml_from_scratch"
CODEPATH = re.compile(r"\\codepath\{([^}]+)\}")
EXERCISE_HEADING = re.compile(r"\\subsection\*?\{Exercise (\d+)\.(\d+)\b")
READER_FOLDERS = (".venv",)  # made on the reader's machine, never part of the repository
FILE_SUFFIXES = (".py", ".ipynb", ".csv", ".md", ".yaml", ".txt", ".toml")


@dataclass(frozen=True)
class Reference:
    file: Path
    line: int
    text: str
    exercise: tuple[int, int] | None = None  # chapter and number of the last exercise heading


def find_references(book_dir: Path) -> list[Reference]:
    """All codepaths in the manuscript, ignoring LaTeX comments."""
    references = []
    for tex_file in sorted(book_dir.rglob("*.tex")):
        exercise = None
        for number, line in enumerate(tex_file.read_text(encoding="utf-8").splitlines(), 1):
            code = re.split(r"(?<!\\)%", line, maxsplit=1)[0]
            if heading := EXERCISE_HEADING.search(code):
                exercise = (int(heading[1]), int(heading[2]))
            for match in CODEPATH.finditer(code):
                text = match.group(1).replace("\\_", "_").replace("\\\\", "/")
                references.append(Reference(tex_file, number, text, exercise))
    return references


def path_exists(text: str) -> bool:
    """True if ``text`` names a file or folder from one of the documented bases."""
    pattern = text.strip("/")
    pattern = pattern.replace("chNN", "ch[0-9][0-9]").replace("exMM", "ex[0-9][0-9]")
    pattern = pattern.replace("_name.py", "_*.py")
    if any(any(base.glob(pattern)) for base in (ROOT, PACKAGE_DIR)):
        return True
    if "/" in pattern:
        return False
    # A bare name such as "linear_regression.py" or "notebooks/" inside a chapter folder.
    return any(PACKAGE_DIR.glob(f"ch[0-9][0-9]_*/{pattern}")) or any(
        (ROOT / "topics").glob(f"ch[0-9][0-9]_*/exercises/*/{pattern}")
    )


@cache
def known_code() -> str:
    """Package, exercise solutions and the book's listings, to check code fragments."""
    sources = [*PACKAGE_DIR.rglob("*.py"), *(ROOT / "topics").rglob("solution.py")]
    parts = [path.read_text(encoding="utf-8") for path in sources]
    for tex_file in BOOK_DIR.rglob("*.tex"):
        text = tex_file.read_text(encoding="utf-8")
        parts += re.findall(r"\\begin\{lstlisting\}.*?\\end\{lstlisting\}", text, re.DOTALL)
    return "\n".join(parts)


def code_exists(text: str) -> bool:
    name = text.removesuffix("()")
    if re.fullmatch(r"sklearn(\.\w+)+", name):
        return True  # a public scikit-learn name, not ours to check
    if re.fullmatch(r"\w+", name):
        return re.search(rf"\b{re.escape(name)}\b", known_code()) is not None
    squash = re.compile(r"\s+")
    return squash.sub("", name).replace('"', "'") in squash.sub("", known_code()).replace('"', "'")


def exercise_folder_exists(text: str, exercise: tuple[int, int] | None) -> bool:
    if exercise is None or int(text[2:4]) != exercise[1]:
        return False
    return any((ROOT / "topics").glob(f"ch{exercise[0]:02d}_*/exercises/{text}/"))


def resolves(text: str, exercise: tuple[int, int] | None = None) -> bool:
    if text.split("/")[0] in READER_FOLDERS:
        return True
    if re.fullmatch(r"ex\d\d_\w+", text):
        return exercise_folder_exists(text, exercise)
    looks_like_code = re.search(r"[\s()=\[\]]", text) is not None
    if not looks_like_code and ("/" in text or text.endswith(FILE_SUFFIXES)):
        return path_exists(text)
    if re.fullmatch(r"[\w-]+", text) and any(
        PACKAGE_DIR.glob(f"ch[0-9][0-9]_*/notebooks/{text}.ipynb")
    ):
        return True
    return code_exists(text)


def main() -> int:
    if not BOOK_DIR.is_dir():
        print("Book/ is not part of this checkout, so there is nothing to check.")
        return 0
    references = find_references(BOOK_DIR)
    broken = [ref for ref in references if not resolves(ref.text, ref.exercise)]
    print(f"Resolved {len(references) - len(broken)} of {len(references)} codepath references")
    for ref in broken:
        print(f"  - {ref.file.relative_to(ROOT).as_posix()}:{ref.line}: {ref.text}")
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
