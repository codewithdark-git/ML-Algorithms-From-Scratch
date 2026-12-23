"""Every exercise folder is complete, documented and tested the right way."""

from __future__ import annotations

import ast
import importlib.util
import re

import pytest
from _common import (
    EXERCISES_PER_CHAPTER,
    REPOSITORY_EXTRAS,
    ROOT,
    TOPICS_DIR,
    TOTAL_EXERCISES,
    Exercise,
    find_exercises,
)
from check_exercise_coverage import check_coverage
from new_exercise import scaffold

pytestmark = pytest.mark.smoke

EXERCISES = find_exercises()
REQUIRED_HEADINGS = (
    "## Task Description",
    "## Learning Objectives",
    "## Starter Guide",
    "### Run Commands",
    "## Acceptance Criteria",
    "## Common Pitfalls",
    "## Further Exploration",
)
every_exercise = pytest.mark.parametrize(
    "exercise", EXERCISES, ids=[f"{e.chapter}.{e.number}" for e in EXERCISES]
)


def test_all_89_exercises_are_present() -> None:
    assert check_coverage() == []
    assert sum(EXERCISES_PER_CHAPTER.values()) == TOTAL_EXERCISES == len(EXERCISES) == 89
    assert len(REPOSITORY_EXTRAS) == 5


def test_counts_agree_with_the_manuscript() -> None:
    """The chapters print 84 exercises; Appendix B marks the other five as extras."""
    book = ROOT / "Book"
    if not book.is_dir():
        pytest.skip("Book/ is not part of this checkout")
    printed = {
        chapter: (book / "chapters" / f"chapter{chapter:02d}.tex")
        .read_text(encoding="utf-8")
        .count(r"\begin{exercise}")
        for chapter in EXERCISES_PER_CHAPTER
    }
    extras = {chapter for chapter, _ in REPOSITORY_EXTRAS}
    expected = {ch: count - (ch in extras) for ch, count in EXERCISES_PER_CHAPTER.items()}
    assert printed == expected
    assert sum(printed.values()) == 84

    appendix = (book / "appendices" / "appendixB.tex").read_text(encoding="utf-8")
    marked = re.findall(r"\{Exercise (\d+)\.(\d+)[^\n]*repository extra\)", appendix)
    assert {(int(chapter), int(number)) for chapter, number in marked} == REPOSITORY_EXTRAS


@every_exercise
def test_python_files_compile(exercise: Exercise) -> None:
    for name in ("starter", "solution", "test"):
        path = exercise.files[name]
        compile(path.read_text(encoding="utf-8"), str(path), "exec")


@every_exercise
def test_readme_is_complete_and_names_its_own_chapter(exercise: Exercise) -> None:
    text = exercise.files["readme"].read_text(encoding="utf-8")
    assert [heading for heading in REQUIRED_HEADINGS if heading not in text] == []
    numbers = set(re.findall(r"--chapter (\S+) --exercise (\S+)", text))
    assert numbers == {(str(exercise.chapter), str(exercise.number))}
    assert exercise.files["test"].name in text


@every_exercise
def test_exercise_test_does_not_import_solution_by_name(exercise: Exercise) -> None:
    """``import solution`` returns whichever solution.py Python cached first."""
    tree = ast.parse(exercise.files["test"].read_text(encoding="utf-8"))
    imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name for alias in node.names}
    assert imported.isdisjoint({"solution", "starter"}), "use the fixtures in topics/conftest.py"


def test_loader_gives_each_solution_its_own_module() -> None:
    spec = importlib.util.spec_from_file_location("topics_conftest", TOPICS_DIR / "conftest.py")
    assert spec is not None and spec.loader is not None
    conftest = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conftest)
    paths = [e.files["solution"] for e in find_exercises(chapter=3)[:2]]
    first, second = (conftest.load_exercise_module(path) for path in paths)
    assert first.__name__ != second.__name__
    assert [first.__file__, second.__file__] == [str(path) for path in paths]


def test_scaffold_never_overwrites(tmp_path) -> None:
    (tmp_path / "ch03_gradient_descent").mkdir()
    created = scaffold(3, 1, "My Exercise", "Easy", topics_dir=tmp_path)
    assert find_exercises(tmp_path)[0].missing == []
    solution = next(path for path in created if path.name == "solution.py")
    solution.write_text("finished = True\n", encoding="utf-8")
    assert scaffold(3, 1, "My Exercise", "Easy", topics_dir=tmp_path) == []
    assert solution.read_text(encoding="utf-8") == "finished = True\n"
    with pytest.raises(ValueError, match="already exists"):
        scaffold(3, 1, "Another Title", "Easy", topics_dir=tmp_path)


def test_notebooks_are_valid_json() -> None:
    import json

    broken = []
    for path in sorted((ROOT / "src").rglob("*.ipynb")):
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except ValueError as error:
            broken.append(f"{path.relative_to(ROOT).as_posix()}: {error}")
    assert broken == []
