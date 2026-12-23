"""Every script in ``scripts/`` runs, from any working directory."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest
import self_assess
from _common import ROOT
from check_book_routes import find_references, resolves

pytestmark = pytest.mark.smoke


def run(script: str, *args: str, cwd, stdin: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / f"{script}.py"), *args],
        cwd=cwd,
        input=stdin,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8"),
        timeout=240,
    )


@pytest.mark.parametrize(
    "command",
    [
        ["check_exercise_coverage"],
        ["list_exercises"],
        ["regenerate_figures", "--list"],
        ["run_exercise", "-c", "3", "-e", "1", "-v", "solution"],
        ["algorithm_comparison", "--dataset", "synthetic", "--n-samples", "80"],
        ["algorithm_comparison", "--task", "regression", "--dataset", "synthetic", "--cv", "2"],
        ["algorithm_comparison", "--task", "clustering", "--dataset", "iris"],
    ],
    ids=" ".join,
)
def test_script_succeeds(command, tmp_path) -> None:
    result = run(*command, cwd=tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr


def test_list_exercises_json(tmp_path) -> None:
    rows = json.loads(run("list_exercises", "--format", "json", cwd=tmp_path).stdout)
    assert len(rows) == 89
    assert sum(row["extra"] for row in rows) == 5


def test_run_exercise_reports_an_unknown_exercise(tmp_path) -> None:
    result = run("run_exercise", "-c", "3", "-e", "99", "-v", "solution", cwd=tmp_path)
    assert result.returncode == 1
    assert "no exercise 3.99" in result.stdout


def test_production_demo_saves_a_model_and_detects_drift(tmp_path) -> None:
    result = run("production_demo", "--output-dir", str(tmp_path / "out"), cwd=tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "out" / "model.pkl").is_file()
    assert len(list((tmp_path / "out" / "runs").glob("*.json"))) == 1
    verdicts = [line.split()[-1] for line in result.stdout.splitlines() if "mean shift" in line]
    assert verdicts == ["ok", "DRIFT"]


@pytest.mark.slow
def test_beginner_tour_visits_all_five_stops(tmp_path) -> None:
    result = run("beginner_tour", "--yes", cwd=tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("Running topics/") == 5


def test_self_assessment_scores_typed_answers(tmp_path) -> None:
    # One invalid answer is asked again; 24 answers of 4 give 96 points.
    result = run("self_assess", cwd=tmp_path, stdin="9\n" + "4\n" * 24)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Total: 96 of 120. Recommended path: Expert" in result.stdout


@pytest.mark.parametrize(
    ("total", "path"),
    [
        (24, "Beginner"),
        (71, "Beginner"),
        (72, "Intermediate"),
        (95, "Intermediate"),
        (96, "Expert"),
        (120, "Expert"),
    ],
)
def test_score_bands_match_chapter_2(total, path) -> None:
    assert self_assess.recommend_path(total) == path


def test_score_outside_the_scale_is_rejected() -> None:
    with pytest.raises(ValueError):
        self_assess.recommend_path(23)


def test_roadmap_covers_16_chapters_and_every_path_respects_it() -> None:
    assert list(self_assess.CHAPTERS) == list(range(1, 17))
    assert [c for part in self_assess.PARTS.values() for c in part] == list(range(1, 17))
    assert self_assess.chapters_before(13) == [1, 2, 3, 4, 7]
    assert self_assess.chapters_before(12) == [1, 2, 3, 11]
    assert self_assess.chapters_before(16) == list(range(1, 16))
    for name, order in self_assess.READING_ORDER.items():
        chapters = [chapter for chapter, _ in order]
        assert chapters == sorted(set(chapters)), name
        assert chapters[-1] == 16, name
        for chapter in chapters:
            if chapter < 15:  # Chapter 15 draws on whichever models you have read
                needed = self_assess.chapters_before(chapter)
                assert set(needed) <= set(chapters), (name, chapter)


def test_book_route_checker(tmp_path) -> None:
    tex = tmp_path / "chapter.tex"
    tex.write_text(
        "\\codepath{src/ml\\_from\\_scratch/}\n% \\codepath{ignored.py}\n\\codepath{no/such.py}",
        encoding="utf-8",
    )
    references = find_references(tmp_path)
    assert [(ref.line, ref.text) for ref in references] == [
        (1, "src/ml_from_scratch/"),
        (3, "no/such.py"),
    ]
    assert [resolves(ref.text) for ref in references] == [True, False]
    assert resolves("ch09_svm/svm.py")
    assert resolves("topics/chNN_*/exercises/")
    assert not resolves("no_such_function()")


def test_book_route_checker_ties_an_exercise_folder_to_its_heading(tmp_path) -> None:
    (tmp_path / "appendix.tex").write_text(
        "\\codepath{ex01_large_lr}\n"
        "\\subsection*{Exercise 4.1: Large Learning Rate (Easy)}\n"
        "\\codepath{ex01\\_large_lr}\n"
        "\\codepath{ex02_more_noise}\n"
        "\\subsection*{Exercise 5.1: Third Feature (Easy)}\n"
        "\\codepath{ex01_large_lr}\n",
        encoding="utf-8",
    )
    results = [resolves(ref.text, ref.exercise) for ref in find_references(tmp_path)]
    assert results == [False, True, False, False]
