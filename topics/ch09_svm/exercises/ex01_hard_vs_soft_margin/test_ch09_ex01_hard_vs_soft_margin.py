"""Tests for Chapter 9, Exercise 1: Hard vs Soft Margin."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def fits(solution):
    X, y = solution.make_separable_data()
    return X, y, solution.fit_margins(X, y)


def test_soft_margin_is_wider_and_hard_margin_has_fewer_support_vectors(fits) -> None:
    _, _, (hard, soft) = fits
    assert (hard["C"], soft["C"]) == (1e6, 1.0)
    assert soft["width"] > hard["width"]
    assert hard["n_sv"] < soft["n_sv"]


def test_hard_margin_leaves_no_point_inside_the_band(fits) -> None:
    _, _, (hard, soft) = fits
    assert hard["train_acc"] == 1.0
    assert hard["n_inside"] == 0
    assert hard["width"] >= 2 * 0.25  # the generator removes points closer than 0.25
    assert soft["n_inside"] > 0


def test_widths_match_sklearn(fits) -> None:
    svm = pytest.importorskip("sklearn.svm")
    X, y, results = fits
    for r in results:
        ref = svm.SVC(kernel="linear", C=r["C"]).fit(X, y)
        assert r["width"] == pytest.approx(2 / np.linalg.norm(ref.coef_), rel=1e-2)


def test_two_points_give_the_exact_margin(solution) -> None:
    # The widest band between two points is their distance, whatever C is above 2 / 4^2.
    X, y = np.array([[0.0, 0.0], [4.0, 0.0]]), np.array([0, 1])
    for r in solution.fit_margins(X, y, C_values=(1e6, 1.0)):
        assert r["width"] == pytest.approx(4.0, abs=1e-3)
        assert r["n_sv"] == 2


def test_starter_shows_its_todos(starter, capsys) -> None:
    starter.main()
    assert "TODO" in capsys.readouterr().out


def test_main_runs_end_to_end(solution) -> None:
    solution.main()
    assert Path(solution.FIGURE_PATH).is_file()
