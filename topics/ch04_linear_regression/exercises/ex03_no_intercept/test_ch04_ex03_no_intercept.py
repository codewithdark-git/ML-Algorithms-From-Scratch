"""Tests for Chapter 4, Exercise 3: No Intercept."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def fits(solution):
    return {name: solution.compare(X, y) for name, (X, y) in solution.cases().items()}


def test_fits_match_the_closed_form(solution, fits) -> None:
    X, y = solution.make_house_data()
    x = X.ravel()
    slope, intercept, _ = fits["raw size"]["with"]
    np.testing.assert_allclose([slope, intercept], np.polyfit(x, y, 1), rtol=1e-6)
    # Through the origin, the least-squares slope is sum(xy) / sum(x^2).
    assert fits["raw size"]["without"][0] == pytest.approx(x @ y / (x @ x))


def test_score_without_intercept_is_never_higher(fits) -> None:
    for name, fit in fits.items():
        assert fit["without"][2] <= fit["with"][2] + 1e-9, name


def test_raw_size_loses_little(fits) -> None:
    assert fits["raw size"]["with"][2] == pytest.approx(0.9765, abs=5e-5)
    assert fits["raw size"]["without"][2] == pytest.approx(0.9566, abs=5e-5)
    # The slope rises to make up for the missing base price.
    assert fits["raw size"]["without"][0] > fits["raw size"]["with"][0] + 10


def test_standardized_size_gives_a_negative_score(fits) -> None:
    assert fits["standardized size"]["without"][2] < 0


def test_centering_both_makes_the_intercept_unnecessary(fits) -> None:
    fit = fits["standardized size, centered price"]
    assert fit["with"][1] == pytest.approx(0.0, abs=1e-3)
    assert fit["without"][0] == pytest.approx(fit["with"][0])
    assert fit["without"][2] == pytest.approx(fit["with"][2])


def test_line_through_the_origin_needs_no_intercept(solution) -> None:
    X = np.arange(1.0, 6.0).reshape(-1, 1)
    fit = solution.compare(X, 3 * X.ravel())
    assert fit["without"][0] == pytest.approx(3.0)
    assert fit["without"][2] == pytest.approx(1.0)


def test_starter_runs_to_its_first_todo(starter, capsys) -> None:
    starter.main()
    assert "TODO" in capsys.readouterr().out


@pytest.mark.slow
def test_main_runs_end_to_end(solution, capsys) -> None:
    solution.main()
    assert "raw size" in capsys.readouterr().out
    assert Path(solution.FIGURE_PATH).is_file()
