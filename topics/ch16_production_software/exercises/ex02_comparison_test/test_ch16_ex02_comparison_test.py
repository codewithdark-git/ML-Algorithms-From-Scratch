"""Tests for Chapter 16, Exercise 2: Comparison Test."""

import copy

import numpy as np
import pytest


def test_finished_model_passes_the_comparison(solution) -> None:
    solution.test_logistic_regression_against_sklearn()


@pytest.mark.parametrize("n_iters", [1, 20])
def test_unfinished_model_fails_the_comparison(solution, n_iters) -> None:
    with pytest.raises(AssertionError):
        solution.test_logistic_regression_against_sklearn(n_iters=n_iters)


def test_compare_reports_a_planted_difference(solution) -> None:
    X, y = solution.make_data(n_samples=100)
    _, library = solution.fit_both(X, y)
    planted = copy.deepcopy(library)
    planted.coef_[0, 1] += 0.25
    gaps = solution.compare(planted, library, X)
    assert gaps["max_weight_gap"] == pytest.approx(0.25)
    assert gaps["max_probability_gap"] > 0.01
    same = solution.compare(library, library, X)
    assert same == {"max_weight_gap": 0.0, "max_probability_gap": 0.0, "agreement": 1.0}


def test_agreement_holds_on_other_splits(solution) -> None:
    shares = solution.agreement_over_splits(*solution.make_data(), n_splits=5)
    assert shares.shape == (5,)
    assert shares.min() >= 0.99  # at most one of 120 rows may sit on the boundary


def test_mcnemar_matches_scipy_and_handles_identical_models(solution) -> None:
    stats = pytest.importorskip("scipy.stats")
    y = np.zeros(30, dtype=int)
    a, b = np.zeros(30, dtype=int), np.zeros(30, dtype=int)
    a[:3], b[3:14] = 1, 1  # A is wrong on 3 rows, B on 11 other rows
    only_a, only_b, p = solution.mcnemar_exact(y, a, b)
    assert (only_a, only_b) == (11, 3)
    assert p == pytest.approx(stats.binomtest(3, 14, 0.5).pvalue)
    assert solution.mcnemar_exact(y, a, a) == (0, 0, 1.0)


def test_starter_is_importable(starter) -> None:
    with pytest.raises(NotImplementedError, match="TODO"):
        starter.compare(None, None, np.zeros((1, 5)))


@pytest.mark.slow
def test_main_runs_end_to_end(solution, capsys) -> None:
    solution.main()
    out = capsys.readouterr().out
    assert "passed" in out and "FAILED" in out
