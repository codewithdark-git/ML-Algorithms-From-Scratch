"""Tests for Chapter 6, Exercise 3: Scale Sensitivity."""

import numpy as np
import pytest


def test_main_shows_uneven_and_even_shrinkage(solution) -> None:
    for alpha, res in solution.main().items():
        assert res["raw_kept"][0] < res["raw_kept"][1] - 0.1
        assert res["scaled_kept"][0] == pytest.approx(res["scaled_kept"][1], abs=0.03)
        if alpha == 1.0:
            assert res["scaled_test_r2"] > res["raw_test_r2"]


def test_shrinkage_matches_the_formula_for_uncorrelated_features(solution) -> None:
    """n var / (n var + alpha) on raw data and n / (n + alpha) on scaled data."""
    a, b = np.meshgrid(np.linspace(0, 1, 6), np.linspace(0, 10_000, 5))
    X = np.column_stack((a.ravel(), b.ravel()))
    y = 5 + X @ [2.0, 0.0003]
    n, alpha = len(y), 1.0
    res = solution.compare_raw_vs_scaled(X, X, y, y, alpha)
    spread = n * X.var(axis=0)
    np.testing.assert_allclose(res["raw_kept"], spread / (spread + alpha), rtol=1e-6)
    np.testing.assert_allclose(res["scaled_kept"], n / (n + alpha), rtol=1e-6)


def test_changing_units_changes_only_the_raw_fit(solution) -> None:
    X, y = solution.make_two_scale_data()
    in_thousandths = X * [1000.0, 1.0]
    before = solution.compare_raw_vs_scaled(X, X, y, y)
    after = solution.compare_raw_vs_scaled(in_thousandths, in_thousandths, y, y)
    assert after["scaled_test_r2"] == pytest.approx(before["scaled_test_r2"], abs=1e-10)
    assert after["raw_kept"][0] > before["raw_kept"][0] + 0.05


def test_without_a_penalty_scaling_does_not_matter(solution) -> None:
    X, y = solution.make_two_scale_data()
    res = solution.compare_raw_vs_scaled(X, X, y, y, alpha=0.0)
    np.testing.assert_allclose(res["scaled_coef"], res["raw_coef"], rtol=1e-6)
    assert res["scaled_test_r2"] == pytest.approx(res["raw_test_r2"], abs=1e-10)


def test_starter_shows_the_first_todo(starter) -> None:
    with pytest.raises(NotImplementedError, match="TODO 1"):
        starter.main()
