"""Tests for Chapter 8, Exercise 5: Log-Space predict_proba."""

import numpy as np
import pytest
from scipy.special import logsumexp
from sklearn.naive_bayes import GaussianNB as SklearnGaussianNB


def test_log_sum_exp_matches_scipy_far_outside_the_float_range(solution) -> None:
    scores = np.array([[0.0, 0.0], [-1000.0, -1001.0], [900.0, 1.0]])
    np.testing.assert_allclose(solution.log_sum_exp(scores)[:, 0], logsumexp(scores, axis=1))


@pytest.mark.parametrize("n_features", [1, 5, 50])
def test_matches_the_product_version_where_that_works(solution, n_features) -> None:
    X, y = solution.make_data(n_features)
    product = solution.ProductGaussianNB().fit(X, y).predict_proba(X)
    log_space = solution.GaussianNBLogSpace().fit(X, y).predict_proba(X)
    np.testing.assert_allclose(log_space, product, atol=1e-12)


@pytest.mark.parametrize("scale", [1e6, 1e-7])
def test_product_breaks_with_50_features_and_log_space_does_not(solution, scale) -> None:
    X, y = solution.make_data(50, scale)
    assert solution.broken_rows(solution.ProductGaussianNB().fit(X, y).predict_proba(X)) == 200
    proba = solution.GaussianNBLogSpace().fit(X, y).predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1)
    # Changing the unit of every feature must not change the probabilities.
    X1, y1 = solution.make_data(50, 1.0)
    reference = solution.GaussianNBLogSpace().fit(X1, y1).predict_proba(X1)
    np.testing.assert_allclose(proba, reference, atol=1e-9)


def test_matches_sklearn_with_500_features(solution) -> None:
    X, y = solution.make_data(500)
    proba = solution.GaussianNBLogSpace().fit(X, y).predict_proba(X)
    np.testing.assert_allclose(proba, SklearnGaussianNB().fit(X, y).predict_proba(X), atol=1e-8)


def test_point_far_from_every_class(solution) -> None:
    X, y = solution.make_data(3)
    far = np.full((1, 3), 1e4)
    assert np.isnan(solution.ProductGaussianNB().fit(X, y).predict_proba(far)).all()
    proba = solution.GaussianNBLogSpace().fit(X, y).predict_proba(far)
    assert proba.sum() == pytest.approx(1)


def test_main_table(solution) -> None:
    results = solution.main()
    assert results[50, 1.0]["product_broken"] == 0
    assert results[500, 1.0]["product_broken"] > 0
    assert all(results[n, 1.0]["difference"] < 1e-8 for n in (5, 50, 500))
    assert all(r["log_broken"] == 0 for r in results.values())


def test_starter_runs_to_its_first_todo(starter, capsys) -> None:
    starter.main()
    assert "TODO" in capsys.readouterr().out
