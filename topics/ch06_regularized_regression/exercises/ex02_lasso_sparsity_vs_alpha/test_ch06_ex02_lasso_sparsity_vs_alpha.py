"""Tests for Chapter 6, Exercise 2: Lasso Sparsity vs Alpha."""

from pathlib import Path

import numpy as np
import pytest


def test_main_recovers_exactly_the_informative_features(solution) -> None:
    results = solution.main()
    assert len(results["alphas"]) == 20
    assert results["alphas"][[0, -1]] == pytest.approx([0.01, 10.0])
    assert results["counts"][0] > 10 and results["counts"][-1] <= 1
    assert results["recovered"].min() == pytest.approx(0.379, abs=0.001)
    assert results["recovered"].max() == pytest.approx(4.833, abs=0.001)
    row = results["coefs"][list(results["alphas"]).index(results["recovered"].min())]
    assert np.flatnonzero(np.abs(row) > 0.01).tolist() == [0, 1, 2]
    assert np.sign(row[:3]).tolist() == [1, -1, 1]
    assert Path(solution.FIGURE_PATH).stat().st_size > 5_000


@pytest.mark.parity
def test_path_matches_sklearn(solution) -> None:
    linear_model = pytest.importorskip("sklearn.linear_model")
    X, y, _ = solution.make_sparse_data()
    alphas = np.array([0.05, 0.5, 2.0])
    X_scaled = (X - X.mean(axis=0)) / X.std(axis=0)
    reference = [linear_model.Lasso(alpha=a, tol=1e-10).fit(X_scaled, y).coef_ for a in alphas]
    np.testing.assert_allclose(solution.lasso_path(X, y, alphas), reference, atol=1e-4)


def test_every_weight_is_zero_from_the_known_threshold_on(solution) -> None:
    """Lasso is empty once alpha reaches max |x_j . (y - mean)| / n."""
    X, y, _ = solution.make_sparse_data()
    X_scaled = (X - X.mean(axis=0)) / X.std(axis=0)
    limit = np.abs(X_scaled.T @ (y - y.mean())).max() / len(y)
    coefs = solution.lasso_path(X, y, np.array([0.99 * limit, 1.01 * limit]))
    assert solution.count_active(coefs, threshold=0.0).tolist() == [1, 0]


def test_right_count_with_wrong_features_is_not_a_recovery(solution) -> None:
    coefs = np.array([[1.0, 0.0, 2.0], [1.0, 2.0, 0.0], [1.0, 0.005, 2.0]])
    found = solution.alphas_recovering(np.array([0.1, 0.2, 0.3]), coefs, np.array([3.0, 0.0, 1.0]))
    assert solution.count_active(coefs).tolist() == [2, 2, 2]
    assert found.tolist() == [0.1, 0.3]


def test_starter_shows_the_first_todo(starter) -> None:
    with pytest.raises(NotImplementedError, match="TODO 1"):
        starter.main()
