"""Tests for Chapter 7, Exercise 5: L2 Regularization."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression as SklearnLR

from ml_from_scratch import LogisticRegression


def test_gradient_matches_finite_differences(solution) -> None:
    rng = np.random.default_rng(0)
    Xb = np.column_stack([np.ones(30), rng.normal(size=(30, 3))])
    y = rng.integers(0, 2, 30).astype(float)
    w = rng.normal(size=4)
    model = solution.L2LogisticRegression(lam=0.7)
    h = 1e-6
    numeric = [
        (model.cost(Xb, y, w + h * e) - model.cost(Xb, y, w - h * e)) / (2 * h) for e in np.eye(4)
    ]
    np.testing.assert_allclose(model.gradient(Xb, y, w), numeric, atol=1e-7)


def test_intercept_gets_no_penalty_and_w_is_not_changed(solution) -> None:
    Xb, y = np.array([[1.0, 2.0], [1.0, -1.0]]), np.array([1.0, 0.0])
    w = np.array([3.0, 0.5])
    with_penalty = solution.L2LogisticRegression(lam=2.0).gradient(Xb, y, w)
    without = solution.L2LogisticRegression(lam=0.0).gradient(Xb, y, w)
    np.testing.assert_allclose(with_penalty - without, [0.0, 1.0])
    np.testing.assert_array_equal(w, [3.0, 0.5])


def test_agrees_with_the_maintained_class_and_sklearn(solution) -> None:
    X_train, _, y_train, _ = solution.load_scaled_heart_split()
    lam, n = 0.1, 1500
    C = 1 / (lam * len(y_train))
    ours = solution.L2LogisticRegression(lam=lam, n_iters=n).fit(X_train, y_train)
    package = LogisticRegression(learning_rate=0.1, n_iters=n, C=C).fit(X_train, y_train)
    reference = SklearnLR(C=C, tol=1e-8, max_iter=1000).fit(X_train, y_train)
    np.testing.assert_allclose(ours.coef_, package.coef_, atol=1e-9)
    np.testing.assert_allclose(ours.coef_, reference.coef_[0], atol=1e-4)
    assert ours.intercept_ == pytest.approx(reference.intercept_[0], abs=1e-4)


def test_huge_penalty_leaves_only_the_intercept(solution) -> None:
    """Edge case: as lambda grows, every prediction becomes the class proportion."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 2))
    y = (rng.random(200) < 0.8).astype(int)
    model = solution.L2LogisticRegression(lam=50.0, learning_rate=0.03).fit(X, y)
    assert np.linalg.norm(model.coef_) < 0.01
    np.testing.assert_allclose(model.predict_proba(X), y.mean(), atol=0.01)


def test_negative_lambda_is_rejected(solution) -> None:
    with pytest.raises(ValueError, match="lam"):
        solution.L2LogisticRegression(lam=-1).fit(np.ones((2, 1)), np.array([0, 1]))


def test_main_sweep(solution) -> None:
    rows = solution.main()
    assert [r["lambda"] for r in rows] == [0, 0.01, 0.1, 1, 10]
    assert np.all(np.diff([r["coef_norm"] for r in rows]) < 0)
    assert np.all(np.diff([r["train_loss"] for r in rows]) > 0)
    assert rows[0]["test_accuracy"] == pytest.approx(0.824, abs=0.015)
    assert rows[-1]["train_accuracy"] < rows[0]["train_accuracy"] - 0.04  # underfits
    assert rows[-1]["test_accuracy"] < rows[0]["test_accuracy"] - 0.02
    assert Path(solution.FIGURE_PATH).stat().st_size > 1000


def test_starter_runs_to_its_first_todo(starter, capsys) -> None:
    starter.main()
    assert "TODO" in capsys.readouterr().out
