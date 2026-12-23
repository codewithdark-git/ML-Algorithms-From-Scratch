"""Tests for Chapter 7, Exercise 7: Multi-Class Extension."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression as SklearnLR

from ml_from_scratch import LogisticRegression


@pytest.fixture(scope="module")
def data(solution):
    return solution.make_three_classes(counts=(100, 100, 100), seed=0)


@pytest.fixture(scope="module")
def softmax_model(solution, data):
    return solution.MultinomialLogisticRegression().fit(*data)


def test_softmax_by_hand_and_with_huge_scores(solution) -> None:
    z = np.log([[1.0, 2.0, 1.0]])
    np.testing.assert_allclose(solution.softmax(z), [[0.25, 0.5, 0.25]])
    np.testing.assert_allclose(solution.softmax(np.array([[1e4, 0.0, 1e4]])), [[0.5, 0, 0.5]])


def test_softmax_probabilities_match_sklearn(data, softmax_model) -> None:
    X, y = data
    reference = SklearnLR(C=1e10, max_iter=5000, tol=1e-8).fit(X, y)
    proba = softmax_model.predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1)
    np.testing.assert_allclose(proba, reference.predict_proba(X), atol=5e-3)


def test_cost_starts_at_log_k_and_falls(softmax_model) -> None:
    cost = np.array(softmax_model.cost_history_)
    assert cost[0] == pytest.approx(np.log(3))
    assert np.all(np.diff(cost) <= 1e-12)


def test_two_classes_reduce_to_the_binary_model(solution, data) -> None:
    """Edge case K = 2: softmax gives the same probabilities as binary regression."""
    X, y = data
    X, y = X[y < 2], y[y < 2]
    # The difference of the two softmax scores moves twice as fast as the binary score,
    # so half the learning rate gives the same path.
    two = solution.MultinomialLogisticRegression(learning_rate=0.25, n_iters=200).fit(X, y)
    binary = LogisticRegression(learning_rate=0.5, n_iters=200, penalty=None).fit(X, y)
    np.testing.assert_allclose(two.predict_proba(X), binary.predict_proba(X), atol=1e-9)


def test_class_labels_are_kept(solution, data) -> None:
    X, y = data
    names = np.array(["red", "green", "blue"])[y]
    for cls in (solution.MultinomialLogisticRegression, solution.OvRLogisticRegression):
        model = cls(n_iters=200).fit(X, names)
        assert set(model.predict(X)) <= set(names)
        assert model.score(X, names) > 0.8


def test_softmax_is_close_to_the_best_possible_classifier(solution, data, softmax_model) -> None:
    # For equal clouds with standard deviation 1, picking the nearest center is optimal.
    X, y = data
    distance = np.linalg.norm(X[:, None] - np.array(solution.TRIANGLE), axis=2)
    best = np.mean(np.argmin(distance, axis=1) == y)
    assert softmax_model.score(X, y) == pytest.approx(best, abs=0.03)


def test_main_matches_sklearn_and_shows_the_middle_class_problem(solution) -> None:
    triangle, row = solution.main().values()
    for res in (triangle, row):
        for kind in ("softmax", "one-vs-rest"):
            for metric in ("accuracy", "recall_1"):
                ours = res[metric][f"{kind}, ours"]
                assert ours == pytest.approx(res[metric][f"{kind}, scikit-learn"], abs=0.03)
    assert row["accuracy"]["softmax, ours"] > row["accuracy"]["one-vs-rest, ours"]
    assert row["recall_1"]["softmax, ours"] > row["recall_1"]["one-vs-rest, ours"] + 0.3
    assert Path(solution.FIGURE_PATH).stat().st_size > 1000


def test_starter_runs_to_its_first_todo(starter, capsys) -> None:
    starter.main()
    assert "TODO" in capsys.readouterr().out
