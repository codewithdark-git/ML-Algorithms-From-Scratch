import numpy as np
import pytest

from ml_from_scratch.metrics import (
    accuracy_score,
    adjusted_rand_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
    silhouette_score,
)

Y_TRUE = np.array([0, 0, 0, 1, 1, 1, 1, 1])
Y_PRED = np.array([0, 0, 1, 1, 1, 1, 0, 0])  # TN=2, FP=1, FN=2, TP=3


def test_regression_metrics_on_known_values() -> None:
    y, y_pred = np.array([1.0, 2.0]), np.array([2.0, 4.0])
    assert mean_squared_error(y, y_pred) == pytest.approx(2.5)
    assert root_mean_squared_error(y, y_pred) == pytest.approx(np.sqrt(2.5))
    assert mean_absolute_error(y, y_pred) == pytest.approx(1.5)


def test_r2_is_one_for_a_perfect_fit_and_zero_for_the_mean() -> None:
    y = np.array([1.0, 2.0, 3.0])
    assert r2_score(y, y) == pytest.approx(1.0)
    assert r2_score(y, np.full(3, 2.0)) == pytest.approx(0.0)


def test_classification_metrics_from_counts() -> None:
    np.testing.assert_array_equal(confusion_matrix(Y_TRUE, Y_PRED), [[2, 1], [2, 3]])
    assert accuracy_score(Y_TRUE, Y_PRED) == pytest.approx(5 / 8)
    assert precision_score(Y_TRUE, Y_PRED) == pytest.approx(3 / 4)
    assert recall_score(Y_TRUE, Y_PRED) == pytest.approx(3 / 5)
    assert f1_score(Y_TRUE, Y_PRED) == pytest.approx(2 / 3)


def test_metrics_accept_lists_and_check_lengths() -> None:
    assert mean_squared_error([1, 2], [2, 4]) == pytest.approx(2.5)
    assert accuracy_score([0, 1, 1], [0, 0, 1]) == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        accuracy_score([0, 1, 1], [0, 1])


def test_precision_without_positive_predictions_uses_zero_division() -> None:
    zeros = np.zeros(4, dtype=int)
    assert precision_score(np.array([0, 0, 1, 1]), zeros, zero_division=0.0) == 0.0


def test_roc_auc_counts_correctly_ordered_pairs() -> None:
    # Of the four (positive, negative) pairs, three are ordered correctly.
    auc = roc_auc_score(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8]))
    assert auc == pytest.approx(0.75)


def test_adjusted_rand_ignores_label_names() -> None:
    assert adjusted_rand_score(np.array([0, 0, 1, 1]), np.array([5, 5, 2, 2])) == pytest.approx(1)


def test_silhouette_of_two_tight_pairs() -> None:
    # For every point a = 1; b is 10.5 for the outer points and 9.5 for the inner ones.
    X = np.array([[0.0], [1.0], [10.0], [11.0]])
    expected = np.mean([1 - 1 / 10.5, 1 - 1 / 9.5])
    assert silhouette_score(X, np.array([0, 0, 1, 1])) == pytest.approx(expected)
