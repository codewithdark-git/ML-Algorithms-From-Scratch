"""Tests for Chapter 8, Exercise 4: Iris Multiclass Confusion Matrix."""

import numpy as np
import pytest
from sklearn.metrics import confusion_matrix as sk_confusion_matrix


@pytest.fixture(scope="module")
def matrices(solution):
    return solution.main()


def test_hand_worked_matrix(solution) -> None:
    matrix = solution.confusion_matrix([0, 0, 1, 2, 2], [0, 1, 1, 1, 2], 3)
    np.testing.assert_array_equal(matrix, [[1, 1, 0], [0, 1, 0], [0, 1, 1]])


def test_matches_sklearn(solution) -> None:
    rng = np.random.default_rng(0)
    y_true, y_pred = rng.integers(0, 3, (2, 100))
    np.testing.assert_array_equal(
        solution.confusion_matrix(y_true, y_pred, 3), sk_confusion_matrix(y_true, y_pred)
    )


def test_class_that_never_occurs_keeps_its_row(solution) -> None:
    matrix = solution.confusion_matrix([0, 1], [0, 1], 3)
    assert matrix.shape == (3, 3)
    assert matrix[2].sum() == 0


def test_different_lengths_are_an_error(solution) -> None:
    with pytest.raises(ValueError, match="same length"):
        solution.confusion_matrix([0, 1, 1], [0, 1], 2)


def test_most_confused_pair_counts_both_directions(solution) -> None:
    matrix = np.array([[9, 3, 0], [0, 8, 2], [0, 2, 9]])
    assert solution.most_confused_pair(matrix) == (1, 2, 4)


def test_iris_results(solution, matrices) -> None:
    split, cv = matrices["split"], matrices["cross_validation"]
    assert split.sum() == 45
    assert np.trace(split) == 44  # accuracy 0.9778, as in the chapter
    assert cv.sum(axis=1).tolist() == [50, 50, 50]
    assert cv[0].tolist() == [50, 0, 0] and cv[:, 0].tolist() == [50, 0, 0]
    assert solution.most_confused_pair(cv)[:2] == (1, 2)  # versicolor and virginica
    assert np.trace(cv) / 150 == pytest.approx(0.953, abs=0.02)


def test_separation_by_hand(solution) -> None:
    # Class means 0 and 6 with variances 1 and 7: the pooled standard deviation is 2.
    s = np.sqrt(7.0)
    X = np.array([[-1.0], [1.0], [6 - s], [6 + s]])
    model = solution.GaussianNB(var_smoothing=0).fit(X, [0, 0, 1, 1])
    np.testing.assert_allclose(solution.separation(model, 0, 1), [3.0])


def test_starter_runs_to_its_first_todo(starter, capsys) -> None:
    starter.main()
    assert "TODO" in capsys.readouterr().out
