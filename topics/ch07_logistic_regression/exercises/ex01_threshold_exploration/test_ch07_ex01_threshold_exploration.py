"""Tests for Chapter 7, Exercise 1: Threshold Exploration."""

import numpy as np
import pytest
from sklearn.metrics import f1_score, precision_score, recall_score


@pytest.fixture(scope="module")
def heart_scores(solution):
    X_train, X_test, y_train, y_test = solution.load_heart_split()
    return y_test, solution.disease_probabilities(X_train, X_test, y_train)


def test_counts_on_a_hand_worked_example(solution) -> None:
    y_true = np.array([1, 1, 1, 0, 0])
    proba = np.array([0.9, 0.5, 0.2, 0.6, 0.1])
    r = solution.threshold_metrics(y_true, proba, 0.5)  # 0.5 itself counts as positive
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (2, 1, 1, 1)
    assert r["precision"] == pytest.approx(2 / 3)
    assert r["recall"] == pytest.approx(2 / 3)
    assert r["f1"] == pytest.approx(2 / 3)


def test_labels_mean_disease(solution) -> None:
    X_train, X_test, y_train, y_test = solution.load_heart_split()
    assert (len(y_train), len(y_test)) == (820, 205)
    assert y_train.sum() + y_test.sum() == 499  # rows with disease after recoding
    # Sick patients reach a lower maximum heart rate (column 7).
    assert X_train[y_train == 1, 7].mean() < X_train[y_train == 0, 7].mean() - 10


@pytest.mark.parametrize(
    ("threshold", "precision", "recall"),
    [(0.3, 0.7739, 0.89), (0.5, 0.8721, 0.75), (0.7, 0.9286, 0.65)],
)
def test_matches_the_table_in_the_chapter(
    solution, heart_scores, threshold, precision, recall
) -> None:
    r = solution.threshold_metrics(*heart_scores, threshold)
    # One patient more or less moves recall by 0.01, so allow about two patients.
    assert r["precision"] == pytest.approx(precision, abs=0.02)
    assert r["recall"] == pytest.approx(recall, abs=0.02)


def test_agrees_with_sklearn_metrics(solution, heart_scores) -> None:
    y_test, proba = heart_scores
    for t in solution.THRESHOLDS:
        r = solution.threshold_metrics(y_test, proba, t)
        y_pred = (proba >= t).astype(int)
        assert r["precision"] == pytest.approx(precision_score(y_test, y_pred))
        assert r["recall"] == pytest.approx(recall_score(y_test, y_pred))
        assert r["f1"] == pytest.approx(f1_score(y_test, y_pred))


def test_recall_never_rises_with_the_threshold(solution, heart_scores) -> None:
    thresholds = np.linspace(0, 1, 21)
    recalls = [solution.threshold_metrics(*heart_scores, t)["recall"] for t in thresholds]
    assert recalls[0] == 1.0
    assert np.all(np.diff(recalls) <= 0)


def test_nothing_predicted_positive(solution) -> None:
    r = solution.threshold_metrics(np.array([0, 1]), np.array([0.2, 0.4]), 0.9)
    assert (r["precision"], r["recall"], r["f1"]) == (0.0, 0.0, 0.0)


def test_starter_runs_to_its_first_todo(starter, capsys) -> None:
    starter.main()
    assert "TODO" in capsys.readouterr().out


def test_main_runs_end_to_end(solution, capsys) -> None:
    rows = solution.main()
    assert [r["threshold"] for r in rows] == [0.3, 0.5, 0.7]
    assert "missed patients" in capsys.readouterr().out
