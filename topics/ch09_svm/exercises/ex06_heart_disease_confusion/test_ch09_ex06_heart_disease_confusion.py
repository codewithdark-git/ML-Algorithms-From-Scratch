"""Tests for Chapter 9, Exercise 6: Heart Disease Confusion Matrix."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def unique_rows(solution):
    return solution.compare(unique_rows=True)


def test_metrics_from_a_known_confusion_matrix(solution) -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1])
    y_pred = np.array([0, 0, 0, 1, 1, 1, 1, 0, 0])
    out = solution.evaluate(y_true, y_pred)
    np.testing.assert_array_equal(out["cm"], [[3, 1], [2, 3]])
    assert out["precision"] == pytest.approx(3 / 4)
    assert out["recall"] == pytest.approx(3 / 5)
    assert out["f1"] == pytest.approx(2 / 3)


def test_unique_rows_do_not_leak(solution, unique_rows) -> None:
    X, y = solution.drop_duplicate_rows(*solution.load_heart_disease())
    assert X.shape == (302, 13)
    assert y.sum() == 138  # 1 = disease after the loader's recoding
    assert unique_rows["n_seen"] == 0
    assert (unique_rows["n_train"], unique_rows["n_test"]) == (241, 61)


def test_both_models_beat_the_majority_class_on_unique_rows(unique_rows) -> None:
    for name in ("svm", "logistic"):
        scores = unique_rows[name]
        assert 0.65 < scores["accuracy"] < 0.95  # the majority class scores 33 / 61 = 0.541
        assert scores["cm"].sum() == 61
        assert scores["cm"][1].sum() == 28
        assert scores["recall"] == pytest.approx(scores["cm"][1, 1] / 28)


def test_cv_folds_partition_the_training_rows(solution) -> None:
    rng = np.random.default_rng(0)
    X, y = rng.normal(5.0, 2.0, size=(50, 3)), np.repeat([0, 1], 25)
    folds = solution.cv_folds(X, y)
    assert sum(len(y_score) for *_, y_score in folds) == 50
    for X_fit, y_fit, X_score, y_score in folds:
        assert len(y_fit) + len(y_score) == 50
        np.testing.assert_allclose(X_fit.mean(axis=0), 0, atol=1e-12)
        assert not np.allclose(X_score.mean(axis=0), 0)  # scaled with the fitting rows only


def test_winners_reports_ties(solution) -> None:
    same = dict.fromkeys(solution.METRICS, 0.8)
    better = dict(same, recall=0.9)
    assert set(solution.winners({"svm": same, "logistic": same}).values()) == {"tie"}
    assert solution.winners({"svm": better, "logistic": same})["recall"] == "SVM"


def test_starter_shows_its_todos(starter, capsys) -> None:
    starter.main()
    assert "TODO" in capsys.readouterr().out


@pytest.mark.slow
def test_main_reproduces_the_chapter_grid_search(solution) -> None:
    full = solution.main()["all rows"]
    assert (full["C"], full["gamma"], full["search_score"]) == (1.0, 1.0, 1.0)
    assert full["n_seen"] == 196  # the count Chapter 9 gives
    assert Path(solution.FIGURE_PATH).is_file()
