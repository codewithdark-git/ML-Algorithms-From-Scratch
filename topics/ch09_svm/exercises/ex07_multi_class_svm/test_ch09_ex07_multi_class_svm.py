"""Tests for Chapter 9, Exercise 7: Multi-class SVM."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def iris(solution):
    data = solution.load_iris_split()
    return data, solution.fit_both(data[0], data[2])


def test_both_strategies_classify_iris(iris) -> None:
    (_, X_test, _, y_test), models = iris
    for model in models.values():
        assert model.score(X_test, y_test) >= 0.9


def test_one_vs_one_agrees_with_sklearn(iris) -> None:
    svm = pytest.importorskip("sklearn.svm")
    (X_train, X_test, y_train, _), models = iris
    ref = svm.SVC(C=1.0, gamma="scale").fit(X_train, y_train)
    assert np.mean(models["OvO"].predict(X_test) == ref.predict(X_test)) >= 0.95


def test_number_of_binary_models_and_string_labels(solution) -> None:
    rng = np.random.default_rng(0)
    y = np.repeat(np.array(["a", "b", "c", "d"]), 10)
    centers = {"a": (0, 0), "b": (6, 0), "c": (0, 6), "d": (6, 6)}
    X = np.array([centers[label] for label in y]) + rng.normal(scale=0.5, size=(40, 2))
    models = solution.fit_both(X, y)
    assert len(models["OvR"].models_) == 4
    assert len(models["OvO"].models_) == 6
    for model in models.values():
        np.testing.assert_array_equal(model.predict(X), y)


def test_two_classes_reduce_to_the_binary_svm(solution, iris) -> None:
    (X_train, X_test, y_train, _), _ = iris
    rows = y_train > 0
    models = solution.fit_both(X_train[rows], y_train[rows])
    binary = solution.KernelSVM(selection="max_violation").fit(X_train[rows], y_train[rows])
    assert len(models["OvO"].models_) == 1
    np.testing.assert_array_equal(models["OvO"].predict(X_test), binary.predict(X_test))


def test_starter_shows_its_todos(starter, capsys) -> None:
    starter.main()
    assert "TODO" in capsys.readouterr().out


def test_main_runs_end_to_end(solution) -> None:
    solution.main()
    assert Path(solution.FIGURE_PATH).is_file()
