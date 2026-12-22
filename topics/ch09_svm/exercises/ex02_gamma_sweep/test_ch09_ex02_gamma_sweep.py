"""Tests for Chapter 9, Exercise 2: Gamma Sweep."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def sweep(solution):
    data = solution.load_moons()
    return data, solution.gamma_sweep(*data)


def test_training_accuracy_rises_with_gamma(sweep) -> None:
    _, results = sweep
    assert [r["gamma"] for r in results] == [0.1, 1.0, 10.0]
    accuracies = [r["train_acc"] for r in results]
    assert accuracies == sorted(accuracies)
    assert accuracies[1] == pytest.approx(0.98)  # the value Chapter 9 prints for gamma = 1
    assert results[0]["test_acc"] < 0.9 < results[1]["test_acc"]


def test_small_gamma_has_the_most_support_vectors_at_the_bound(sweep) -> None:
    _, (low, mid, high) = sweep
    assert low["n_sv"] > mid["n_sv"] < high["n_sv"]
    assert low["n_at_bound"] > mid["n_at_bound"]


def test_predictions_match_sklearn(sweep) -> None:
    svm = pytest.importorskip("sklearn.svm")
    (X_train, y_train, X_test, _), results = sweep
    for r in results:
        ref = svm.SVC(C=1.0, gamma=r["gamma"]).fit(X_train, y_train)
        assert np.mean(r["model"].predict(X_test) == ref.predict(X_test)) > 0.99


def test_huge_gamma_memorizes_the_training_set(solution, sweep) -> None:
    (X_train, y_train, X_test, y_test), (_, _, gamma_10) = sweep
    (r,) = solution.gamma_sweep(X_train, y_train, X_test, y_test, gammas=(1e5,))
    assert r["train_acc"] == 1.0
    assert r["n_sv"] == len(X_train)  # nobody influences anybody else
    assert r["test_acc"] < gamma_10["test_acc"] - 0.05


def test_starter_shows_its_todos(starter, capsys) -> None:
    starter.main()
    assert "TODO" in capsys.readouterr().out


def test_main_runs_end_to_end(solution) -> None:
    solution.main()
    assert Path(solution.FIGURE_PATH).is_file()
