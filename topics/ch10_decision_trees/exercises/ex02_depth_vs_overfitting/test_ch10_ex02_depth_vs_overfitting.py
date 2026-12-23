"""Tests for Chapter 10, Exercise 2: Depth vs Overfitting."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def sweep(solution):
    X, y, _ = solution.load_heart_data()
    X_tr, X_te, y_tr, y_te = solution.train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return solution.depth_sweep(X_tr, y_tr, X_te, y_te, depths=range(1, 13))


def test_train_accuracy_is_monotone_and_reaches_fit(sweep) -> None:
    # A deeper greedy tree refines the leaves of a shallower one, so training
    # accuracy can never drop as max_depth grows.
    assert np.all(np.diff(sweep["train_acc"]) >= -1e-12)
    assert sweep["train_acc"][-1] >= 0.99
    assert sweep["train_acc"][-1] - sweep["test_acc"][-1] > 0.05


def test_stump_has_three_nodes_and_size_grows(sweep) -> None:
    assert sweep["n_nodes"][0] == 3
    assert np.all(np.diff(sweep["n_nodes"]) >= 0)
    assert np.all(sweep["n_nodes"] % 2 == 1)  # full binary tree


def test_best_depth_and_onset(solution, sweep) -> None:
    bd = solution.best_depth(sweep)
    assert sweep["test_acc"][bd - 1] == sweep["test_acc"].max()
    assert 0.7 <= sweep["test_acc"].max() <= 1.0
    toy = {
        "depths": np.array([1, 2, 3]),
        "train_acc": np.array([0.7, 0.8, 1.0]),
        "test_acc": np.array([0.7, 0.75, 0.8]),
    }
    assert solution.overfitting_onset(toy, gap=0.1) == 3
    assert solution.overfitting_onset(toy, gap=0.5) is None


def test_repeated_sweep_averages_the_splits(solution) -> None:
    X, y, _ = solution.load_heart_data()
    assert X.shape == (302, 13)
    out = solution.repeated_sweep(X, y, seeds=range(3), depths=range(1, 5))
    assert out["test_all"].shape == (3, 4)
    np.testing.assert_allclose(out["test_acc"], out["test_all"].mean(axis=0))
    for row, best in zip(out["test_all"], out["best_per_split"]):
        assert row[best - 1] == row.max()
    assert Path(solution.plot_sweep(out)).is_file()


def test_starter_shows_its_todos(starter, capsys) -> None:
    starter.main()
    assert "TODO" in capsys.readouterr().out


@pytest.mark.slow
def test_main_runs_end_to_end(solution) -> None:
    sweep = solution.main()
    assert len(sweep["depths"]) == 20
    assert len(sweep["best_per_split"]) == 10
    # Shallow trees win on the unique rows: the full-depth trees are clearly worse.
    assert solution.best_depth(sweep) <= 6
    assert sweep["test_acc"].max() - sweep["test_acc"][-1] > 0.01
