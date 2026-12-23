"""Tests for Chapter 10, Exercise 5: Pruning."""

import copy

import numpy as np
import pytest


def _noisy_data(n=240, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    flip = rng.random(n) < 0.15
    y[flip] = 1 - y[flip]
    return X, y


@pytest.fixture(scope="module")
def fitted(solution):
    X, y = _noisy_data()
    X_tr, y_tr = X[:160], y[:160]
    X_val, y_val = X[160:], y[160:]
    full = solution.ReducedErrorPrunedTree(random_state=0).fit(X_tr, y_tr)
    pruned = copy.deepcopy(full).prune(X_val, y_val)
    return full, pruned, X_tr, y_tr, X_val, y_val


def test_pruning_never_hurts_validation_and_shrinks_tree(solution, fitted) -> None:
    full, pruned, _, _, X_val, y_val = fitted
    assert pruned.score(X_val, y_val) >= full.score(X_val, y_val)
    n_full = solution.count_leaves(full.tree_)
    n_pruned = solution.count_leaves(pruned.tree_)
    # 15% label noise makes the full tree memorize; pruning must remove a lot of it.
    assert n_pruned < 0.5 * n_full


def test_pruning_is_idempotent(solution, fitted) -> None:
    _, pruned, _, _, X_val, y_val = fitted
    again = copy.deepcopy(pruned).prune(X_val, y_val)
    assert solution.count_leaves(again.tree_) == solution.count_leaves(pruned.tree_)


def test_pruning_on_training_set_changes_nothing(solution, fitted) -> None:
    full, _, X_tr, y_tr, _, _ = fitted
    assert full.score(X_tr, y_tr) == 1.0  # unique continuous rows -> perfect fit
    same = copy.deepcopy(full).prune(X_tr, y_tr)
    assert solution.count_leaves(same.tree_) == solution.count_leaves(full.tree_)


def test_prune_experiment_on_heart_data(solution) -> None:
    X, y, _ = solution.load_heart_data()
    res = solution.prune_experiment(X, y, seed=0)
    assert res["pruned"]["leaves"] <= res["full"]["leaves"]
    assert res["pruned"]["val_acc"] >= res["full"]["val_acc"]
    assert res["full"]["train_acc"] >= 0.99
    assert 0.55 <= res["pruned"]["test_acc"] <= 1.0


def test_prune_returns_self_and_handles_an_empty_validation_set(solution, fitted) -> None:
    full, _, X_tr, y_tr, _, _ = fitted
    tree = copy.deepcopy(full)
    assert tree.prune(X_tr[:0], y_tr[:0]) is tree
    # No validation row argues for any split, so only the majority class is left.
    assert solution.count_leaves(tree.tree_) == 1
    assert tree.predict(X_tr[:1])[0] == np.bincount(y_tr).argmax()


def test_starter_shows_its_todos(starter, capsys) -> None:
    starter.main()
    assert "TODO" in capsys.readouterr().out


def test_run_version_reports_the_mean_change(solution, monkeypatch, capsys) -> None:
    def fake(X, y, seed):
        full = {"leaves": 40, "val_acc": 0.7, "test_acc": 0.70}
        return {"full": full, "pruned": {"leaves": 10, "val_acc": 0.8, "test_acc": 0.70 + seed}}

    monkeypatch.setattr(solution, "prune_experiment", fake)
    solution.run_version("toy", np.zeros((5, 1)), np.zeros(5), [0.1, 0.2, -0.06])
    out = capsys.readouterr().out
    assert "Mean leaves 40.0 -> 10.0; mean test accuracy change +0.080" in out
    assert "(better 2x, worse 1x, same 0x)" in out


@pytest.mark.slow
def test_main_shows_that_pruning_hurts_only_with_repeated_rows(solution) -> None:
    results = solution.main()

    def mean_gain(name):
        return np.mean([r["pruned"]["test_acc"] - r["full"]["test_acc"] for r in results[name]])

    assert len(results["all rows"]) == len(results["unique rows"]) == 10
    assert mean_gain("all rows") < 0 < mean_gain("unique rows")
