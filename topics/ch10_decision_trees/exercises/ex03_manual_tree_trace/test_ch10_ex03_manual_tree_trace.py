"""Tests for Chapter 10, Exercise 3: Manual Tree Trace."""

import numpy as np
import pytest


def test_impurity_closed_forms(solution) -> None:
    assert solution.gini(np.array([0, 0, 1, 1])) == pytest.approx(0.5)
    assert solution.entropy(np.array([0, 0, 1, 1])) == pytest.approx(1.0)
    assert solution.gini(np.array([1, 1, 1])) == 0.0
    assert solution.entropy(np.array([0, 0, 0, 1])) == pytest.approx(0.811278, abs=1e-6)


def test_manual_root_split_matches_tree(solution) -> None:
    X, y = solution.make_toy_data()
    assert 20 <= len(X) <= 30
    feature, threshold, gain = solution.best_split(X, y)
    model = solution.DecisionTreeClassifier(criterion="gini", max_depth=1).fit(X, y)
    root = model.tree_
    tree_gain = solution.split_gain(X, y, root.feature, root.threshold)
    # The tree may break an exact tie differently, but never with a lower gain.
    assert tree_gain == pytest.approx(gain, abs=1e-12)
    assert (root.feature, root.threshold) == (feature, pytest.approx(threshold))


def test_trace_agrees_with_predict_for_every_point(solution) -> None:
    X, y = solution.make_toy_data()
    model = solution.DecisionTreeClassifier(random_state=0).fit(X, y)
    rng = np.random.default_rng(0)
    probes = np.vstack([X, rng.uniform(0, 6, size=(20, 2))])
    preds = model.predict(probes)
    for x, p in zip(probes, preds):
        steps, cls = solution.trace(model.tree_, x)
        assert cls == p
        assert all(("-> left" in s) or ("-> right" in s) for s in steps)


def test_tree_text_has_one_more_leaf_than_splits(solution) -> None:
    X, y = solution.make_toy_data()
    model = solution.DecisionTreeClassifier(random_state=0).fit(X, y)
    text = solution.tree_to_text(model.tree_)
    lines = text.strip().splitlines()
    n_leaves = sum("leaf:" in line for line in lines)
    assert n_leaves == len(lines) - n_leaves + 1
    # Two spaces per level: the children of the root are the only lines at depth 1.
    depths = [(len(line) - len(line.lstrip())) // 2 for line in lines]
    assert depths[:2] == [0, 1] and depths.count(1) == 2


def test_starter_is_importable(starter) -> None:
    assert starter.__doc__
    with pytest.raises(NotImplementedError):
        starter.gini(np.array([0, 1]))


@pytest.mark.slow
def test_main_runs_end_to_end(solution) -> None:
    out = solution.main()
    assert out["traced"] == out["predicted"]
