"""Tests for Chapter 10, Exercise 4: Feature Importance."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def heart_tree(solution):
    X, y, names = solution.load_heart_data()
    X_tr, X_te, y_tr, y_te = solution.train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = solution.DecisionTreeClassifier(max_depth=3, random_state=0).fit(X_tr, y_tr)
    return model, X_tr, X_te, y_tr, y_te, names


def test_importances_match_sklearn(solution, heart_tree) -> None:
    sk_tree = pytest.importorskip("sklearn.tree")
    model, X_tr, _, y_tr, _, _ = heart_tree
    ref = sk_tree.DecisionTreeClassifier(max_depth=3, random_state=0).fit(X_tr, y_tr)
    ours = solution.impurity_importances(model.tree_, X_tr.shape[1])
    np.testing.assert_allclose(ours, ref.feature_importances_, atol=1e-8)


def test_stump_importance_is_one_hot(solution) -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 4))
    y = (X[:, 2] > 0.1).astype(int)
    model = solution.DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y)
    np.testing.assert_allclose(solution.impurity_importances(model.tree_, 4), [0, 0, 1, 0])


def test_importances_are_normalized_and_nonnegative(solution, heart_tree) -> None:
    model, X_tr, *_ = heart_tree
    imp = solution.impurity_importances(model.tree_, X_tr.shape[1])
    assert imp.sum() == pytest.approx(1.0)
    assert np.all(imp >= 0)


def test_permutation_importance_ignores_pure_noise(solution) -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 3))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
    model = solution.DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y)
    perm = solution.permutation_importance(model, X, y, n_repeats=5, seed=0)
    assert perm[0] > 0.2
    assert perm[1] == pytest.approx(0.0, abs=1e-12)  # stump never looks at x1 or x2
    assert perm[2] == pytest.approx(0.0, abs=1e-12)


def test_property_is_the_total_decrease(solution, heart_tree) -> None:
    package_tree, X_tr, _, y_tr, _, _ = heart_tree
    assert solution.ImportanceTree().feature_importances_ is None
    model = solution.ImportanceTree(max_depth=3, random_state=0).fit(X_tr, y_tr)
    total = model.feature_importances_
    # The decreases telescope: root impurity minus the weighted impurity of the leaves.
    leaves = model._leaves(X_tr)
    assert total.sum() == pytest.approx(
        model.tree_.impurity - np.mean([leaf.impurity for leaf in leaves])
    )
    np.testing.assert_allclose(total / total.sum(), package_tree.feature_importances_, atol=1e-12)


def test_tree_without_splits_has_zero_importance(solution) -> None:
    model = solution.ImportanceTree().fit(np.arange(6.0).reshape(3, 2), np.ones(3, dtype=int))
    np.testing.assert_array_equal(model.feature_importances_, [0.0, 0.0])
    np.testing.assert_array_equal(solution.impurity_importances(model.tree_, 2), [0.0, 0.0])


def test_plot_is_written(solution) -> None:
    names = ["a", "b"]
    path = solution.plot_importances(names, np.array([0.7, 0.3]), np.array([0.1, 0.0]))
    assert Path(path).is_file()


def test_starter_shows_its_todos(starter, capsys) -> None:
    starter.main()
    assert "TODO" in capsys.readouterr().out


@pytest.mark.slow
def test_main_runs_end_to_end(solution) -> None:
    out = solution.main()
    assert out["top"] in out["names"]
    assert Path("figures/generated/feature_importance.png").is_file()
