"""Tests for Chapter 10, Exercise 1: Entropy vs Gini."""

import numpy as np
import pytest


@pytest.fixture(scope="module")
def heart_split(solution):
    X, y, names = solution.load_heart_data()
    X_tr, X_te, y_tr, y_te = solution.train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_tr, X_te, y_tr, y_te, names


def test_heart_data_is_deduplicated(solution) -> None:
    X, y, names = solution.load_heart_data()
    assert X.shape == (302, 13)
    assert len(names) == 13
    assert set(np.unique(y)) == {0, 1}
    assert y.sum() == 138  # 1 = disease
    rows = np.column_stack([X, y])
    assert len(np.unique(rows, axis=0)) == len(rows)


def test_root_split_matches_sklearn(solution, heart_split) -> None:
    sk_tree = pytest.importorskip("sklearn.tree")
    X_tr, X_te, y_tr, y_te, _ = heart_split
    res = solution.compare_criteria(X_tr, y_tr, X_te, y_te, max_depth=2)
    for criterion in ("gini", "entropy"):
        ref = sk_tree.DecisionTreeClassifier(criterion=criterion, max_depth=1, random_state=0)
        ref.fit(X_tr, y_tr)
        feat, thr = res[criterion]["splits"][0]
        assert feat == ref.tree_.feature[0]
        assert thr == pytest.approx(ref.tree_.threshold[0], abs=1e-6)


def test_accuracies_and_depth_are_sane(solution, heart_split) -> None:
    X_tr, X_te, y_tr, y_te, names = heart_split
    res = solution.compare_criteria(X_tr, y_tr, X_te, y_te, max_depth=3)
    for criterion in ("gini", "entropy"):
        assert 0.6 <= res[criterion]["test_acc"] <= 1.0
        # A depth-3 binary tree has at most 2^3 - 1 = 7 internal nodes.
        assert 1 <= len(res[criterion]["splits"]) <= 7
        text = solution.tree_to_text(res[criterion]["model"].tree_, names)
        assert text.count("leaf:") == len(res[criterion]["splits"]) + 1


def test_shared_splits_of_a_tree_with_itself_and_with_a_stump(solution, heart_split) -> None:
    X_tr, X_te, y_tr, y_te, _ = heart_split
    res = solution.compare_criteria(X_tr, y_tr, X_te, y_te, max_depth=3)["gini"]
    root = res["model"].tree_
    assert solution.count_shared_splits(root, root) == len(res["splits"])
    stump = solution.DecisionTreeClassifier(max_depth=1).fit(X_tr, y_tr).tree_
    assert solution.count_shared_splits(root, stump) == 1


def test_repeated_comparison_shapes(solution) -> None:
    X, y, _ = solution.load_heart_data()
    accs = solution.repeated_comparison(X, y, n_repeats=2, max_depth=2, seed=0)
    assert accs["gini"].shape == accs["entropy"].shape == (2,)
    assert np.all((accs["gini"] > 0.5) & (accs["entropy"] > 0.5))


def test_starter_is_importable(starter) -> None:
    assert starter.__doc__
    with pytest.raises(NotImplementedError):
        starter.collect_splits(None)


@pytest.mark.slow
def test_main_runs_end_to_end(solution) -> None:
    out = solution.main()
    assert set(out["repeated"]) == {"gini", "entropy"}
