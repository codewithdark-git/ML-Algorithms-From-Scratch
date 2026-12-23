"""
Starter for Exercise 1: Entropy vs Gini
Chapter 10 - Decision Trees
Difficulty: Easy

Train one tree with ``criterion="gini"`` and one with ``criterion="entropy"`` on
the heart disease data, compare test accuracy, print both trees and check
whether they choose different splits. Fill in the TODOs, then run this file.
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split  # noqa: F401

from ml_from_scratch import DecisionTreeClassifier, accuracy_score  # noqa: F401
from ml_from_scratch.datasets import HEART_FEATURES, load_heart_disease


def load_heart_data(dedupe: bool = True) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Heart disease data with y = 1 for disease (provided).

    ``load_heart_disease`` reads ``data/raw/heart.csv`` and undoes its reversed
    target. The file has 1,025 rows but only 302 unique ones; ``dedupe=True``
    keeps the first copy of each, like ``DataFrame.drop_duplicates``.
    """
    X, y = load_heart_disease()
    if dedupe:
        _, first = np.unique(np.column_stack((X, y)), axis=0, return_index=True)
        first.sort()
        X, y = X[first], y[first]
    return X, y, list(HEART_FEATURES)


def tree_to_text(node, feature_names: list[str], depth: int = 0) -> str:
    """Return an indented text rendering of ``model.tree_``.

    Internal nodes have ``feature``, ``threshold``, ``left``, ``right`` and
    ``n_samples``; leaves (``node.is_leaf()``) have ``value``. Write one line per
    node, e.g. ``"cp <= 0.500 (n=241)"`` or ``"leaf: class=1 (n=37)"``.
    """
    # TODO: recurse into node.left and node.right, indenting by depth.
    raise NotImplementedError("TODO: implement tree_to_text")


def collect_splits(node) -> list[tuple[int, float]]:
    """List the (feature, threshold) pairs of all internal nodes, pre-order."""
    # TODO: return [] for a leaf, otherwise this node's pair followed by the children's.
    raise NotImplementedError("TODO: implement collect_splits")


def compare_criteria(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    max_depth: int = 4,
    random_state: int = 0,
) -> dict:
    """Fit a Gini tree and an entropy tree with identical settings.

    Return ``{"gini": {...}, "entropy": {...}}`` where each inner dict has keys
    ``"model"``, ``"test_acc"`` and ``"splits"`` (from ``collect_splits``).
    """
    # TODO: loop over the two criteria, fit DecisionTreeClassifier, score on the test set.
    raise NotImplementedError("TODO: implement compare_criteria")


def repeated_comparison(
    X: np.ndarray, y: np.ndarray, n_repeats: int = 10, max_depth: int = 4, seed: int = 0
) -> dict[str, np.ndarray]:
    """Repeat the comparison over ``n_repeats`` stratified 80/20 splits.

    Use ``random_state=seed + r`` for repeat ``r`` and return arrays of test
    accuracies keyed by criterion.
    """
    # TODO: call train_test_split and compare_criteria once per repeat.
    raise NotImplementedError("TODO: implement repeated_comparison")


def main() -> None:
    X, y, names = load_heart_data()
    print(f"Heart data: {X.shape[0]} unique rows, {X.shape[1]} features")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    try:
        res = compare_criteria(X_tr, y_tr, X_te, y_te)
        for criterion in ("gini", "entropy"):
            print(f"{criterion}: test accuracy {res[criterion]['test_acc']:.4f}")
            print(tree_to_text(res[criterion]["model"].tree_, names))
        accs = repeated_comparison(X, y)
        print({k: float(v.mean()) for k, v in accs.items()})
    except NotImplementedError as exc:
        print(f"Not done yet: {exc}")


if __name__ == "__main__":
    main()
