"""
Starter for Exercise 5: Pruning
Chapter 10 - Decision Trees
Difficulty: Hard

Add ``prune(X_val, y_val)`` to the tree (reduced error pruning). Compare test
accuracy and number of leaves before and after pruning, on all rows of the heart
data and on the unique rows. Fill in the TODOs, then run this file.
"""

from __future__ import annotations

import copy  # noqa: F401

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


def count_leaves(node) -> int:
    """Number of leaves in a fitted tree (provided)."""
    if node.is_leaf():
        return 1
    return count_leaves(node.left) + count_leaves(node.right)


class ReducedErrorPrunedTree(DecisionTreeClassifier):
    """``DecisionTreeClassifier`` with reduced error pruning (fit is provided)."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ReducedErrorPrunedTree":
        super().fit(X, y)
        # Internal nodes do not store a class, so keep the training data: a pruned
        # node predicts the majority class of the training rows that reach it.
        self._X_fit = np.asarray(X, dtype=float)
        self._y_fit = np.asarray(y).ravel()
        return self

    def prune(self, X_val: np.ndarray, y_val: np.ndarray) -> "ReducedErrorPrunedTree":
        """Prune ``self.tree_`` in place against a validation set and return self.

        Work bottom up (prune both children first). At each internal node,
        compare the validation errors of the subtree with those of a single leaf
        built by ``self._create_leaf(y_train_at_node, node.impurity, node.n_samples)``;
        replace the node by that leaf when it makes no more errors.
        ``self._traverse(x, node)`` predicts one row with a subtree. Recompute
        ``self._compute_feature_importances()`` at the end.
        """
        # TODO: write a recursive helper _prune(node, ...) that also
        # routes the training and validation rows down the tree.
        raise NotImplementedError("TODO: implement prune")


def prune_experiment(X: np.ndarray, y: np.ndarray, seed: int = 0) -> dict:
    """20% test rows, then 25% of the training rows for validation; full vs pruned tree.

    Return ``{"full": {...}, "pruned": {...}}`` with ``leaves``, ``train_acc``,
    ``val_acc`` and ``test_acc`` for each. Prune a ``copy.deepcopy`` of the full tree.
    """
    # TODO: two calls to train_test_split (stratified), then fit / prune / score.
    raise NotImplementedError("TODO: implement prune_experiment")


def main() -> None:
    for title, dedupe in (("all rows", False), ("unique rows", True)):
        X, y, _ = load_heart_data(dedupe=dedupe)
        print(f"Heart data, {title}: {len(X)}")
        try:
            for seed in range(3):
                print(seed, prune_experiment(X, y, seed=seed))
        except NotImplementedError as exc:
            print(f"Not done yet: {exc}")


if __name__ == "__main__":
    main()
