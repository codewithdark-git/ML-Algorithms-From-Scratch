"""
Solution for Exercise 5: Pruning
Chapter 10 - Decision Trees
Difficulty: Hard

Add ``prune(X_val, y_val)`` to the tree: reduced error pruning on a validation
set. Working bottom up, a node becomes a leaf (predicting the majority training
class at that node) whenever the leaf makes no more validation errors than the
subtree it replaces. Compare test accuracy and number of leaves before and
after pruning, on all 1,025 rows and again on the 302 unique rows.
"""

from __future__ import annotations

import copy

import numpy as np
from sklearn.model_selection import train_test_split

from ml_from_scratch import DecisionTreeClassifier, accuracy_score
from ml_from_scratch.datasets import HEART_FEATURES, load_heart_disease


def load_heart_data(dedupe: bool = True) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Heart disease data with y = 1 for disease.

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
    """Number of leaves in a fitted tree."""
    if node.is_leaf():
        return 1
    return count_leaves(node.left) + count_leaves(node.right)


class ReducedErrorPrunedTree(DecisionTreeClassifier):
    """``DecisionTreeClassifier`` with reduced error pruning.

    ``fit`` grows the tree as usual and remembers the training data, because a
    pruned node needs the majority class of the training rows that reach it
    (internal nodes of the package's tree do not store a class).
    """

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ReducedErrorPrunedTree":
        super().fit(X, y)
        self._X_fit = np.asarray(X, dtype=float)
        self._y_fit = np.asarray(y).ravel()
        return self

    def _subtree_predict(self, node, X: np.ndarray) -> np.ndarray:
        return np.array([self._traverse(x, node) for x in X])

    def _prune(self, node, X_tr, y_tr, X_val, y_val):
        """Prune one subtree, given the training and validation rows that reach it.

        Only those validation rows can change their prediction here, so comparing
        errors on them is the same as comparing the whole tree's validation error.
        """
        if node.is_leaf():
            return node
        go_left_tr = X_tr[:, node.feature] <= node.threshold
        go_left_val = X_val[:, node.feature] <= node.threshold
        node.left = self._prune(
            node.left, X_tr[go_left_tr], y_tr[go_left_tr], X_val[go_left_val], y_val[go_left_val]
        )
        node.right = self._prune(
            node.right, X_tr[~go_left_tr], y_tr[~go_left_tr],
            X_val[~go_left_val], y_val[~go_left_val],
        )
        leaf = self._create_leaf(y_tr, node.impurity, node.n_samples)
        subtree_errors = int(np.sum(self._subtree_predict(node, X_val) != y_val)) if len(y_val) else 0
        leaf_errors = int(np.sum(y_val != leaf.value))
        # "<=": prefer the simpler tree when the validation set cannot tell them
        # apart, including nodes that no validation row reaches.
        return leaf if leaf_errors <= subtree_errors else node

    def prune(self, X_val: np.ndarray, y_val: np.ndarray) -> "ReducedErrorPrunedTree":
        """Prune the fitted tree in place against a validation set and return ``self``."""
        X_val = np.asarray(X_val, dtype=float)
        y_val = np.asarray(y_val).ravel()
        # The book's class calls the root ``self.root``; the package calls it ``tree_``.
        self.tree_ = self._prune(self.tree_, self._X_fit, self._y_fit, X_val, y_val)
        self._compute_feature_importances()
        return self


def prune_experiment(X: np.ndarray, y: np.ndarray, seed: int = 0) -> dict:
    """Hold out 20% for testing and 25% of the training rows for validation.

    Grow a full tree on the rest, prune a copy of it, and score both.
    """
    X_rest, X_te, y_rest, y_te = train_test_split(X, y, test_size=0.2, random_state=seed,
                                                  stratify=y)
    X_tr, X_val, y_tr, y_val = train_test_split(X_rest, y_rest, test_size=0.25,
                                                random_state=seed, stratify=y_rest)
    full = ReducedErrorPrunedTree(random_state=0).fit(X_tr, y_tr)
    pruned = copy.deepcopy(full).prune(X_val, y_val)
    out = {}
    for name, model in (("full", full), ("pruned", pruned)):
        out[name] = {
            "leaves": count_leaves(model.tree_),
            "train_acc": accuracy_score(y_tr, model.predict(X_tr)),
            "val_acc": accuracy_score(y_val, model.predict(X_val)),
            "test_acc": accuracy_score(y_te, model.predict(X_te)),
        }
    return out


def run_version(title: str, X: np.ndarray, y: np.ndarray, seeds) -> list[dict]:
    """Print one row per split and the mean change for one version of the data."""
    print(f"\n{title}: {len(X)} rows")
    print(f"{'seed':>4} | {'leaves':>10} | {'val acc':>14} | {'test acc':>14}")
    results = []
    for seed in seeds:
        res = prune_experiment(X, y, seed=seed)
        results.append(res)
        f, p = res["full"], res["pruned"]
        print(f"{seed:>4} | {f['leaves']:>3} -> {p['leaves']:>3} | "
              f"{f['val_acc']:.3f} -> {p['val_acc']:.3f} | "
              f"{f['test_acc']:.3f} -> {p['test_acc']:.3f}")
    gain = np.array([r["pruned"]["test_acc"] - r["full"]["test_acc"] for r in results])
    leaves = np.array([[r["full"]["leaves"], r["pruned"]["leaves"]] for r in results])
    print(f"Mean leaves {leaves[:, 0].mean():.1f} -> {leaves[:, 1].mean():.1f}; "
          f"mean test accuracy change {gain.mean():+.3f} "
          f"(better {np.sum(gain > 0)}x, worse {np.sum(gain < 0)}x, same {np.sum(gain == 0)}x)")
    return results


def main(n_repeats: int = 10, seed: int = 42) -> dict[str, list[dict]]:
    seeds = range(seed, seed + n_repeats)
    results = {}
    for title, dedupe in (("all rows", False), ("unique rows", True)):
        X, y, _ = load_heart_data(dedupe=dedupe)
        results[title] = run_version(title, X, y, seeds)
    print("\nWith repeated rows almost every test row has a copy in the training set, so the")
    print("branches that memorize single patients answer test rows correctly, and cutting them")
    print("costs accuracy. Unique rows have no copies: there the same branches fit noise.")
    return results


if __name__ == "__main__":
    main()
