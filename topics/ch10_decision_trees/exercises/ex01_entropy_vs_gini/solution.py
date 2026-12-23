"""
Solution for Exercise 1: Entropy vs Gini
Chapter 10 - Decision Trees
Difficulty: Easy

Train one tree with ``criterion="gini"`` and one with ``criterion="entropy"`` on
the heart disease data, compare their test accuracy, print both tree structures
and check whether they pick different splits. Repeating the comparison over
several random splits shows whether either criterion is consistently better.
"""

from __future__ import annotations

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


def tree_to_text(node, feature_names: list[str], depth: int = 0) -> str:
    """Return an indented text rendering of a fitted tree (``model.tree_``)."""
    pad = "  " * depth
    if node.is_leaf():
        return f"{pad}leaf: class={node.value} (n={node.n_samples})\n"
    text = f"{pad}{feature_names[node.feature]} <= {node.threshold:.3f} (n={node.n_samples})\n"
    return (
        text
        + tree_to_text(node.left, feature_names, depth + 1)
        + tree_to_text(node.right, feature_names, depth + 1)
    )


def collect_splits(node) -> list[tuple[int, float]]:
    """List the (feature, threshold) pairs of all internal nodes, pre-order."""
    if node.is_leaf():
        return []
    return [(int(node.feature), float(node.threshold))] + collect_splits(node.left) + collect_splits(
        node.right
    )


def count_shared_splits(a, b) -> int:
    """Count identical splits at the same position, walking both trees from the root."""
    if a.is_leaf() or b.is_leaf():
        return 0
    if a.feature != b.feature or a.threshold != b.threshold:
        return 0  # below a different split the nodes hold different rows
    return 1 + count_shared_splits(a.left, b.left) + count_shared_splits(a.right, b.right)


def compare_criteria(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    max_depth: int = 4,
    random_state: int = 0,
) -> dict:
    """Fit a Gini tree and an entropy tree with the same settings.

    Returns a dict with the two fitted models, their test accuracies and the
    split lists of each tree.
    """
    result = {}
    for criterion in ("gini", "entropy"):
        model = DecisionTreeClassifier(
            criterion=criterion, max_depth=max_depth, random_state=random_state
        )
        model.fit(X_train, y_train)
        result[criterion] = {
            "model": model,
            "test_acc": accuracy_score(y_test, model.predict(X_test)),
            "splits": collect_splits(model.tree_),
        }
    return result


def repeated_comparison(
    X: np.ndarray, y: np.ndarray, n_repeats: int = 10, max_depth: int = 4, seed: int = 0
) -> dict[str, np.ndarray]:
    """Repeat ``compare_criteria`` over ``n_repeats`` stratified random splits."""
    accs = {"gini": [], "entropy": []}
    for r in range(n_repeats):
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=seed + r, stratify=y
        )
        res = compare_criteria(X_tr, y_tr, X_te, y_te, max_depth=max_depth)
        for criterion in accs:
            accs[criterion].append(res[criterion]["test_acc"])
    return {k: np.array(v) for k, v in accs.items()}


def main(max_depth: int = 4, n_repeats: int = 10, seed: int = 42) -> dict:
    X, y, names = load_heart_data()
    print(f"Heart data: {X.shape[0]} unique rows, {X.shape[1]} features")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    res = compare_criteria(X_tr, y_tr, X_te, y_te, max_depth=max_depth)
    for criterion in ("gini", "entropy"):
        print(f"\n{criterion} tree (max_depth={max_depth}), "
              f"test accuracy {res[criterion]['test_acc']:.4f}")
        print(tree_to_text(res[criterion]["model"].tree_, names), end="")

    g_splits, e_splits = res["gini"]["splits"], res["entropy"]["splits"]
    same_root = g_splits[:1] == e_splits[:1]
    n_shared = count_shared_splits(res["gini"]["model"].tree_, res["entropy"]["model"].tree_)
    print(f"\nSame root split: {same_root}; splits in common: {n_shared} of "
          f"{len(g_splits)} (gini) / {len(e_splits)} (entropy)")

    accs = repeated_comparison(X, y, n_repeats=n_repeats, max_depth=max_depth, seed=seed)
    wins = int(np.sum(accs["gini"] > accs["entropy"]))
    losses = int(np.sum(accs["gini"] < accs["entropy"]))
    print(f"\nOver {n_repeats} random splits:")
    print(f"  gini    mean acc {accs['gini'].mean():.4f} (std {accs['gini'].std():.4f})")
    print(f"  entropy mean acc {accs['entropy'].mean():.4f} (std {accs['entropy'].std():.4f})")
    print(f"  gini better {wins}x, entropy better {losses}x, ties {n_repeats - wins - losses}x")
    print("Both impurities are concave, zero on pure nodes and maximal on 50/50 nodes,")
    print("so they usually rank candidate splits the same way.")
    return {"single": res, "repeated": accs}


if __name__ == "__main__":
    main()
