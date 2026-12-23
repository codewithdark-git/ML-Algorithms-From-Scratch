"""
Solution for Exercise 3: Manual Tree Trace
Chapter 10 - Decision Trees
Difficulty: Medium

Build a small synthetic dataset (24 points), print the full tree, then trace one
test example through the tree by hand and check that the traced class matches
``tree.predict()``. The root split is also recomputed by hand: every midpoint
threshold of every feature is scored by its weighted Gini gain.
"""

from __future__ import annotations

import numpy as np

from ml_from_scratch import DecisionTreeClassifier

FEATURE_NAMES = ["x0", "x1"]


def make_toy_data(n_samples: int = 24, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Two noisy 2-D classes, rounded to 1 decimal so a trace is easy to follow."""
    rng = np.random.default_rng(seed)
    y = np.arange(n_samples) % 2
    centers = np.array([[2.0, 2.0], [4.0, 3.5]])
    X = np.round(centers[y] + rng.normal(scale=1.0, size=(n_samples, 2)), 1)
    return X, y


def gini(y: np.ndarray) -> float:
    """Gini impurity 1 - sum_k p_k^2."""
    if len(y) == 0:
        return 0.0
    p = np.unique(y, return_counts=True)[1] / len(y)
    return float(1.0 - np.sum(p**2))


def entropy(y: np.ndarray) -> float:
    """Entropy -sum_k p_k log2 p_k."""
    if len(y) == 0:
        return 0.0
    p = np.unique(y, return_counts=True)[1] / len(y)
    return float(-np.sum(p * np.log2(p)))


def split_gain(X: np.ndarray, y: np.ndarray, feature: int, threshold: float) -> float:
    """Gini gain of the split ``X[:, feature] <= threshold``."""
    left = X[:, feature] <= threshold
    n, n_left = len(y), int(left.sum())
    weighted = (n_left * gini(y[left]) + (n - n_left) * gini(y[~left])) / n
    return gini(y) - weighted


def best_split(X: np.ndarray, y: np.ndarray) -> tuple[int, float, float]:
    """Exhaustive search over features and midpoints; return (feature, threshold, gain)."""
    best = (-1, np.nan, -np.inf)
    for feature in range(X.shape[1]):
        values = np.unique(X[:, feature])
        for threshold in (values[:-1] + values[1:]) / 2:
            gain = split_gain(X, y, feature, threshold)
            if gain > best[2] + 1e-12:
                best = (feature, float(threshold), gain)
    return best


def tree_to_text(node, feature_names: list[str] = FEATURE_NAMES, depth: int = 0) -> str:
    """Indented text rendering of ``model.tree_``."""
    pad = "  " * depth
    if node.is_leaf():
        return f"{pad}leaf: class={node.value} (n={node.n_samples}, gini={node.impurity:.3f})\n"
    head = (f"{pad}{feature_names[node.feature]} <= {node.threshold:.2f} "
            f"(n={node.n_samples}, gini={node.impurity:.3f})\n")
    return (head + tree_to_text(node.left, feature_names, depth + 1)
            + tree_to_text(node.right, feature_names, depth + 1))


def trace(node, x: np.ndarray, feature_names: list[str] = FEATURE_NAMES) -> tuple[list[str], int]:
    """Follow ``x`` from the root to a leaf; return the decision steps and the leaf class."""
    steps = []
    while not node.is_leaf():
        name, value, thr = feature_names[node.feature], x[node.feature], node.threshold
        go_left = value <= thr
        steps.append(f"{name} = {value:.2f} {'<=' if go_left else '>'} {thr:.2f} -> "
                     f"{'left' if go_left else 'right'}")
        node = node.left if go_left else node.right
    return steps, node.value


def main(seed: int = 3) -> dict:
    X, y = make_toy_data(seed=seed)
    X_test = np.array([[3.1, 2.4]])
    print(f"Toy data: {len(X)} points, class counts {np.bincount(y)}")
    print(f"Root impurity: gini={gini(y):.4f}, entropy={entropy(y):.4f}")

    feature, threshold, gain = best_split(X, y)
    print(f"Hand-computed best root split: {FEATURE_NAMES[feature]} <= {threshold:.2f} "
          f"(Gini gain {gain:.4f})")

    model = DecisionTreeClassifier(criterion="gini", random_state=0).fit(X, y)
    root = model.tree_
    print(f"Tree root split:               {FEATURE_NAMES[root.feature]} <= "
          f"{root.threshold:.2f} (Gini gain {split_gain(X, y, root.feature, root.threshold):.4f})")
    print("\nFull tree:")
    print(tree_to_text(model.tree_), end="")

    steps, traced = trace(model.tree_, X_test[0])
    predicted = model.predict(X_test)[0]
    print(f"\nTrace of x = {X_test[0]}:")
    for i, step in enumerate(steps, 1):
        print(f"  step {i}: {step}")
    print(f"Traced class {traced}, tree.predict() gives {predicted}, match: {traced == predicted}")
    return {"root": (root.feature, root.threshold), "manual": (feature, threshold, gain),
            "traced": traced, "predicted": predicted}


if __name__ == "__main__":
    main()
