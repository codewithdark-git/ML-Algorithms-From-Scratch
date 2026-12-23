"""
Starter for Exercise 3: Manual Tree Trace
Chapter 10 - Decision Trees
Difficulty: Medium

Build a small synthetic dataset (20-30 points), print the full tree, trace one
test example through it by hand and check that your traced class matches
``tree.predict()``. Fill in the TODOs, then run this file.
"""

from __future__ import annotations

import numpy as np

from ml_from_scratch import DecisionTreeClassifier

FEATURE_NAMES = ["x0", "x1"]


def make_toy_data(n_samples: int = 24, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Two noisy 2-D classes rounded to 1 decimal (provided)."""
    rng = np.random.default_rng(seed)
    y = np.arange(n_samples) % 2
    centers = np.array([[2.0, 2.0], [4.0, 3.5]])
    X = np.round(centers[y] + rng.normal(scale=1.0, size=(n_samples, 2)), 1)
    return X, y


def gini(y: np.ndarray) -> float:
    """Gini impurity 1 - sum_k p_k^2 (0.0 for an empty array)."""
    # TODO
    raise NotImplementedError("TODO: implement gini")


def entropy(y: np.ndarray) -> float:
    """Entropy -sum_k p_k log2 p_k (0.0 for an empty array)."""
    # TODO
    raise NotImplementedError("TODO: implement entropy")


def split_gain(X: np.ndarray, y: np.ndarray, feature: int, threshold: float) -> float:
    """Gini gain of the split ``X[:, feature] <= threshold``.

    gain = gini(parent) - (n_left * gini(left) + n_right * gini(right)) / n
    """
    # TODO
    raise NotImplementedError("TODO: implement split_gain")


def best_split(X: np.ndarray, y: np.ndarray) -> tuple[int, float, float]:
    """Try every midpoint between sorted unique values of every feature.

    Return ``(feature, threshold, gain)`` of the split with the largest gain.
    """
    # TODO
    raise NotImplementedError("TODO: implement best_split")


def tree_to_text(node, feature_names: list[str] = FEATURE_NAMES, depth: int = 0) -> str:
    """Indented text rendering of ``model.tree_``: one line per node."""
    # TODO: leaves have node.value; internal nodes have feature, threshold, left, right.
    raise NotImplementedError("TODO: implement tree_to_text")


def trace(node, x: np.ndarray, feature_names: list[str] = FEATURE_NAMES) -> tuple[list[str], int]:
    """Follow ``x`` from the root to a leaf.

    Go left when ``x[node.feature] <= node.threshold``. Return a list of
    human-readable steps (each ending in ``"-> left"`` or ``"-> right"``) and the
    leaf's class.
    """
    # TODO
    raise NotImplementedError("TODO: implement trace")


def main() -> None:
    X, y = make_toy_data()
    print(f"Toy data: {len(X)} points, class counts {np.bincount(y)}")
    try:
        print("Root gini:", gini(y), "entropy:", entropy(y))
        print("Hand-computed best split:", best_split(X, y))
        model = DecisionTreeClassifier(random_state=0).fit(X, y)
        print(tree_to_text(model.tree_))
        x = np.array([3.1, 2.4])
        steps, cls = trace(model.tree_, x)
        print("\n".join(steps))
        print("traced", cls, "predict", model.predict(x[None, :])[0])
    except NotImplementedError as exc:
        print(f"Not done yet: {exc}")


if __name__ == "__main__":
    main()
