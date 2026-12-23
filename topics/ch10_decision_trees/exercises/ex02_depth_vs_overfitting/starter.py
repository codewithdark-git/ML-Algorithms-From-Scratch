"""
Starter for Exercise 2: Depth vs Overfitting
Chapter 10 - Decision Trees
Difficulty: Easy

Drop the duplicate rows of the heart data, train trees with ``max_depth`` from
1 to 20 on ten splits (seeds 0 to 9), and plot the mean train and test accuracy
against depth. Where does overfitting begin, which depth is best on average, and
how much does the best depth move? Fill in the TODOs, then run this file.
"""

from __future__ import annotations

import os  # noqa: F401

import matplotlib.pyplot as plt  # noqa: F401
import numpy as np
from sklearn.model_selection import train_test_split  # noqa: F401

from ml_from_scratch import DecisionTreeClassifier, accuracy_score  # noqa: F401
from ml_from_scratch.datasets import HEART_FEATURES, load_heart_disease

FIGURE_PATH = "figures/generated/depth_vs_overfitting.png"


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


def count_nodes(node) -> int:
    """Total number of nodes in a fitted tree (provided)."""
    if node.is_leaf():
        return 1
    return 1 + count_nodes(node.left) + count_nodes(node.right)


def depth_sweep(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    depths=range(1, 21),
    min_samples_leaf: int = 1,
    random_state: int = 0,
) -> dict[str, np.ndarray]:
    """Fit one tree per depth.

    Return a dict of arrays: ``"depths"``, ``"train_acc"``, ``"test_acc"`` and
    ``"n_nodes"`` (use ``count_nodes(model.tree_)``).
    """
    # TODO: loop over depths, fit DecisionTreeClassifier(max_depth=..., ...), record metrics.
    raise NotImplementedError("TODO: implement depth_sweep")


def best_depth(sweep: dict[str, np.ndarray]) -> int:
    """Smallest depth with the highest test accuracy."""
    # TODO: use np.argmax on sweep["test_acc"].
    raise NotImplementedError("TODO: implement best_depth")


def overfitting_onset(sweep: dict[str, np.ndarray], gap: float = 0.1) -> int | None:
    """First depth whose train accuracy exceeds test accuracy by more than ``gap``.

    Return ``None`` if the gap never exceeds ``gap``.
    """
    # TODO
    raise NotImplementedError("TODO: implement overfitting_onset")


def repeated_sweep(X: np.ndarray, y: np.ndarray, seeds=range(10), depths=range(1, 21)) -> dict:
    """Run ``depth_sweep`` on one stratified 80/20 split per seed.

    ``train_acc`` and ``test_acc`` hold the means over the splits, so
    ``best_depth`` and ``overfitting_onset`` work on the result as well.
    ``test_all`` has one row per split and ``best_per_split`` one depth per split.
    """
    # TODO: call train_test_split(..., test_size=0.2, random_state=seed, stratify=y)
    # and depth_sweep once per seed, then average.
    raise NotImplementedError("TODO: implement repeated_sweep")


def plot_sweep(sweep: dict[str, np.ndarray], path: str = FIGURE_PATH) -> str:
    """Plot mean train/test accuracy against depth, save to ``path`` and return it."""
    # TODO: plot, then os.makedirs(os.path.dirname(path), exist_ok=True) and savefig.
    raise NotImplementedError("TODO: implement plot_sweep")


def main() -> None:
    X, y, _ = load_heart_data()
    print(f"Heart data without duplicates: {len(X)} rows")
    try:
        sweep = repeated_sweep(X, y)
        print("Best depth on average:", best_depth(sweep))
        print("Best depth per split:", sweep["best_per_split"])
        print("Gap above 0.1 from depth:", overfitting_onset(sweep))
        print("Saved", plot_sweep(sweep))
    except NotImplementedError as exc:
        print(f"Not done yet: {exc}")


if __name__ == "__main__":
    main()
