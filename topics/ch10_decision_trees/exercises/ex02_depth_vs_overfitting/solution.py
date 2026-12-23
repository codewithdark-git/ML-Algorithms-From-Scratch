"""
Solution for Exercise 2: Depth vs Overfitting
Chapter 10 - Decision Trees
Difficulty: Easy

Drop the duplicate rows of the heart data, then train trees with ``max_depth``
from 1 to 20 on ten different splits. The mean curves show where overfitting
begins; the best depth of each split shows how far one split can mislead you.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split

from ml_from_scratch import DecisionTreeClassifier, accuracy_score
from ml_from_scratch.datasets import HEART_FEATURES, load_heart_disease

FIGURE_PATH = "figures/generated/depth_vs_overfitting.png"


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


def count_nodes(node) -> int:
    """Total number of nodes (internal + leaves) in a fitted tree."""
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
    """Fit one tree per depth and record train accuracy, test accuracy and node count."""
    depths = np.asarray(list(depths))
    train_acc, test_acc, n_nodes = [], [], []
    for depth in depths:
        model = DecisionTreeClassifier(
            max_depth=int(depth), min_samples_leaf=min_samples_leaf, random_state=random_state
        )
        model.fit(X_train, y_train)
        train_acc.append(accuracy_score(y_train, model.predict(X_train)))
        test_acc.append(accuracy_score(y_test, model.predict(X_test)))
        n_nodes.append(count_nodes(model.tree_))
    return {
        "depths": depths,
        "train_acc": np.array(train_acc),
        "test_acc": np.array(test_acc),
        "n_nodes": np.array(n_nodes),
    }


def best_depth(sweep: dict[str, np.ndarray]) -> int:
    """Smallest depth with the highest test accuracy."""
    return int(sweep["depths"][int(np.argmax(sweep["test_acc"]))])


def overfitting_onset(sweep: dict[str, np.ndarray], gap: float = 0.1) -> int | None:
    """First depth at which train accuracy exceeds test accuracy by more than ``gap``."""
    over = np.nonzero(sweep["train_acc"] - sweep["test_acc"] > gap)[0]
    return int(sweep["depths"][over[0]]) if over.size else None


def repeated_sweep(X: np.ndarray, y: np.ndarray, seeds=range(10), depths=range(1, 21)) -> dict:
    """Run ``depth_sweep`` on one stratified 80/20 split per seed.

    ``train_acc`` and ``test_acc`` hold the means over the splits, so
    ``best_depth`` and ``overfitting_onset`` work on the result as well.
    ``test_all`` has one row per split and ``best_per_split`` one depth per split.
    """
    sweeps = []
    for seed in seeds:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=seed, stratify=y
        )
        sweeps.append(depth_sweep(X_tr, y_tr, X_te, y_te, depths=depths))
    test_all = np.array([s["test_acc"] for s in sweeps])
    return {
        "depths": sweeps[0]["depths"],
        "train_acc": np.mean([s["train_acc"] for s in sweeps], axis=0),
        "test_acc": test_all.mean(axis=0),
        "n_nodes": np.mean([s["n_nodes"] for s in sweeps], axis=0),
        "test_all": test_all,
        "best_per_split": np.array([best_depth(s) for s in sweeps]),
    }


def plot_sweep(sweep: dict[str, np.ndarray], path: str = FIGURE_PATH) -> str:
    """Mean train/test accuracy against depth, and the best depth of every split."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    depths = sweep["depths"]
    axes[0].plot(depths, sweep["train_acc"], "o-", label="train (mean)")
    axes[0].plot(depths, sweep["test_acc"], "s-", label="test (mean)")
    spread = sweep["test_all"].std(axis=0)
    axes[0].fill_between(depths, sweep["test_acc"] - spread, sweep["test_acc"] + spread,
                         alpha=0.2, color="C1", label="test, 1 std over splits")
    axes[0].axvline(best_depth(sweep), color="gray", ls="--", label="best mean depth")
    axes[0].set(xlabel="max_depth", ylabel="accuracy", title="Accuracy vs depth")
    axes[0].legend(loc="center right")
    axes[0].grid(alpha=0.3)
    counts = [int(np.sum(sweep["best_per_split"] == d)) for d in depths]
    axes[1].bar(depths, counts, color="C2")
    axes[1].set(xlabel="best max_depth", ylabel="number of splits", title="Best depth per split")
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main(max_depth: int = 20, n_splits: int = 10) -> dict:
    X, y, _ = load_heart_data()
    sweep = repeated_sweep(X, y, seeds=range(n_splits), depths=range(1, max_depth + 1))
    print(f"Heart data without duplicates: {len(X)} rows, mean over {n_splits} splits")
    print(f"{'depth':>5} {'train':>7} {'test':>7} {'nodes':>6}")
    for d, tr, te, n in zip(sweep["depths"], sweep["train_acc"], sweep["test_acc"],
                            sweep["n_nodes"]):
        print(f"{d:>5} {tr:>7.3f} {te:>7.3f} {n:>6.1f}")

    best = best_depth(sweep)
    per_split = sweep["best_per_split"]
    print(f"\nBest depth on average: {best} (mean test accuracy {sweep['test_acc'].max():.3f})")
    print(f"Past depth {best} the training accuracy keeps rising while the test accuracy does")
    print(f"not beat that value: overfitting begins at depth {best + 1}. The train-test gap "
          f"first exceeds 0.10 at depth {overfitting_onset(sweep)}.")
    print(f"Best depth of each split: {per_split.tolist()} "
          f"(from {per_split.min()} to {per_split.max()})")
    print(f"Saved {plot_sweep(sweep)}")
    return sweep


if __name__ == "__main__":
    main()
