"""
Solution for Exercise 4: Feature Importance
Chapter 10 - Decision Trees
Difficulty: Medium

Implement impurity-based feature importance: for each feature, the total
reduction in impurity across all splits on that feature, weighted by the
fraction of samples reaching each split,

    importance_j = sum_{nodes t splitting on j} (n_t / N) * (I_t - (n_L/n_t) I_L - (n_R/n_t) I_R)

exposed as a ``feature_importances_`` property. ``impurity_importances`` divides
it by its sum, which gives scikit-learn's version. A permutation importance (accuracy drop when one test
column is shuffled) serves as a model-agnostic cross-check. Which feature
matters most for heart disease prediction?
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split

from ml_from_scratch import DecisionTreeClassifier, accuracy_score
from ml_from_scratch.datasets import HEART_FEATURES, load_heart_disease

FIGURE_PATH = "figures/generated/feature_importance.png"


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


def impurity_decrease(tree, n_features: int) -> np.ndarray:
    """Total weighted impurity decrease per feature, from a fitted ``model.tree_``.

    Each node stores its own impurity and sample count, so the decrease
    ``(n_t I_t - n_L I_L - n_R I_R) / N`` can be read straight off the tree.
    """
    decrease = np.zeros(n_features)
    stack = [tree]
    while stack:
        node = stack.pop()
        if node.is_leaf():
            continue
        left, right = node.left, node.right
        decrease[node.feature] += (node.n_samples * node.impurity
                                   - left.n_samples * left.impurity
                                   - right.n_samples * right.impurity) / tree.n_samples
        stack.extend([left, right])
    return decrease


def impurity_importances(tree, n_features: int) -> np.ndarray:
    """``impurity_decrease`` divided by its sum, as scikit-learn reports it."""
    decrease = impurity_decrease(tree, n_features)
    total = decrease.sum()
    return decrease / total if total > 0 else decrease


class ImportanceTree(DecisionTreeClassifier):
    """``DecisionTreeClassifier`` whose ``feature_importances_`` is the book's property.

    The package's own attribute is the same quantity after normalization.
    """

    @property
    def feature_importances_(self) -> np.ndarray | None:
        """Total impurity decrease per feature; ``None`` before ``fit``."""
        tree = getattr(self, "tree_", None)
        return None if tree is None else impurity_decrease(tree, self.n_features_in_)

    @feature_importances_.setter
    def feature_importances_(self, value) -> None:
        """The base class assigns this attribute; the property computes it instead."""


def permutation_importance(
    model, X: np.ndarray, y: np.ndarray, n_repeats: int = 20, seed: int = 0
) -> np.ndarray:
    """Mean drop in accuracy when one column of ``X`` is shuffled, per feature."""
    rng = np.random.default_rng(seed)
    baseline = accuracy_score(y, model.predict(X))
    drops = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        scores = []
        for _ in range(n_repeats):
            X_perm = X.copy()
            X_perm[:, j] = rng.permutation(X_perm[:, j])  # only column j moves
            scores.append(accuracy_score(y, model.predict(X_perm)))
        drops[j] = baseline - np.mean(scores)
    return drops


def plot_importances(
    names: list[str], mdi: np.ndarray, perm: np.ndarray, path: str = FIGURE_PATH
) -> str:
    """Side-by-side horizontal bar charts of the two importances."""
    order = np.argsort(mdi)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    axes[0].barh(np.array(names)[order], mdi[order], color="steelblue")
    axes[0].set(title="Impurity decrease (normalized)", xlabel="importance")
    axes[1].barh(np.array(names)[order], perm[order], color="coral")
    axes[1].set(title="Permutation (test accuracy drop)", xlabel="accuracy drop")
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main(max_depth: int = 4, n_repeats: int = 20, seed: int = 42) -> dict:
    X, y, names = load_heart_data()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    model = ImportanceTree(max_depth=max_depth, random_state=0).fit(X_tr, y_tr)
    print(f"Heart data: {len(X_tr)} train / {len(X_te)} test rows, depth-{max_depth} tree, "
          f"test accuracy {model.score(X_te, y_te):.3f}")

    mdi = impurity_importances(model.tree_, X.shape[1])
    perm = permutation_importance(model, X_te, y_te, n_repeats=n_repeats, seed=seed)
    total = model.feature_importances_
    print(f"\n{'feature':<10} {'total':>7} {'share':>7} {'perm':>7}")
    for j in np.argsort(mdi)[::-1]:
        print(f"{names[j]:<10} {total[j]:>7.4f} {mdi[j]:>7.3f} {perm[j]:>7.3f}")
    top = names[int(np.argmax(mdi))]
    print(f"\nMost important feature by impurity decrease: {top}")
    print(f"Most important feature by permutation:       {names[int(np.argmax(perm))]}")
    print("'total' is the feature_importances_ property; 'share' divides it by its sum.")
    print(f"Saved {plot_importances(names, mdi, perm)}")
    return {"mdi": mdi, "perm": perm, "names": names, "top": top}


if __name__ == "__main__":
    main()
