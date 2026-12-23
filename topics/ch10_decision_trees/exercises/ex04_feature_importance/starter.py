"""
Starter for Exercise 4: Feature Importance
Chapter 10 - Decision Trees
Difficulty: Medium

Implement impurity-based feature importance: for each feature, the total
reduction in impurity over all splits on that feature, weighted by the fraction
of samples reaching each split. Cross-check it with a
permutation importance. Which feature matters most for heart disease?
Fill in the TODOs, then run this file.
"""

from __future__ import annotations

import os  # noqa: F401

import matplotlib.pyplot as plt  # noqa: F401
import numpy as np
from sklearn.model_selection import train_test_split  # noqa: F401

from ml_from_scratch import DecisionTreeClassifier, accuracy_score  # noqa: F401
from ml_from_scratch.datasets import HEART_FEATURES, load_heart_disease

FIGURE_PATH = "figures/generated/feature_importance.png"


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


class ImportanceTree(DecisionTreeClassifier):
    """``DecisionTreeClassifier`` with your own ``feature_importances_`` property."""

    @property
    def feature_importances_(self) -> np.ndarray | None:
        """Total impurity decrease per feature; ``None`` before ``fit``.

        Every node has ``impurity`` and ``n_samples``; internal nodes also have
        ``feature``, ``left`` and ``right``. For each internal node add
        ``(n_t * I_t - n_L * I_L - n_R * I_R) / N`` to its feature, where N is
        the root's ``n_samples``.
        """
        if getattr(self, "tree_", None) is None:
            return None
        # TODO: walk self.tree_ (recursion or an explicit stack);
        # self.n_features_in_ is the number of features.
        raise NotImplementedError("TODO: implement feature_importances_")

    @feature_importances_.setter
    def feature_importances_(self, value) -> None:
        """The base class assigns this attribute; the property computes it instead."""


def permutation_importance(
    model, X: np.ndarray, y: np.ndarray, n_repeats: int = 20, seed: int = 0
) -> np.ndarray:
    """Mean accuracy drop when column j of ``X`` alone is shuffled, per feature.

    Use ``rng = np.random.default_rng(seed)`` and shuffle a copy of X.
    """
    # TODO
    raise NotImplementedError("TODO: implement permutation_importance")


def plot_importances(
    names: list[str], mdi: np.ndarray, perm: np.ndarray, path: str = FIGURE_PATH
) -> str:
    """Bar charts of both importances; save to ``path`` and return it."""
    # TODO
    raise NotImplementedError("TODO: implement plot_importances")


def main() -> None:
    X, y, names = load_heart_data()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = ImportanceTree(max_depth=4, random_state=0).fit(X_tr, y_tr)
    print(f"Test accuracy: {model.score(X_te, y_te):.3f}")
    try:
        mdi = model.feature_importances_
        perm = permutation_importance(model, X_te, y_te)
        print("Most important (MDI):", names[int(np.argmax(mdi))])
        print("Most important (permutation):", names[int(np.argmax(perm))])
        print("Saved", plot_importances(names, mdi, perm))
    except NotImplementedError as exc:
        print(f"Not done yet: {exc}")


if __name__ == "__main__":
    main()
