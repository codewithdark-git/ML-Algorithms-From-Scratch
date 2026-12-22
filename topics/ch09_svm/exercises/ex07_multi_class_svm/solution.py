"""
Solution for Exercise 7: Multi-class SVM (repository extra)
Chapter 9 - Support Vector Machines
Difficulty: Hard

An SVM separates two classes. Build a multi-class classifier from binary SVMs
in two ways: one-vs-rest (one model per class, largest score wins) and
one-vs-one (one model per pair of classes, majority vote). Compare them on Iris.
"""

from __future__ import annotations

import os
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from ml_from_scratch import KernelSVM, StandardScaler, confusion_matrix

FIGURE_PATH = "figures/generated/multiclass_svm_comparison.png"


class OvRSVM:
    """One-vs-rest: model k separates class k from all the other classes."""

    def __init__(self, **svm_params):
        self.svm_params = svm_params

    def fit(self, X: np.ndarray, y: np.ndarray) -> "OvRSVM":
        self.classes_ = np.unique(y)
        self.models_ = [
            KernelSVM(**self.svm_params).fit(X, (y == c).astype(int)) for c in self.classes_
        ]
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Score of each class, shape (n_samples, n_classes)."""
        return np.column_stack([model.decision_function(X) for model in self.models_])

    def predict(self, X: np.ndarray) -> np.ndarray:
        # Taking the largest score, not the model that says "yes", settles the
        # regions where no model or more than one model claims the point.
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(self.predict(X) == y))


class OvOSVM:
    """One-vs-one: one model per pair of classes, trained on those two classes only."""

    def __init__(self, **svm_params):
        self.svm_params = svm_params

    def fit(self, X: np.ndarray, y: np.ndarray) -> "OvOSVM":
        self.classes_ = np.unique(y)
        self.pairs_ = list(combinations(range(len(self.classes_)), 2))
        self.models_ = []
        for i, j in self.pairs_:
            rows = (y == self.classes_[i]) | (y == self.classes_[j])
            target = (y[rows] == self.classes_[j]).astype(int)
            self.models_.append(KernelSVM(**self.svm_params).fit(X[rows], target))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Majority vote. The summed scores break ties, such as one vote for each class."""
        votes = np.zeros((len(X), len(self.classes_)))
        strength = np.zeros_like(votes)
        for (i, j), model in zip(self.pairs_, self.models_):
            f = model.decision_function(X)  # positive means class j
            votes[:, j] += f > 0
            votes[:, i] += f <= 0
            strength[:, j] += f
            strength[:, i] -= f
        # tanh keeps the tie-breaker below half a vote, so it never overrules the count.
        return self.classes_[np.argmax(votes + 0.49 * np.tanh(strength), axis=1)]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(self.predict(X) == y))


def load_iris_split(features=slice(None), seed: int = 42):
    """Iris, stratified 70/30 split, scaled with the training statistics."""
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data[:, features], iris.target, test_size=0.3, random_state=seed, stratify=iris.target
    )
    scaler = StandardScaler().fit(X_train)
    return scaler.transform(X_train), scaler.transform(X_test), y_train, y_test


def fit_both(X: np.ndarray, y: np.ndarray, C: float = 1.0, gamma="scale") -> dict:
    """Fit both strategies with the same binary SVM."""
    params = {"C": C, "kernel": "rbf", "gamma": gamma, "selection": "max_violation"}
    return {"OvR": OvRSVM(**params).fit(X, y), "OvO": OvOSVM(**params).fit(X, y)}


def plot_regions(models: dict, X: np.ndarray, y: np.ndarray, path: str = FIGURE_PATH) -> str:
    """Class regions of each strategy for two-feature data with classes 0, 1, 2."""
    (x0, y0), (x1, y1) = X.min(axis=0) - 0.5, X.max(axis=0) + 0.5
    xx, yy = np.meshgrid(np.linspace(x0, x1, 150), np.linspace(y0, y1, 150))
    points = np.c_[xx.ravel(), yy.ravel()]
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4.5))
    for ax, (name, model) in zip(axes, models.items()):
        ax.contourf(xx, yy, model.predict(points).reshape(xx.shape), levels=[-0.5, 0.5, 1.5, 2.5],
                    alpha=0.25, cmap="viridis")
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap="viridis", s=18, edgecolors="k", linewidths=0.3)
        ax.set(title=name, xlabel="petal length (scaled)", ylabel="petal width (scaled)")
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main() -> dict:
    X_train, X_test, y_train, y_test = load_iris_split()
    models = fit_both(X_train, y_train)
    print(f"Iris: {len(X_train)} training and {len(X_test)} test flowers, 4 features, 3 classes")
    for name, model in models.items():
        print(f"\n{name}: {len(model.models_)} binary SVMs, "
              f"test accuracy {model.score(X_test, y_test):.4f}")
        print(confusion_matrix(y_test, model.predict(X_test)).astype(int))
    agree = np.mean(models["OvR"].predict(X_test) == models["OvO"].predict(X_test))
    print(f"\nThe two strategies agree on {agree:.1%} of the test flowers.")
    print("K classes need K models one-vs-rest and K(K-1)/2 one-vs-one: 3 and 3 here,")
    print("10 and 45 for ten classes. Each one-vs-one model sees only two classes, so it")
    print("trains on fewer rows. scikit-learn's SVC uses one-vs-one.")

    X2_train, _, y2_train, _ = load_iris_split(features=slice(2, 4))
    print(f"Saved {plot_regions(fit_both(X2_train, y2_train), X2_train, y2_train)} "
          "(petal features only)")
    return models


if __name__ == "__main__":
    main()
