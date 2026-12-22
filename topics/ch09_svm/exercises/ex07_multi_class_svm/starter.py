"""
Starter for Exercise 7: Multi-class SVM (repository extra)
Chapter 9 - Support Vector Machines
Difficulty: Hard

Build a multi-class classifier from binary SVMs in two ways, one-vs-rest and
one-vs-one, and compare them on Iris. Fill in the TODOs, then run this file.
"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from ml_from_scratch import KernelSVM, StandardScaler  # noqa: F401


class OvRSVM:
    """One-vs-rest: model k separates class k from all the other classes."""

    def __init__(self, **svm_params):
        self.svm_params = svm_params  # passed on to every KernelSVM

    def fit(self, X: np.ndarray, y: np.ndarray) -> "OvRSVM":
        """Set ``classes_`` and ``models_`` (one fitted KernelSVM per class)."""
        # TODO: for class c the binary target is (y == c).
        raise NotImplementedError("TODO: implement OvRSVM.fit")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Class whose model gives the largest ``decision_function`` value."""
        # TODO
        raise NotImplementedError("TODO: implement OvRSVM.predict")


class OvOSVM:
    """One-vs-one: one model per pair of classes, trained on those two classes only."""

    def __init__(self, **svm_params):
        self.svm_params = svm_params

    def fit(self, X: np.ndarray, y: np.ndarray) -> "OvOSVM":
        """Set ``classes_``, ``pairs_`` and ``models_`` (K(K-1)/2 fitted models)."""
        # TODO: itertools.combinations lists the pairs; keep only their rows of X.
        raise NotImplementedError("TODO: implement OvOSVM.fit")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Class with the most votes. Decide what to do when three classes tie."""
        # TODO
        raise NotImplementedError("TODO: implement OvOSVM.predict")


def load_iris_split(seed: int = 42):
    """Iris, stratified 70/30 split, scaled with the training statistics (provided)."""
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.3, random_state=seed, stratify=iris.target
    )
    scaler = StandardScaler().fit(X_train)
    return scaler.transform(X_train), scaler.transform(X_test), y_train, y_test


def main() -> None:
    X_train, X_test, y_train, y_test = load_iris_split()
    print(f"Iris: {len(X_train)} training and {len(X_test)} test flowers, 3 classes")
    try:
        for strategy in (OvRSVM, OvOSVM):
            model = strategy(C=1.0, kernel="rbf", selection="max_violation").fit(X_train, y_train)
            print(strategy.__name__, "test accuracy", np.mean(model.predict(X_test) == y_test))
    except NotImplementedError as exc:
        print(f"Not done yet: {exc}")


if __name__ == "__main__":
    main()
