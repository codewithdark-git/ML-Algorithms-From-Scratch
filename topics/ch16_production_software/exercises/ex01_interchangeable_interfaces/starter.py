"""Starter for Chapter 16, Exercise 1: Interchangeable Interfaces.

Write a thin wrapper that gives the from-scratch decision tree and scikit-learn's tree the
same ``fit`` / ``predict`` / ``score`` interface. One parameter, ``backend``, switches
between them. The data and the demonstration are provided. Fill in the TODOs, then run::

    python scripts/run_exercise.py --chapter 16 --exercise 1 --variant starter
"""

from __future__ import annotations

from typing import Any

import numpy as np
from ml_from_scratch import DecisionTreeClassifier, load_heart_disease, train_test_split
from sklearn.tree import DecisionTreeClassifier as SklearnTree

BACKENDS = {"from_scratch": DecisionTreeClassifier, "sklearn": SklearnTree}


class SwitchableTree:
    """Decision tree classifier with an interchangeable implementation."""

    def __init__(
        self,
        backend: str = "from_scratch",
        max_depth: int | None = 4,
        min_samples_split: int = 10,
        random_state: int = 42,
    ):
        # TODO 1: raise ValueError for an unknown backend, then create BACKENDS[backend](...)
        # with the other three settings and keep it in self.model.
        self.backend = backend
        self.model: Any = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> SwitchableTree:
        # TODO 2: train self.model and return self.
        raise NotImplementedError("TODO: implement fit")

    def predict(self, X: np.ndarray) -> np.ndarray:
        # TODO 3: labels from self.model as a one-dimensional array.
        raise NotImplementedError("TODO: implement predict")

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        # TODO 4: accuracy from self.predict, so it means the same for both backends.
        raise NotImplementedError("TODO: implement score")


def load_heart_unique() -> tuple[np.ndarray, np.ndarray]:
    """The 302 different patients, in file order, with 1 = disease. Provided."""
    X, y = load_heart_disease()
    _, first = np.unique(np.column_stack([X, y]), axis=0, return_index=True)
    keep = np.sort(first)
    return X[keep], y[keep]


def main() -> None:
    print("Chapter 16, Exercise 1 (starter): interchangeable interfaces")
    X, y = load_heart_unique()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    try:
        for backend in BACKENDS:
            tree = SwitchableTree(backend=backend).fit(X_train, y_train)
            print(f"  {backend:<13} test accuracy {tree.score(X_test, y_test):.4f}")
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
