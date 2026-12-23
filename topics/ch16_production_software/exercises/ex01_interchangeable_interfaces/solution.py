"""Solution for Chapter 16, Exercise 1: Interchangeable Interfaces.

``SwitchableTree`` is a thin wrapper around a decision tree. One setting,
``backend="from_scratch"`` or ``backend="sklearn"``, decides which implementation it
creates; ``fit``, ``predict`` and ``score`` are the same for the caller either way.

``score`` is computed in the wrapper from ``predict`` and not passed on. Two libraries can
define ``score`` differently, and a comparison is only fair if both numbers mean the same.

Run from the repository root::

    python topics/ch16_production_software/exercises/ex01_interchangeable_interfaces/solution.py
"""

from __future__ import annotations

from typing import Any

import numpy as np
from ml_from_scratch import DecisionTreeClassifier, load_heart_disease, train_test_split
from sklearn.tree import DecisionTreeClassifier as SklearnTree

BACKENDS = {"from_scratch": DecisionTreeClassifier, "sklearn": SklearnTree}


class SwitchableTree:
    """Decision tree classifier with an interchangeable implementation.

    Parameters
    ----------
    backend : {'from_scratch', 'sklearn'}
        Which implementation does the work.
    max_depth, min_samples_split, random_state
        Passed on unchanged: both implementations use these names and meanings.
    """

    def __init__(
        self,
        backend: str = "from_scratch",
        max_depth: int | None = 4,
        min_samples_split: int = 10,
        random_state: int = 42,
    ):
        if backend not in BACKENDS:
            raise ValueError(f"unknown backend {backend!r}; choose one of {sorted(BACKENDS)}")
        self.backend = backend
        self.model: Any = BACKENDS[backend](
            max_depth=max_depth, min_samples_split=min_samples_split, random_state=random_state
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> SwitchableTree:
        """Train the tree inside and return the wrapper, so calls can be chained."""
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predicted labels as a one-dimensional array."""
        return np.asarray(self.model.predict(X)).ravel()

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Accuracy, computed the same way for both backends."""
        return float(np.mean(self.predict(X) == np.asarray(y).ravel()))


def load_heart_unique() -> tuple[np.ndarray, np.ndarray]:
    """The 302 different patients, in file order, with 1 = disease."""
    X, y = load_heart_disease()
    _, first = np.unique(np.column_stack([X, y]), axis=0, return_index=True)
    keep = np.sort(first)
    return X[keep], y[keep]


def train_from_config(config: dict[str, Any], X: np.ndarray, y: np.ndarray) -> SwitchableTree:
    """Code that uses the model. It never mentions a backend: the config decides."""
    return SwitchableTree(**config).fit(X, y)


def main() -> None:
    print("Chapter 16, Exercise 1: interchangeable interfaces")
    X, y = load_heart_unique()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    config = {"backend": "from_scratch", "max_depth": 4, "min_samples_split": 10}
    predictions = {}
    for backend in BACKENDS:
        config["backend"] = backend  # the one parameter that changes
        tree = train_from_config(config, X_train, y_train)
        predictions[backend] = tree.predict(X_test)
        print(
            f"  backend={backend:<13} runs {type(tree.model).__module__.split('.')[0]:<16}"
            f" train {tree.score(X_train, y_train):.4f}   test {tree.score(X_test, y_test):.4f}"
        )
    same = np.mean(predictions["from_scratch"] == predictions["sklearn"])
    print(
        f"\nThe two trees give the same answer for {same:.1%} of the {len(y_test)} test patients."
    )
    print(
        "They follow the same rules. When two splits are equally good, each implementation\n"
        "breaks the tie in its own way, so a few predictions can differ."
    )


if __name__ == "__main__":
    main()
