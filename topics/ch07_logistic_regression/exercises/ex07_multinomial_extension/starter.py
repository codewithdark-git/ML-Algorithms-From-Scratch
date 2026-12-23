"""Starter for Chapter 7, Exercise 7: Multi-Class Extension (Hard).

Extend logistic regression to K >= 3 classes, with one-vs-rest or with softmax, and
compare the accuracy with scikit-learn on a seeded synthetic data set. The solution does
both; start with the one you prefer.

Run from the repository root:
    python topics/ch07_logistic_regression/exercises/ex07_multinomial_extension/starter.py
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression as SklearnLR

from ml_from_scratch import train_test_split

CENTERS = ((0.0, 1.5), (-1.5, -1.0), (1.5, -1.0))


def make_three_classes(n_per_class: int = 200, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Three Gaussian clouds with standard deviation 1 (provided)."""
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(3), n_per_class)
    return np.asarray(CENTERS)[y] + rng.standard_normal((len(y), 2)), y


def softmax(z: np.ndarray) -> np.ndarray:
    """Row-wise softmax."""
    # TODO: subtract the maximum of each row before np.exp, so that it cannot overflow.
    raise NotImplementedError("TODO: implement softmax")


class MultinomialLogisticRegression:
    """Softmax regression trained by batch gradient descent."""

    def __init__(self, learning_rate: float = 0.5, n_iters: int = 2000):
        self.learning_rate = learning_rate
        self.n_iters = n_iters

    def fit(self, X: np.ndarray, y: np.ndarray) -> MultinomialLogisticRegression:
        # TODO: one-hot encode y into Y, shape (m, K); add a column of ones to X.
        # TODO: start from zero weights W, shape (n + 1, K), and repeat
        #       W -= learning_rate * X^T (softmax(X W) - Y) / m.
        raise NotImplementedError("TODO: implement MultinomialLogisticRegression.fit")

    def predict(self, X: np.ndarray) -> np.ndarray:
        # TODO: the class with the largest score.
        raise NotImplementedError("TODO: implement MultinomialLogisticRegression.predict")


class OvRLogisticRegression:
    """One binary ml_from_scratch.LogisticRegression per class."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> OvRLogisticRegression:
        # TODO: for every class c, fit a model on the labels (y == c).
        raise NotImplementedError("TODO: implement OvRLogisticRegression.fit")

    def predict(self, X: np.ndarray) -> np.ndarray:
        # TODO: the class whose own model gives the highest probability.
        raise NotImplementedError("TODO: implement OvRLogisticRegression.predict")


def main() -> None:
    X, y = make_three_classes()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    reference = SklearnLR(C=1e10, max_iter=5000).fit(X_train, y_train)
    print(f"Accuracy of scikit-learn's softmax model: {reference.score(X_test, y_test):.4f}")
    for cls in (MultinomialLogisticRegression, OvRLogisticRegression):
        try:
            accuracy = np.mean(cls().fit(X_train, y_train).predict(X_test) == y_test)
            print(f"Accuracy of your {cls.__name__}: {accuracy:.4f}")
        except NotImplementedError as exc:
            print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
