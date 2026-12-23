"""Starter for Chapter 7, Exercise 5: L2 Regularization (Hard).

Finish ``L2LogisticRegression`` so that it minimizes
``J(w) = log_loss + (lambda / 2) * sum(w_j^2)`` with an unpenalized intercept, then sweep
lambda over {0, 0.01, 0.1, 1, 10} on the heart disease data.

Run from the repository root:
    python topics/ch07_logistic_regression/exercises/ex05_l2_regularization/starter.py
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

from ml_from_scratch import StandardScaler, load_heart_disease
from ml_from_scratch.ch07_logistic_regression.logistic_regression import sigmoid

LAMBDAS = (0.0, 0.01, 0.1, 1.0, 10.0)
FIGURE_PATH = "figures/generated/l2_regularization_logistic.png"


class L2LogisticRegression:
    """The chapter's binary logistic regression with an L2 penalty of strength ``lam``."""

    def __init__(self, lam: float = 0.0, learning_rate: float = 0.1, n_iters: int = 3000):
        self.lam = lam
        self.learning_rate = learning_rate
        self.n_iters = n_iters

    def gradient(self, Xb: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
        """Gradient of J; column 0 of ``Xb`` is all ones, so w[0] is the intercept."""
        # TODO: start from Xb.T @ (sigmoid(Xb @ w) - y) / m.
        # TODO: add lam * w, with 0 in the intercept position. Do not change w itself.
        raise NotImplementedError("TODO: implement gradient")

    def fit(self, X: np.ndarray, y: np.ndarray) -> L2LogisticRegression:
        Xb = np.column_stack([np.ones(len(X)), X])
        w = np.zeros(Xb.shape[1])
        for _ in range(self.n_iters):
            w -= self.learning_rate * self.gradient(Xb, y, w)
        self.intercept_, self.coef_ = float(w[0]), w[1:]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (sigmoid(X @ self.coef_ + self.intercept_) >= 0.5).astype(int)


def load_scaled_heart_split() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The chapter's split (1 = disease), standardized on the training rows (provided)."""
    X, y = load_heart_disease()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    return scaler.transform(X_train), scaler.transform(X_test), y_train, y_test


def main() -> None:
    X_train, X_test, y_train, y_test = load_scaled_heart_split()
    print(f"{len(y_train)} training rows, lambdas to try: {LAMBDAS}")
    try:
        for lam in LAMBDAS:
            model = L2LogisticRegression(lam=lam).fit(X_train, y_train)
            # TODO: also record training accuracy, plot the sweep, and decide where the
            #       model starts to underfit.
            print(lam, np.mean(model.predict(X_test) == y_test), np.linalg.norm(model.coef_))
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
