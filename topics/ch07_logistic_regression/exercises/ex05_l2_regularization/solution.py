"""Solution for Chapter 7, Exercise 5: L2 Regularization (Hard).

Add L2 regularization to ``fit()``, leave the intercept unpenalized, train on the heart
disease data with lambda in {0, 0.01, 0.1, 1, 10}, and compare test accuracy and
coefficient size.

``L2LogisticRegression`` minimizes the cost printed in the chapter,
``J(w) = log_loss + (lambda / 2) * sum(w_j^2)`` without the intercept, so its gradient is
``X^T (p - y) / m + lambda * w`` with a zero in the intercept position. The maintained
``ml_from_scratch.LogisticRegression`` describes the same penalty by
``C = 1 / (lambda * m)``, as scikit-learn does; the tests check that all three agree.

Run from the repository root:
    python topics/ch07_logistic_regression/exercises/ex05_l2_regularization/solution.py
"""

from __future__ import annotations

import os

import numpy as np
from sklearn.model_selection import train_test_split

from ml_from_scratch import StandardScaler, load_heart_disease
from ml_from_scratch.ch07_logistic_regression.logistic_regression import log_loss, sigmoid

LAMBDAS = (0.0, 0.01, 0.1, 1.0, 10.0)
FIGURE_PATH = "figures/generated/l2_regularization_logistic.png"


class L2LogisticRegression:
    """The chapter's binary logistic regression with an L2 penalty of strength ``lam``."""

    def __init__(self, lam: float = 0.0, learning_rate: float = 0.1, n_iters: int = 3000):
        self.lam = lam
        self.learning_rate = learning_rate
        self.n_iters = n_iters

    def cost(self, Xb: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
        """Mean log loss + (lam / 2) * ||w[1:]||^2; column 0 of ``Xb`` is all ones."""
        return log_loss(y, sigmoid(Xb @ w)) + self.lam / 2 * float(w[1:] @ w[1:])

    def gradient(self, Xb: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
        """X^T (p - y) / m + lam * w, with no penalty on the intercept w[0]."""
        w_tilde = w.copy()
        w_tilde[0] = 0.0
        return Xb.T @ (sigmoid(Xb @ w) - y) / len(y) + self.lam * w_tilde

    def fit(self, X: np.ndarray, y: np.ndarray) -> L2LogisticRegression:
        if self.lam < 0:
            raise ValueError(f"lam must be >= 0, got {self.lam}")
        Xb = np.column_stack([np.ones(len(X)), X])
        y = np.asarray(y, dtype=float)
        w = np.zeros(Xb.shape[1])
        for _ in range(self.n_iters):
            w -= self.learning_rate * self.gradient(Xb, y, w)
        self.intercept_, self.coef_ = float(w[0]), w[1:]
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """P(y = 1) for every row, as in the chapter's class."""
        return sigmoid(X @ self.coef_ + self.intercept_)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= 0.5).astype(int)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(self.predict(X) == y))


def load_scaled_heart_split() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The chapter's split (labels 1 = disease), standardized on the training rows."""
    X, y = load_heart_disease()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    return scaler.transform(X_train), scaler.transform(X_test), y_train, y_test


def lambda_sweep(
    X_train: np.ndarray, X_test: np.ndarray, y_train: np.ndarray, y_test: np.ndarray
) -> list[dict]:
    """Fit one model per lambda and collect the numbers to compare."""
    rows = []
    for lam in LAMBDAS:
        model = L2LogisticRegression(lam=lam).fit(X_train, y_train)
        rows.append(
            {
                "lambda": lam,
                "train_loss": log_loss(y_train, model.predict_proba(X_train)),
                "train_accuracy": model.score(X_train, y_train),
                "test_accuracy": model.score(X_test, y_test),
                "coef_norm": float(np.linalg.norm(model.coef_)),
                "intercept": model.intercept_,
            }
        )
    return rows


def plot_sweep(rows: list[dict], path: str = FIGURE_PATH) -> str:
    """Coefficient size and accuracy against lambda, one position per tested value."""
    import matplotlib.pyplot as plt

    position = np.arange(len(rows))
    names = [f"{r['lambda']:g}" for r in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.plot(position, [r["coef_norm"] for r in rows], "o-")
    ax1.set_ylabel("length of the weight vector (no intercept)")
    ax1.set_title("Coefficients shrink")
    ax2.plot(position, [r["train_accuracy"] for r in rows], "o-", label="training")
    ax2.plot(position, [r["test_accuracy"] for r in rows], "s--", label="test")
    ax2.set_ylabel("accuracy")
    ax2.set_title("Accuracy")
    ax2.legend()
    for ax in (ax1, ax2):
        ax.set_xticks(position, names)
        ax.set_xlabel("lambda")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main() -> list[dict]:
    rows = lambda_sweep(*load_scaled_heart_split())
    print("lambda | train loss | train acc | test acc | ||w||")
    for r in rows:
        print(
            f"{r['lambda']:>6g} | {r['train_loss']:>10.4f} | {r['train_accuracy']:>9.4f} | "
            f"{r['test_accuracy']:>8.4f} | {r['coef_norm']:.4f}"
        )
    print("\nThe training loss (without the penalty) rises with lambda: the penalty gives up")
    print("fit for smaller weights. At 0.01 no accuracy is lost. From 0.1 on, training and")
    print("test accuracy both fall, which is underfitting: slight at 0.1, clear at 1 and")
    print("severe at 10, where the weights are almost zero. With 820 rows and 13 features")
    print("there is little overfitting to cure, so a strong penalty only hurts here.")
    print(f"Figure saved to {plot_sweep(rows)}")
    return rows


if __name__ == "__main__":
    main()
