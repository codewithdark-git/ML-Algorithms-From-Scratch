"""Starter for Chapter 7, Exercise 4: ROC Curve (Medium).

Compute the ROC curve and the area under it, then measure logistic regression on the heart
disease test set. Test your function on the tiny example first: its AUC is 0.75.

Run from the repository root:
    python topics/ch07_logistic_regression/exercises/ex04_roc_curve/starter.py
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

from ml_from_scratch import LogisticRegression, StandardScaler, load_heart_disease

FIGURE_PATH = "figures/generated/roc_curve.png"


def roc_curve(y_true: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, ...]:
    """Return ``fpr, tpr, thresholds``; the first point is (0, 0) at threshold infinity."""
    # TODO: raise ValueError when one of the two classes is missing.
    # TODO: sort by score from high to low; np.cumsum counts true and false positives.
    # TODO: keep one point per distinct score, so that ties are crossed together.
    raise NotImplementedError("TODO: implement roc_curve")


def auc(fpr: np.ndarray, tpr: np.ndarray) -> float:
    """Area under the curve by the trapezoid rule."""
    # TODO: sum (width) * (mean of the two heights) over the segments.
    raise NotImplementedError("TODO: implement auc")


def heart_test_scores(n_iters: int = 3000) -> tuple[np.ndarray, np.ndarray]:
    """Test labels (1 = disease) and P(disease) from logistic regression (provided)."""
    X, y = load_heart_disease()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    model = LogisticRegression(learning_rate=0.5, n_iters=n_iters, penalty=None)
    model.fit(scaler.transform(X_train), y_train)
    return y_test, model.predict_proba(scaler.transform(X_test))[:, 1]


def main() -> None:
    y_small, s_small = np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])
    print(f"Tiny example: labels {y_small}, scores {s_small}")
    try:
        fpr, tpr, _ = roc_curve(y_small, s_small)
        print(f"AUC of the tiny example: {auc(fpr, tpr)} (expected 0.75)")
        fpr, tpr, _ = roc_curve(*heart_test_scores())
        print(f"AUC on the heart test set: {auc(fpr, tpr):.4f}")
        # TODO: plot tpr against fpr with the diagonal and save it to FIGURE_PATH.
        # TODO: remove the repeated rows with np.unique and measure the AUC again.
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
