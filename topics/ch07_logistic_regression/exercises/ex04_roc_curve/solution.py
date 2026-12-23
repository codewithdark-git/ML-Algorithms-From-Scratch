"""Solution for Chapter 7, Exercise 4: ROC Curve (Medium).

Write a function that computes the ROC curve (true positive rate against false positive
rate over every threshold), integrate it to get ROC-AUC, and report the value logistic
regression reaches on the heart disease test set.

The curve sorts the scores from high to low and lowers the threshold past one *distinct*
score at a time. Tied scores are crossed together, which draws a diagonal segment;
stepping through tied rows one by one would make the area depend on how they were sorted.

The heart file has 1,025 rows but only 302 different ones, so nearly every test row also
appears in the training rows. ``main`` therefore also removes the repeats and measures
the AUC on 20 different splits of the 302 rows.

Run from the repository root:
    python topics/ch07_logistic_regression/exercises/ex04_roc_curve/solution.py
"""

from __future__ import annotations

import os

import numpy as np
from sklearn.model_selection import train_test_split

from ml_from_scratch import LogisticRegression, StandardScaler, load_heart_disease

FIGURE_PATH = "figures/generated/roc_curve.png"


def roc_curve(y_true: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, ...]:
    """Return ``fpr, tpr, thresholds`` for labels with 1 = positive.

    Point ``i`` is the result of predicting positive when ``score >= thresholds[i]``. The
    first threshold is infinity, where nothing is positive, so the curve starts at (0, 0);
    the last one is the lowest score, so it ends at (1, 1).
    """
    y_true = np.asarray(y_true).ravel()
    scores = np.asarray(scores, dtype=float).ravel()
    n_pos = int(np.sum(y_true == 1))
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC needs at least one positive and one negative example")

    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    positive = y_true[order] == 1
    tp, fp = np.cumsum(positive), np.cumsum(~positive)
    # Keep the last position of each run of tied scores.
    last = np.append(np.flatnonzero(np.diff(sorted_scores)), len(scores) - 1)
    tpr = np.append(0.0, tp[last] / n_pos)
    fpr = np.append(0.0, fp[last] / n_neg)
    return fpr, tpr, np.append(np.inf, sorted_scores[last])


def auc(fpr: np.ndarray, tpr: np.ndarray) -> float:
    """Area under the curve by the trapezoid rule."""
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def heart_test_scores(
    unique_rows: bool = False, seed: int = 42, n_iters: int = 3000
) -> tuple[np.ndarray, np.ndarray]:
    """Test labels (1 = disease) and P(disease) from logistic regression."""
    X, y = load_heart_disease()
    if unique_rows:
        table = np.unique(np.column_stack([X, y]), axis=0)
        X, y = table[:, :-1], table[:, -1].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    model = LogisticRegression(learning_rate=0.5, n_iters=n_iters, penalty=None)
    model.fit(scaler.transform(X_train), y_train)
    return y_test, model.predict_proba(scaler.transform(X_test))[:, 1]


def plot_roc(fpr: np.ndarray, tpr: np.ndarray, area: float, path: str = FIGURE_PATH) -> str:
    """Draw the ROC curve and the diagonal of random guessing."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot(fpr, tpr, lw=2, label=f"logistic regression (AUC = {area:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="random guessing (AUC = 0.5)")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate (recall)")
    ax.set_title("ROC curve on the heart disease test set")
    ax.set_aspect("equal")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main() -> dict:
    y_test, scores = heart_test_scores()
    fpr, tpr, thresholds = roc_curve(y_test, scores)
    area = auc(fpr, tpr)
    print(f"Test set: {len(y_test)} patients, {int(y_test.sum())} with disease")
    print(f"ROC-AUC: {area:.4f}")
    print("threshold | FPR    | TPR (recall)")
    for t in (0.7, 0.5, 0.3):
        i = np.flatnonzero(thresholds >= t)[-1]  # gives the same labels as threshold t
        print(f"{t:>9.1f} | {fpr[i]:.4f} | {tpr[i]:.4f}")

    unique_areas = [
        auc(*roc_curve(*heart_test_scores(unique_rows=True, seed=seed, n_iters=300))[:2])
        for seed in range(20)
    ]
    print("\nWithout repeated rows, 20 random splits with 61 test patients each:")
    print(
        f"ROC-AUC mean {np.mean(unique_areas):.3f}, "
        f"lowest {min(unique_areas):.3f}, highest {max(unique_areas):.3f}"
    )
    print("These test patients are new to the model, so the mean is the better estimate. The")
    print("wide range shows how little one split of a small data set tells you.")
    print(f"Figure saved to {plot_roc(fpr, tpr, area)}")
    return {"auc": area, "auc_unique_rows": unique_areas}


if __name__ == "__main__":
    main()
