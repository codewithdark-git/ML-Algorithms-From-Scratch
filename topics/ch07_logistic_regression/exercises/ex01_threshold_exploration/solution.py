"""Solution for Chapter 7, Exercise 1: Threshold Exploration (Easy).

Train logistic regression on the heart disease data, turn its probabilities into labels
with thresholds 0.3, 0.5 and 0.7, and compute precision, recall and F1 for each.
The model is trained once: the threshold only changes how its scores become labels.

``load_heart_disease`` returns labels with 1 = disease (the file stores them reversed,
see Chapter 7). The split is the one printed in the chapter, so the numbers match its
threshold table.

Run from the repository root:
    python topics/ch07_logistic_regression/exercises/ex01_threshold_exploration/solution.py
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

from ml_from_scratch import LogisticRegression, StandardScaler, load_heart_disease

THRESHOLDS = (0.3, 0.5, 0.7)


def load_heart_split() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The stratified 80/20 split of the chapter: 820 training and 205 test rows."""
    X, y = load_heart_disease()
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def disease_probabilities(
    X_train: np.ndarray, X_test: np.ndarray, y_train: np.ndarray, n_iters: int = 3000
) -> np.ndarray:
    """P(disease) for every test row, from unregularized logistic regression."""
    scaler = StandardScaler().fit(X_train)
    model = LogisticRegression(learning_rate=0.5, n_iters=n_iters, penalty=None)
    model.fit(scaler.transform(X_train), y_train)
    return model.predict_proba(scaler.transform(X_test))[:, 1]


def threshold_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict:
    """Confusion counts, precision, recall and F1 when ``proba >= threshold`` means positive.

    A ratio with a zero denominator is reported as 0, for example the precision of a
    threshold so high that nothing is labeled positive.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(proba) >= threshold
    tp = int(np.sum(y_pred & (y_true == 1)))
    fp = int(np.sum(y_pred & (y_true == 0)))
    fn = int(np.sum(~y_pred & (y_true == 1)))
    tn = int(np.sum(~y_pred & (y_true == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": threshold, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1,
    }  # fmt: skip


def main() -> list[dict]:
    X_train, X_test, y_train, y_test = load_heart_split()
    proba = disease_probabilities(X_train, X_test, y_train)
    rows = [threshold_metrics(y_test, proba, t) for t in THRESHOLDS]

    print(f"Test set: {len(y_test)} patients, {int(y_test.sum())} with disease")
    print("threshold | precision | recall |   F1   | false alarms | missed patients")
    for r in rows:
        print(
            f"{r['threshold']:>9.1f} | {r['precision']:>9.4f} | {r['recall']:.4f} | "
            f"{r['f1']:.4f} | {r['fp']:>12d} | {r['fn']:>15d}"
        )
    low, mid = rows[0], rows[1]
    print(
        f"\nGoing from 0.5 to 0.3 finds {mid['fn'] - low['fn']} more sick patients and costs "
        f"{low['fp'] - mid['fp']} more false alarms."
    )
    print("In screening, a missed disease usually costs more than a follow-up test for a")
    print("healthy patient, so 0.3 is the better choice of these three. The right value")
    print("depends on the real costs of the two errors.")
    return rows


if __name__ == "__main__":
    main()
