"""
Solution for Exercise 6: Heart Disease Confusion Matrix
Chapter 9 - Support Vector Machines
Difficulty: Hard

Take the best RBF SVM from the chapter's grid search on the heart disease data,
compute its confusion matrix, precision, recall and F1, and compare them with
logistic regression.

The comparison runs twice. The first run follows the chapter: all 1,025 rows,
and the grid search picks the pair with the best test accuracy. That file
repeats rows, so the SVM can look up test patients it has already seen. The
second run keeps the 302 unique rows and picks C and gamma by cross-validation
on the training rows, which is the fair comparison.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

from ml_from_scratch import (
    KernelSVM,
    LogisticRegression,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from ml_from_scratch.datasets import load_heart_disease

FIGURE_PATH = "figures/generated/heart_disease_confusion.png"
C_VALUES = (0.01, 0.1, 1.0, 10.0)
GAMMA_VALUES = (0.001, 0.01, 0.1, 1.0, 10.0)
METRICS = ("accuracy", "precision", "recall", "f1")


def drop_duplicate_rows(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keep the first copy of every row, in file order (like ``DataFrame.drop_duplicates``)."""
    _, first = np.unique(np.column_stack((X, y)), axis=0, return_index=True)
    first.sort()
    return X[first], y[first]


def standardize(X_train: np.ndarray, *others: np.ndarray) -> list[np.ndarray]:
    """Scale with the training mean and standard deviation only."""
    mean, std = X_train.mean(axis=0), X_train.std(axis=0)
    std[std == 0] = 1.0
    return [(X - mean) / std for X in (X_train, *others)]


def fit_svm(X: np.ndarray, y: np.ndarray, C: float, gamma: float) -> KernelSVM:
    return KernelSVM(C=C, kernel="rbf", gamma=gamma, selection="max_violation").fit(X, y)


def grid_search(folds) -> tuple[float, float, float]:
    """Best (C, gamma, score) over the chapter's grid; the first of equal scores wins.

    ``folds`` is a list of ``(X_fit, y_fit, X_score, y_score)`` tuples, already
    scaled. One fold gives a hold-out search, several give cross-validation.
    """
    best = (C_VALUES[0], GAMMA_VALUES[0], -np.inf)
    for C in C_VALUES:
        for gamma in GAMMA_VALUES:
            score = np.mean([fit_svm(Xf, yf, C, gamma).score(Xs, ys) for Xf, yf, Xs, ys in folds])
            if score > best[2] + 1e-12:
                best = (C, gamma, float(score))
    return best


def cv_folds(X: np.ndarray, y: np.ndarray, n_splits: int = 5, seed: int = 42) -> list[tuple]:
    """Stratified folds of the training rows, each scaled on its own fitting part."""
    splitter = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    folds = []
    for fit_idx, score_idx in splitter.split(X, y):
        X_fit, X_score = standardize(X[fit_idx], X[score_idx])
        folds.append((X_fit, y[fit_idx], X_score, y[score_idx]))
    return folds


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Confusion matrix (rows = true, columns = predicted) and the metrics for class 1."""
    return {
        "cm": confusion_matrix(y_true, y_pred),
        "accuracy": float(np.mean(y_true == y_pred)),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }


def compare(unique_rows: bool, seed: int = 42) -> dict:
    """Best SVM against logistic regression on one version of the heart data."""
    X, y = load_heart_disease()  # y: 1 = disease (the loader undoes the reversed coding)
    if unique_rows:
        X, y = drop_duplicate_rows(X, y)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )
    Z_train, Z_test = standardize(X_train, X_test)
    if unique_rows:
        folds = cv_folds(X_train, y_train, seed=seed)
    else:
        folds = [(Z_train, y_train, Z_test, y_test)]  # what the chapter's listing does
    C, gamma, search_score = grid_search(folds)

    svm = fit_svm(Z_train, y_train, C, gamma)
    # The settings of the Chapter 7 listing.
    logistic = LogisticRegression(learning_rate=0.1, n_iters=10_000, penalty=None)
    logistic.fit(Z_train, y_train)
    seen = {tuple(row) for row in X_train}
    return {
        "C": C,
        "gamma": gamma,
        "search_score": search_score,
        "n_train": len(y_train),
        "n_test": len(y_test),
        "n_seen": sum(tuple(row) in seen for row in X_test),
        "svm": evaluate(y_test, svm.predict(Z_test)),
        "logistic": evaluate(y_test, logistic.predict(Z_test)),
    }


def winners(result: dict) -> dict[str, str]:
    """Which model has the higher value of each metric ('tie' if equal)."""
    out = {}
    for metric in METRICS:
        gap = result["svm"][metric] - result["logistic"][metric]
        out[metric] = "tie" if abs(gap) < 1e-12 else ("SVM" if gap > 0 else "logistic")
    return out


def plot_confusion(results: dict[str, dict], path: str = FIGURE_PATH) -> str:
    """One row of confusion matrices per version of the data."""
    fig, axes = plt.subplots(len(results), 2, figsize=(8, 3.8 * len(results)), squeeze=False)
    labels = ["no disease", "disease"]
    for row, (title, result) in zip(axes, results.items()):
        for ax, name in zip(row, ("svm", "logistic")):
            cm = result[name]["cm"]
            ax.imshow(cm, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                            color="white" if cm[i, j] > cm.max() / 2 else "black")
            ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=labels, yticklabels=labels,
                   xlabel="predicted", ylabel="true", title=f"{name}, {title}")
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def report(title: str, result: dict) -> None:
    print(f"\n{title}: {result['n_train']} training and {result['n_test']} test rows, "
          f"{result['n_seen']} test rows also in training")
    print(f"Best C={result['C']:g}, gamma={result['gamma']:g} "
          f"(search accuracy {result['search_score']:.4f})")
    for name in ("svm", "logistic"):
        (tn, fp), (fn, tp) = result[name]["cm"]
        print(f"  {name:<8} TN={tn:.0f} FP={fp:.0f} FN={fn:.0f} TP={tp:.0f}")
    print(f"  {'metric':<10} {'SVM':>7} {'logistic':>9}  winner")
    best = winners(result)
    for metric in METRICS:
        print(f"  {metric:<10} {result['svm'][metric]:>7.4f} {result['logistic'][metric]:>9.4f}"
              f"  {best[metric]}")


def main() -> dict[str, dict]:
    results = {"all rows": compare(unique_rows=False), "unique rows": compare(unique_rows=True)}
    for title, result in results.items():
        report(title, result)
    n_disease = int(results["unique rows"]["svm"]["cm"][1].sum())
    print("\nOn all rows the SVM looks unbeatable because it memorized repeated patients, so")
    print("that table says nothing about new ones. On unique rows the test set holds only")
    print(f"{n_disease} patients with disease: one of them moves recall by {1 / n_disease:.3f}, "
          "so small gaps are not evidence.")
    print(f"Saved {plot_confusion(results)}")
    return results


if __name__ == "__main__":
    main()
