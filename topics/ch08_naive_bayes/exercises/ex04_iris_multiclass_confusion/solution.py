"""Solution for Chapter 8, Exercise 4: Iris Multiclass Confusion Matrix (Medium).

Train Gaussian Naive Bayes on the Iris data and build the 3 x 3 confusion matrix of true
against predicted species. Then find the pair of species the model confuses most often and
look at their measurements to see why.

The chapter's split has only 45 test flowers, and the model gets one of them wrong. One
error cannot show which pair is confused "most often", so ``main`` also predicts all 150
flowers with 10-fold cross-validation: each flower is predicted by a model that did not see
it.

Run from the repository root:
    python topics/ch08_naive_bayes/exercises/ex04_iris_multiclass_confusion/solution.py
"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from ml_from_scratch import GaussianNB, StratifiedKFold


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Entry [i, j] counts the examples of class i that were predicted as class j."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same length")
    matrix = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(matrix, (y_true, y_pred), 1)
    return matrix


def most_confused_pair(matrix: np.ndarray) -> tuple[int, int, int]:
    """Classes i < j with the most mix-ups in both directions, and how many."""
    mixups = np.triu(matrix + matrix.T, k=1)
    i, j = np.unravel_index(np.argmax(mixups), mixups.shape)
    return int(i), int(j), int(mixups[i, j])


def cross_validated_predictions(
    X: np.ndarray, y: np.ndarray, n_splits: int = 10, seed: int = 42
) -> np.ndarray:
    """Prediction for every row from a model trained without that row."""
    y_pred = np.empty_like(y)
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train, test in folds.split(X, y):
        y_pred[test] = GaussianNB().fit(X[train], y[train]).predict(X[test])
    return y_pred


def separation(model: GaussianNB, i: int, j: int) -> np.ndarray:
    """Gap between two class means in pooled standard deviations, for each feature."""
    pooled = np.sqrt((model.var_[i] + model.var_[j]) / 2)
    return np.abs(model.theta_[i] - model.theta_[j]) / pooled


def _print_matrix(matrix: np.ndarray, names: np.ndarray) -> None:
    print(" " * 18 + " ".join(f"{name:>10}" for name in names) + "   (predicted)")
    for name, row in zip(names, matrix):
        print(f"  true {name:<11}" + " ".join(f"{count:>10d}" for count in row))


def main() -> dict[str, np.ndarray]:
    iris = load_iris()
    X, y, names = iris.data, iris.target, iris.target_names
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    model = GaussianNB().fit(X_train, y_train)
    split_matrix = confusion_matrix(y_test, model.predict(X_test), 3)
    print(f"Chapter's split: {len(y_test)} test flowers, "
          f"accuracy {model.score(X_test, y_test):.4f}")  # fmt: skip
    _print_matrix(split_matrix, names)

    y_pred = cross_validated_predictions(X, y)
    cv_matrix = confusion_matrix(y, y_pred, 3)
    print(f"\n10-fold cross-validation: {len(y)} flowers, accuracy {np.mean(y_pred == y):.4f}")
    _print_matrix(cv_matrix, names)
    i, j, count = most_confused_pair(cv_matrix)
    print(f"\nMost confused: {names[i]} and {names[j]}, {count} of {np.sum(y != y_pred)} errors")

    full = GaussianNB().fit(X, y)
    print("Gap between the class means, in pooled standard deviations:")
    print(f"  {'feature':<18} {names[i]}-{names[j]}   {names[0]}-{names[i]}")
    for k, feature in enumerate(iris.feature_names):
        print(f"  {feature:<18} {separation(full, i, j)[k]:>20.2f} "
              f"{separation(full, 0, i)[k]:>19.2f}")  # fmt: skip
    print("\nSetosa has much shorter and narrower petals than the others, so it is never")
    print("confused. The other two overlap in every measurement: even their petals are only")
    print("two to three standard deviations apart, and their sepals about one or less.")
    return {"split": split_matrix, "cross_validation": cv_matrix}


if __name__ == "__main__":
    main()
