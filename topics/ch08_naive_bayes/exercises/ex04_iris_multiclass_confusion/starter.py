"""Starter for Chapter 8, Exercise 4: Iris Multiclass Confusion Matrix (Medium).

Train Naive Bayes on Iris, build the 3 x 3 confusion matrix, and find the two species the
model confuses most often.

Run from the repository root:
    python topics/ch08_naive_bayes/exercises/ex04_iris_multiclass_confusion/starter.py
"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from ml_from_scratch import GaussianNB


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Entry [i, j] counts the examples of class i that were predicted as class j."""
    # TODO: start from zeros and add 1 at (true, predicted) for every example.
    raise NotImplementedError("TODO: implement confusion_matrix")


def most_confused_pair(matrix: np.ndarray) -> tuple[int, int, int]:
    """Classes i < j with the most mix-ups in both directions, and how many."""
    # TODO: add matrix and matrix.T, and look only above the diagonal (np.triu, k=1).
    raise NotImplementedError("TODO: implement most_confused_pair")


def main() -> None:
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.3, random_state=42
    )
    model = GaussianNB().fit(X_train, y_train)
    print(f"Species: {', '.join(iris.target_names)}")
    print(f"Test accuracy on {len(y_test)} flowers: {model.score(X_test, y_test):.4f}")
    try:
        matrix = confusion_matrix(y_test, model.predict(X_test), 3)
        print(matrix)
        print(most_confused_pair(matrix))
        # TODO: one split has very few errors. Predict all 150 flowers with
        #       ml_from_scratch.StratifiedKFold and build the matrix again.
        # TODO: compare model.theta_ and model.var_ of the two species. Why are they hard
        #       to separate?
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
