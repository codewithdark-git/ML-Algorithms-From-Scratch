"""Starter for Chapter 8, Exercise 2: Manual Prediction (Easy).

Compute the class priors and one patient's log-posteriors by hand and compare both with
the fitted model.

Run from the repository root:
    python topics/ch08_naive_bayes/exercises/ex02_manual_prediction/starter.py
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

from ml_from_scratch import GaussianNB, load_heart_disease


def load_heart_split() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The stratified 80/20 split of the chapter; labels are 1 = disease (provided)."""
    X, y = load_heart_disease()
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def manual_priors(y_train: np.ndarray) -> dict[int, float]:
    """Share of each class among the training labels."""
    # TODO: count each label and divide by the number of rows.
    raise NotImplementedError("TODO: implement manual_priors")


def log_gaussian(x: float, mean: float, var: float) -> float:
    """Logarithm of the normal density at ``x``."""
    # TODO: write the formula from the chapter with math.log.
    raise NotImplementedError("TODO: implement log_gaussian")


def manual_log_posteriors(
    X_train: np.ndarray, y_train: np.ndarray, x: np.ndarray, epsilon: float = 1e-9
) -> dict[int, float]:
    """Unnormalized log-posterior of every class for one example ``x``."""
    # TODO: start from the log prior and add log_gaussian for each of the 13 features,
    #       with the mean and variance (divide by n) of that feature in that class.
    raise NotImplementedError("TODO: implement manual_log_posteriors")


def main() -> None:
    X_train, X_test, y_train, y_test = load_heart_split()
    model = GaussianNB().fit(X_train, y_train)
    print(f"Priors of the fitted model: {model.class_prior_}")
    print(f"Prediction for test patient 0: {model.predict(X_test[:1])[0]}, true {y_test[0]}")
    try:
        print(f"Priors by hand: {manual_priors(y_train)}")
        print(f"Log-posteriors by hand: {manual_log_posteriors(X_train, y_train, X_test[0])}")
        # TODO: check that the larger value belongs to the predicted class.
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
