"""Starter for Chapter 8, Exercise 1: Zero Variance (Easy).

Remove the epsilon from the variances (``var_smoothing=0``), give one class a constant
feature, and look at what ``predict`` and ``predict_proba`` return.

Run from the repository root:
    python topics/ch08_naive_bayes/exercises/ex01_zero_variance/starter.py
"""

from __future__ import annotations

import numpy as np

from ml_from_scratch import GaussianNB


def make_zero_variance_data(
    constant_class: int = 0, n_per_class: int = 50, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Two classes; feature 0 has the same value in every row of ``constant_class``."""
    # TODO: draw both classes with np.random.default_rng(seed), then overwrite feature 0
    #       of one class with a constant such as 5.0.
    raise NotImplementedError("TODO: implement make_zero_variance_data")


def fit_and_predict(X: np.ndarray, y: np.ndarray, var_smoothing: float) -> dict:
    """Return the predictions, the probabilities and the accuracy."""
    # TODO: use GaussianNB(var_smoothing=var_smoothing). With 0, NumPy prints warnings.
    raise NotImplementedError("TODO: implement fit_and_predict")


def main() -> None:
    small = GaussianNB().fit(np.array([[1.0], [2.0], [5.0], [6.0]]), np.array([0, 0, 1, 1]))
    print(f"With the default epsilon, the variances are never 0: {small.var_.ravel()}")
    try:
        X, y = make_zero_variance_data()
        for var_smoothing in (0.0, 1e-9):
            print(var_smoothing, fit_and_predict(X, y, var_smoothing))
        # TODO: which class is always predicted? Make the other class constant and check
        #       whether the answer follows it. Explain why with np.argmax([np.nan, 1.0]).
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
