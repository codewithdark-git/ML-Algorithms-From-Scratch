"""Starter for Chapter 8, Exercise 6: Correlated Features (Hard).

Generate ``x2 = 2 x1 + noise``, train Naive Bayes and logistic regression, and compare
accuracy and boundaries for several noise levels.

Run from the repository root:
    python topics/ch08_naive_bayes/exercises/ex06_correlated_features/starter.py
"""

from __future__ import annotations

import numpy as np

NOISES = (0.1, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0)
FIGURE_PATH = "figures/generated/naive_bayes_correlated_features.png"


def make_correlated_data(
    n_samples: int, noise: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """``x1 ~ N(-1 or +1, 1)`` by class and ``x2 = 2 x1 + noise * N(0, 1)``."""
    # TODO: draw the labels, then x1 around 2*y - 1, then x2 from x1.
    raise NotImplementedError("TODO: implement make_correlated_data")


def evaluate(model, X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Accuracy and mean log loss of a fitted model with ``predict_proba``."""
    # TODO: the log loss is -mean(log P(true class)). It shows overconfidence that the
    #       accuracy hides. Clip the probabilities away from 0 before the logarithm.
    raise NotImplementedError("TODO: implement evaluate")


def main() -> None:
    print(f"Noise levels to compare: {NOISES}")
    try:
        for noise in NOISES:
            X, y = make_correlated_data(500, noise, seed=0)
            # TODO: draw a large test set with another seed.
            # TODO: fit GaussianNB and LogisticRegression (standardize for the second).
            # TODO: average over a few training seeds before you compare the accuracies.
            print(f"noise {noise:g}: correlation {np.corrcoef(X.T)[0, 1]:.3f}")
        # TODO: plot both 0.5 boundaries for one small and one medium noise level.
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
