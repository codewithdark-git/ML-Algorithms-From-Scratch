"""Solution for Chapter 8, Exercise 2: Manual Prediction (Easy).

Compute the priors of the heart disease training set by hand and compare them with the
fitted model, then compute the log-posterior of both classes for one test patient and
check that the larger one is the class ``predict`` returns.

Everything by hand uses plain Python loops and ``math``, straight from the formulas:
``log P(c) + sum_i [-0.5 log(2 pi var) - (x_i - mean)^2 / (2 var)]``. The chapter's
``model_heart.priors`` is called ``class_prior_`` in the maintained ``GaussianNB``.

Run from the repository root:
    python topics/ch08_naive_bayes/exercises/ex02_manual_prediction/solution.py
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.model_selection import train_test_split

from ml_from_scratch import GaussianNB, load_heart_disease
from ml_from_scratch.datasets import HEART_FEATURES


def load_heart_split() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The stratified 80/20 split of the chapter; labels are 1 = disease."""
    X, y = load_heart_disease()
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def manual_priors(y_train: np.ndarray) -> dict[int, float]:
    """Share of each class among the training labels."""
    labels = [int(label) for label in y_train]
    return {c: labels.count(c) / len(labels) for c in sorted(set(labels))}


def manual_statistics(values: np.ndarray) -> tuple[float, float]:
    """Mean and variance (divided by n) of one feature in one class."""
    values = [float(v) for v in values]
    mean = sum(values) / len(values)
    return mean, sum((v - mean) ** 2 for v in values) / len(values)


def log_gaussian(x: float, mean: float, var: float) -> float:
    """Logarithm of the normal density at ``x``."""
    return -0.5 * math.log(2 * math.pi * var) - (x - mean) ** 2 / (2 * var)


def manual_log_posteriors(
    X_train: np.ndarray, y_train: np.ndarray, x: np.ndarray, epsilon: float = 1e-9
) -> dict[int, float]:
    """Unnormalized log-posterior of every class for one example ``x``.

    ``epsilon`` is added to each variance, as in the chapter.
    """
    scores = {}
    for c, prior in manual_priors(y_train).items():
        score = math.log(prior)
        for i in range(len(x)):
            mean, var = manual_statistics(X_train[y_train == c, i])
            score += log_gaussian(float(x[i]), mean, var + epsilon)
        scores[c] = score
    return scores


def main(test_row: int = 0) -> dict:
    X_train, X_test, y_train, y_test = load_heart_split()
    model = GaussianNB().fit(X_train, y_train)

    priors = manual_priors(y_train)
    print(f"Training set: {len(y_train)} patients, {int(y_train.sum())} with disease")
    print("class | prior by hand | model.class_prior_")
    for c, prior in priors.items():
        print(f"{c:>5} | {prior:>13.6f} | {model.class_prior_[c]:.6f}")

    x = X_test[test_row]
    print(f"\nTest patient {test_row}:", ", ".join(
        f"{name}={value:g}" for name, value in zip(HEART_FEATURES, x)))  # fmt: skip
    scores = manual_log_posteriors(X_train, y_train, x)
    for c, score in scores.items():
        print(f"  class {c}: log prior {math.log(priors[c]):.4f}, log posterior {score:.4f}")
    by_hand = max(scores, key=scores.get)
    predicted = int(model.predict(x[None, :])[0])
    probability = 1 / (1 + math.exp(scores[0] - scores[1]))
    print(f"  larger score: class {by_hand}; model.predict: class {predicted}; "
          f"true label: {y_test[test_row]}")  # fmt: skip
    print(f"  P(disease) by hand {probability:.6f}, "
          f"model.predict_proba {model.predict_proba(x[None, :])[0, 1]:.6f}")  # fmt: skip
    print("\nThe log-posteriors lack the term -log P(x), which is the same for both classes,")
    print("so it changes neither the winner nor the probability.")
    if by_hand != y_test[test_row]:
        print("The model is wrong about this patient. The hand calculation checks the formulas,")
        print("not the diagnosis.")
    return {"priors": priors, "scores": scores, "by_hand": by_hand, "predicted": predicted}


if __name__ == "__main__":
    main()
