"""Starter for Chapter 16, Exercise 2: Comparison Test.

Write a comparison test for the logistic regression of Chapter 7: train it and
scikit-learn's version on the same synthetic data and assert that they agree closely.
Then check that your test fails for a model that was stopped too early. Fill in the
TODOs, then run::

    python scripts/run_exercise.py --chapter 16 --exercise 2 --variant starter
"""

from __future__ import annotations

import numpy as np
from ml_from_scratch import LogisticRegression
from sklearn.linear_model import LogisticRegression as SklearnLR


def make_data(n_samples: int = 400, random_state: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Five standard normal features; labels drawn from a known logistic model. Provided."""
    rng = np.random.default_rng(random_state)
    X = rng.standard_normal((n_samples, 5))
    logits = X @ np.array([1.5, -1.0, 0.8, 0.0, 0.3]) + 0.4
    y = (rng.random(n_samples) < 1 / (1 + np.exp(-logits))).astype(int)
    return X, y


def fit_both(X: np.ndarray, y: np.ndarray, n_iters: int = 2000) -> tuple:
    """Both models with the same penalty (C=1), so they minimize the same cost. Provided."""
    ours = LogisticRegression(learning_rate=0.5, n_iters=n_iters, C=1.0, penalty="l2").fit(X, y)
    library = SklearnLR(C=1.0, tol=1e-10, max_iter=1000).fit(X, y)
    return ours, library


def compare(ours, library, X: np.ndarray) -> dict[str, float]:
    """Return 'max_weight_gap', 'max_probability_gap' and 'agreement'."""
    # TODO 1: largest absolute gap in coef_ (ravel both) and in predict_proba(X)[:, 1],
    # and the share of rows with equal predictions.
    raise NotImplementedError("TODO: implement compare")


def test_logistic_regression_against_sklearn(n_iters: int = 2000) -> None:
    """The comparison test itself."""
    X, y = make_data()
    gaps = compare(*fit_both(X, y, n_iters), X)
    assert gaps
    # TODO 2: assert that the gaps are small. Print them first, then choose a tolerance
    # that a finished model passes and a model with n_iters=20 fails.
    raise NotImplementedError("TODO: write the assertions")


def main() -> None:
    print("Chapter 16, Exercise 2 (starter): comparison test")
    try:
        for n_iters in (2000, 20):
            try:
                test_logistic_regression_against_sklearn(n_iters)
                print(f"  {n_iters} iterations: test passed")
            except AssertionError:
                print(f"  {n_iters} iterations: test failed")
        # TODO 3 (optional): repeat the comparison on 50 random splits.
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
