"""Solution for Chapter 16, Exercise 2: Comparison Test.

The model is the logistic regression of Chapter 7, the trusted library is scikit-learn.
Both minimize the same cost when they get the same ``C``, so on the same data they must
agree. ``test_logistic_regression_against_sklearn`` is the comparison test, written like
the chapter's example. You can copy it to a file of its own and run it with pytest.

Three additions check how much the test is worth:

- a model stopped after 20 iterations must fail it;
- the comparison is repeated on 50 random splits;
- McNemar's test asks whether two models that disagree differ by more than chance.

Run from the repository root::

    python topics/ch16_production_software/exercises/ex02_comparison_test/solution.py
"""

from __future__ import annotations

from math import comb

import numpy as np
from ml_from_scratch import LogisticRegression, train_test_split
from sklearn.linear_model import LogisticRegression as SklearnLR


def make_data(n_samples: int = 400, random_state: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Five standard normal features; labels drawn from a known logistic model."""
    rng = np.random.default_rng(random_state)
    X = rng.standard_normal((n_samples, 5))
    logits = X @ np.array([1.5, -1.0, 0.8, 0.0, 0.3]) + 0.4
    y = (rng.random(n_samples) < 1 / (1 + np.exp(-logits))).astype(int)
    return X, y


def fit_both(X: np.ndarray, y: np.ndarray, n_iters: int = 2000) -> tuple:
    """Our gradient descent and the library's solver, with the same penalty (C=1)."""
    ours = LogisticRegression(learning_rate=0.5, n_iters=n_iters, C=1.0, penalty="l2").fit(X, y)
    library = SklearnLR(C=1.0, tol=1e-10, max_iter=1000).fit(X, y)
    return ours, library


def compare(ours, library, X: np.ndarray) -> dict[str, float]:
    """Largest gap in the weights and probabilities, and the share of equal predictions."""
    return {
        "max_weight_gap": float(np.abs(ours.coef_.ravel() - library.coef_.ravel()).max()),
        "max_probability_gap": float(
            np.abs(ours.predict_proba(X)[:, 1] - library.predict_proba(X)[:, 1]).max()
        ),
        "agreement": float(np.mean(ours.predict(X) == library.predict(X))),
    }


def test_logistic_regression_against_sklearn(n_iters: int = 2000) -> None:
    """The comparison test itself."""
    X, y = make_data()
    gaps = compare(*fit_both(X, y, n_iters), X)
    assert gaps["agreement"] == 1.0
    assert gaps["max_probability_gap"] < 1e-5
    assert gaps["max_weight_gap"] < 1e-5


def agreement_over_splits(X: np.ndarray, y: np.ndarray, n_splits: int = 50) -> np.ndarray:
    """Share of equal test predictions on each of ``n_splits`` random 70/30 splits."""
    shares = []
    for seed in range(n_splits):
        X_train, X_test, y_train, _ = train_test_split(X, y, test_size=0.3, random_state=seed)
        ours, library = fit_both(X_train, y_train, n_iters=500)
        shares.append(np.mean(ours.predict(X_test) == library.predict(X_test)))
    return np.array(shares)


def mcnemar_exact(
    y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray
) -> tuple[int, int, float]:
    """Exact two-sided McNemar test: (only A right, only B right, p-value).

    Rows where both models are right, or both are wrong, say nothing about which one is
    better. If the models are equally good, each remaining row is a fair coin flip, so the
    smaller count follows a binomial distribution with p = 1/2.
    """
    right_a, right_b = pred_a == y_true, pred_b == y_true
    only_a = int(np.sum(right_a & ~right_b))
    only_b = int(np.sum(right_b & ~right_a))
    n = only_a + only_b
    tail = sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n
    return only_a, only_b, min(1.0, 2 * tail)


def main() -> None:
    print("Chapter 16, Exercise 2: comparison test for logistic regression")
    X, y = make_data()
    for n_iters in (2000, 20):
        gaps = compare(*fit_both(X, y, n_iters), X)
        print(f"\nAfter {n_iters} iterations of our gradient descent:")
        for name, value in gaps.items():
            print(f"  {name:<20} {value:.2e}" if "gap" in name else f"  {name:<20} {value:.4f}")
        try:
            test_logistic_regression_against_sklearn(n_iters)
            print("  comparison test: passed")
        except AssertionError:
            print("  comparison test: FAILED (as it should for an unfinished model)")

    shares = agreement_over_splits(X, y)
    print(
        f"\n{len(shares)} random splits, 120 test rows each: agreement {shares.mean():.4f} on "
        f"average, {shares.min():.4f} at worst"
    )

    X_new, y_new = make_data(n_samples=1000, random_state=1)
    ours, library = fit_both(X, y)
    weak = LogisticRegression(learning_rate=0.5, n_iters=2000, C=1.0).fit(X[:, 1:], y)
    print("\nMcNemar's test on 1000 new rows:")
    for name, other in (
        ("ours against scikit-learn", library.predict(X_new)),
        ("ours against a model without feature 0", weak.predict(X_new[:, 1:])),
    ):
        only_a, only_b, p = mcnemar_exact(y_new, ours.predict(X_new), other)
        print(f"  {name}: only ours right {only_a}, only the other right {only_b}, p = {p:.2g}")


if __name__ == "__main__":
    main()
