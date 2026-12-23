"""Solution for Chapter 8, Exercise 5: Log-Space predict_proba (Hard).

Rewrite ``predict_proba`` so that it stays in log space until the last step. With
``s_c = log P(c) + sum_i log P(x_i | c)`` the posterior is

    P(c | x) = exp(s_c - logsumexp(s)),   logsumexp(s) = M + log sum_c exp(s_c - M),

where ``M`` is the largest score. The largest exponent is then 0, so at least one term of
the sum is 1 and the division is always safe.

``ProductGaussianNB`` is the version printed in the chapter: it multiplies the densities.
The product leaves the range of a 64-bit float when it falls below about 1e-324 or rises
above about 1e308, and the division then gives NaN. How soon that happens depends on the
number of features and on their scale, because a density has the unit 1 / feature.

The maintained ``GaussianNB.predict_proba`` already works in log space.

Run from the repository root:
    python topics/ch08_naive_bayes/exercises/ex05_logspace_predict_proba/solution.py
"""

from __future__ import annotations

import numpy as np

from ml_from_scratch import GaussianNB


class ProductGaussianNB(GaussianNB):
    """The chapter's ``predict_proba``: multiply the prior and all the densities."""

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)[:, None, :]  # shape (m, 1, n) against (K, n)
        with np.errstate(all="ignore"):  # the demonstration provokes 0/0 on purpose
            density = np.exp(-((X - self.theta_) ** 2) / (2 * self.var_)) / np.sqrt(
                2 * np.pi * self.var_
            )
            joint = self.class_prior_ * np.prod(density, axis=2)
            return joint / joint.sum(axis=1, keepdims=True)


def log_sum_exp(scores: np.ndarray) -> np.ndarray:
    """``log(sum(exp(scores)))`` of every row, without overflow or underflow."""
    largest = scores.max(axis=1, keepdims=True)
    return largest + np.log(np.sum(np.exp(scores - largest), axis=1, keepdims=True))


class GaussianNBLogSpace(GaussianNB):
    """``predict_proba`` written out in log space from start to finish."""

    def log_joint(self, X: np.ndarray) -> np.ndarray:
        """``log P(c) + sum_i log P(x_i | c)``, shape (m, K)."""
        X = np.asarray(X, dtype=float)[:, None, :]
        log_density = -0.5 * np.log(2 * np.pi * self.var_) - (X - self.theta_) ** 2 / (
            2 * self.var_
        )
        return np.log(self.class_prior_) + log_density.sum(axis=2)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scores = self.log_joint(X)
        return np.exp(scores - log_sum_exp(scores))


def make_data(
    n_features: int, scale: float = 1.0, n_samples: int = 200, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Two overlapping classes; every feature has a standard deviation near ``scale``."""
    rng = np.random.default_rng(seed)
    y = np.arange(n_samples) % 2
    X = rng.standard_normal((n_samples, n_features)) + (0.3 * y)[:, None]
    return scale * X, y


def broken_rows(proba: np.ndarray) -> int:
    """Number of rows that contain NaN."""
    return int(np.isnan(proba).any(axis=1).sum())


def compare(n_features: int, scale: float) -> dict:
    """Broken rows of both versions and their largest difference on the intact rows."""
    X, y = make_data(n_features, scale)
    product = ProductGaussianNB().fit(X, y).predict_proba(X)
    log_space = GaussianNBLogSpace().fit(X, y).predict_proba(X)
    intact = ~np.isnan(product).any(axis=1)
    difference = np.abs(product[intact] - log_space[intact]).max() if intact.any() else np.nan
    return {
        "product_broken": broken_rows(product),
        "log_broken": broken_rows(log_space),
        "difference": float(difference),
    }


SETTINGS = ((5, 1.0), (50, 1.0), (50, 1e6), (50, 1e-7), (500, 1.0))


def main() -> dict[tuple[int, float], dict]:
    results = {}
    print("features | feature scale | NaN rows, product | NaN rows, log | largest difference")
    for n_features, scale in SETTINGS:
        r = results[n_features, scale] = compare(n_features, scale)
        gap = "no intact rows" if np.isnan(r["difference"]) else f"{r['difference']:.1e}"
        print(
            f"{n_features:>8} | {scale:>13g} | {r['product_broken']:>10} of 200 | "
            f"{r['log_broken']:>6} of 200 | {gap}"
        )
    print("\nWhere the product survives, both versions agree to rounding error. Fifty features")
    print("with standard deviation 1 are still fine: the product is near 1e-31. With large")
    print("units each density is tiny and the product underflows to 0; with tiny units each")
    print("density is huge and the product overflows. With 500 features some rows underflow even")
    print("at scale 1. The log-space version works in every case.")
    return results


if __name__ == "__main__":
    main()
