"""Starter for Chapter 8, Exercise 5: Log-Space predict_proba (Hard).

Rewrite ``predict_proba`` with the log-sum-exp trick, check it against the chapter's
product version (provided), and find data with 50 features where the product breaks.

Run from the repository root:
    python topics/ch08_naive_bayes/exercises/ex05_logspace_predict_proba/starter.py
"""

from __future__ import annotations

import numpy as np

from ml_from_scratch import GaussianNB


class ProductGaussianNB(GaussianNB):
    """The chapter's ``predict_proba``: multiply the prior and all the densities (provided)."""

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)[:, None, :]  # shape (m, 1, n) against (K, n)
        with np.errstate(all="ignore"):
            density = np.exp(-((X - self.theta_) ** 2) / (2 * self.var_)) / np.sqrt(
                2 * np.pi * self.var_
            )
            joint = self.class_prior_ * np.prod(density, axis=2)
            return joint / joint.sum(axis=1, keepdims=True)


def log_sum_exp(scores: np.ndarray) -> np.ndarray:
    """``log(sum(exp(scores)))`` of every row, shape (m, 1)."""
    # TODO: subtract the largest score of the row before np.exp and add it back outside.
    raise NotImplementedError("TODO: implement log_sum_exp")


class GaussianNBLogSpace(GaussianNB):
    """``predict_proba`` written out in log space from start to finish."""

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        # TODO: log prior + sum of the log densities, from class_prior_, theta_ and var_.
        # TODO: subtract log_sum_exp of the scores, and only then exponentiate.
        raise NotImplementedError("TODO: implement GaussianNBLogSpace.predict_proba")


def make_data(
    n_features: int, scale: float = 1.0, n_samples: int = 200, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Two overlapping classes; every feature has a spread near ``scale`` (provided)."""
    rng = np.random.default_rng(seed)
    y = np.arange(n_samples) % 2
    X = rng.standard_normal((n_samples, n_features)) + (0.3 * y)[:, None]
    return scale * X, y


def main() -> None:
    # TODO: try other scales with 50 features. Where does the product version break, and why?
    for n_features, scale in ((5, 1.0), (50, 1.0)):
        X, y = make_data(n_features, scale)
        product = ProductGaussianNB().fit(X, y).predict_proba(X)
        print(f"{n_features} features, scale {scale:g}: "
              f"{np.isnan(product).any(axis=1).sum()} NaN rows from the product")  # fmt: skip
        try:
            log_space = GaussianNBLogSpace().fit(X, y).predict_proba(X)
            print(f"  largest difference: {np.abs(product - log_space).max():.1e}")
        except NotImplementedError as exc:
            print(f"  Not finished yet: {exc}")


if __name__ == "__main__":
    main()
