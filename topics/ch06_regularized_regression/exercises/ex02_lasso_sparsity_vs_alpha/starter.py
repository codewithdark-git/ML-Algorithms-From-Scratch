"""Starter for Chapter 6, Exercise 2: Lasso Sparsity vs Alpha.

Fit Lasso to the chapter's sparse dataset for 20 strengths and count how many
coefficients survive. The data and the plot are provided.

Fill in the TODOs in order, then run::

    python scripts/run_exercise.py --chapter 6 --exercise 2 --variant starter
"""

from __future__ import annotations

import os

import numpy as np

from ml_from_scratch import LassoRegression, StandardScaler  # noqa: F401

TRUE_COEF = (10.0, -5.0, 7.0)
FIGURE_PATH = "figures/generated/lasso_sparsity_vs_alpha.png"


def make_sparse_data(
    n_samples: int = 100, n_features: int = 20
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The chapter's data: only the first three features affect ``y``.

    ``RandomState(42)`` repeats the chapter's ``np.random.seed(42)`` stream. Returns
    ``X, y, w`` where ``w`` is the full true coefficient vector.
    """
    rng = np.random.RandomState(42)
    X = rng.randn(n_samples, n_features)
    w = np.zeros(n_features)
    w[: len(TRUE_COEF)] = TRUE_COEF
    return X, X @ w + rng.randn(n_samples) * 2, w


def lasso_path(X: np.ndarray, y: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    """Lasso coefficients on standardized ``X``, one row per alpha."""
    # TODO 1. Standardize X, fit LassoRegression(alpha=a) for every a in alphas, and stack the
    #         coefficients into an array of shape (len(alphas), n_features).
    raise NotImplementedError("TODO 1: write lasso_path")


def count_active(coefs: np.ndarray, threshold: float = 0.01) -> np.ndarray:
    """Number of coefficients with ``|w_j| > threshold`` in each row."""
    # TODO 2. Count the entries of each row whose magnitude is above threshold.
    raise NotImplementedError("TODO 2: write count_active")


def alphas_recovering(alphas: np.ndarray, coefs: np.ndarray, w_true: np.ndarray) -> np.ndarray:
    """The alphas whose active features are exactly the truly informative ones."""
    # TODO 3. A count of 3 is not enough: return the alphas whose nonzero positions are the same
    #         as the nonzero positions of w_true.
    raise NotImplementedError("TODO 3: write alphas_recovering")


def plot_path(alphas, coefs, counts, n_informative: int, path: str = FIGURE_PATH) -> str:
    """Left: active count against alpha. Right: coefficient paths."""
    import matplotlib.pyplot as plt

    fig, (ax, ax_path) = plt.subplots(1, 2, figsize=(13, 5))
    ax.semilogx(alphas, counts, "o-")
    ax.axhline(n_informative, color="r", ls="--", label=f"truly active ({n_informative})")
    ax.set(xlabel="alpha (log scale)", ylabel="coefficients with |w| > 0.01",
           title="Lasso sparsity vs alpha")
    ax.legend()
    ax.grid(alpha=0.3)

    for j in range(coefs.shape[1]):
        style = {"color": "C0", "lw": 2} if j < n_informative else {"color": "gray", "lw": 0.7}
        ax_path.semilogx(alphas, coefs[:, j], **style)
    ax_path.axhline(0, color="k", lw=0.5)
    ax_path.set(xlabel="alpha (log scale)", ylabel="coefficient",
                title="Coefficient paths (blue = informative)")
    ax_path.grid(alpha=0.3)

    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main() -> None:
    X, y, w_true = make_sparse_data()
    n_informative = int(np.sum(w_true != 0))
    alphas = np.logspace(-2, 1, 20)
    print(f"{X.shape[0]} samples, {X.shape[1]} features, {n_informative} informative")
    coefs = lasso_path(X, y, alphas)
    counts = count_active(coefs)
    for alpha, count in zip(alphas, counts):
        print(f"alpha {alpha:>8.4f}: {count:>2d} active")
    found = alphas_recovering(alphas, coefs, w_true)
    print(f"Exactly the informative features are active for alpha in {found.round(3)}")
    print(f"Saved {plot_path(alphas, coefs, counts, n_informative)}")


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        print(f"Not finished yet: {error}")
