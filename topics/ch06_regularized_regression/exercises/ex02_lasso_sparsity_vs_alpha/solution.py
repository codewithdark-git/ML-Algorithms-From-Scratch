"""Solution for Chapter 6, Exercise 2: Lasso Sparsity vs Alpha (Easy).

Fit Lasso to the chapter's sparse dataset (20 features, 3 informative) for 20
log-spaced strengths from 0.01 to 10, count the coefficients larger than 0.01 in
magnitude, and plot the count against the strength.

``LassoRegression`` minimizes ``||Xw - y||^2 / (2m) + alpha ||w||_1``, the same
objective as scikit-learn's ``Lasso`` and as the book, so for Lasso ``alpha`` is
the book's lambda. It uses coordinate descent, which gives exact zeros.
"""

from __future__ import annotations

import os

import numpy as np

from ml_from_scratch import LassoRegression, StandardScaler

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
    X_scaled = StandardScaler().fit_transform(X)
    return np.array(
        [LassoRegression(alpha=a, max_iter=2000, tol=1e-6).fit(X_scaled, y).coef_ for a in alphas]
    )


def count_active(coefs: np.ndarray, threshold: float = 0.01) -> np.ndarray:
    """Number of coefficients with ``|w_j| > threshold`` in each row."""
    return np.sum(np.abs(coefs) > threshold, axis=1)


def alphas_recovering(alphas: np.ndarray, coefs: np.ndarray, w_true: np.ndarray) -> np.ndarray:
    """The alphas whose active features are exactly the truly informative ones."""
    support = np.abs(coefs) > 0.01
    return alphas[np.all(support == (w_true != 0), axis=1)]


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


def main() -> dict:
    X, y, w_true = make_sparse_data()
    n_informative = int(np.sum(w_true != 0))
    alphas = np.logspace(-2, 1, 20)
    coefs = lasso_path(X, y, alphas)
    counts = count_active(coefs)

    print(f"{X.shape[0]} samples, {X.shape[1]} features, {n_informative} informative")
    print(f"{'alpha':>8} | {'|w| > 0.01':>10}")
    for alpha, count in zip(alphas, counts):
        print(f"{alpha:>8.4f} | {count:>10d}")

    recovered = alphas_recovering(alphas, coefs, w_true)
    if len(recovered):
        print(f"\nOnly the {n_informative} informative features stay above 0.01 for alpha from "
              f"{recovered.min():.3f} to {recovered.max():.3f}.")
        first = coefs[np.flatnonzero(alphas == recovered.min())[0], :n_informative]
        print(f"Their weights at the smallest of these: {np.round(first, 2)} "
              f"(true {list(TRUE_COEF)}).")
        print("A larger alpha pulls the useful weights further toward zero.")
    else:
        print(f"\nNo alpha in this grid leaves only the {n_informative} informative features.")
    print(f"Saved {plot_path(alphas, coefs, counts, n_informative)}")
    return {"alphas": alphas, "coefs": coefs, "counts": counts, "recovered": recovered}


if __name__ == "__main__":
    main()
