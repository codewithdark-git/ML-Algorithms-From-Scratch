"""Starter for Chapter 6, Exercise 6: Correlated Features and Elastic Net.

Fit Ridge, Lasso and Elastic Net to features that come in near-identical pairs and
compare how each divides the weight. The data and the plot are provided.

Fill in the TODOs in order, then run::

    python scripts/run_exercise.py --chapter 6 --exercise 6 --variant starter
"""

from __future__ import annotations

import os

import numpy as np

from ml_from_scratch import ElasticNetRegression, LassoRegression, RidgeRegression, StandardScaler  # noqa: F401

PAIR_COEF = (3.0, -2.0, 1.5, 0.0, 0.0)  # effect of each pair's first member on y
L1_RATIOS = (0.2, 0.5, 0.8)
FIGURE_PATH = "figures/generated/correlated_features_elastic_net.png"


def make_pair_data(
    n_samples: int = 200, copy_noise: float = 0.05, noise: float = 0.5, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Standardized ``X`` with columns ``x1, x1 + small noise, x3, x3 + small noise, ...``."""
    rng = np.random.default_rng(random_state)
    Z = rng.standard_normal((n_samples, len(PAIR_COEF)))
    X = np.repeat(Z, 2, axis=1)
    X[:, 1::2] += copy_noise * rng.standard_normal(Z.shape)
    y = Z @ np.asarray(PAIR_COEF) + rng.normal(0.0, noise, n_samples)
    return StandardScaler().fit_transform(X), y


def fit_models(
    X: np.ndarray, y: np.ndarray, l1_strength: float = 0.1, l1_ratios=L1_RATIOS
) -> dict[str, np.ndarray]:
    """Coefficients of Ridge, Lasso and one Elastic Net per ``l1_ratio``."""
    # TODO 1. Fit RidgeRegression, LassoRegression(alpha=l1_strength) and one
    #         ElasticNetRegression(alpha=..., l1_ratio=ratio) per ratio. Choose each Elastic Net
    #         alpha so that alpha * l1_ratio equals l1_strength.
    # TODO 2. Return the coefficients under the keys "Ridge", "Lasso" and f"Elastic Net {ratio:g}".
    raise NotImplementedError("TODO 1: write fit_models")


def pair_balance(coef: np.ndarray) -> np.ndarray:
    """Smaller divided by larger ``|w|`` in each pair: 1 = shared evenly, 0 = one member only.

    Pairs with two zero weights give NaN.
    """
    # TODO 3. For each pair return min(|w_a|, |w_b|) / max(|w_a|, |w_b|), or NaN if both are 0.
    raise NotImplementedError("TODO 3: write pair_balance")


def share_of_first_member(n_repeats: int = 10) -> dict[str, np.ndarray]:
    """Share of the pair-3 weight given to its first member, over fresh random datasets."""
    shares: dict[str, list[float]] = {"Lasso": [], "Elastic Net 0.5": []}
    for seed in range(n_repeats):
        coefs = fit_models(*make_pair_data(random_state=seed), l1_ratios=(0.5,))
        for name, values in shares.items():
            a, b = np.abs(coefs[name][4:6])
            values.append(a / (a + b))
    return {name: np.array(values) for name, values in shares.items()}


def plot_coefficients(coefs: dict[str, np.ndarray], path: str = FIGURE_PATH) -> str:
    """Bar chart of the Lasso and Elastic Net coefficients, with the pairs shaded."""
    import matplotlib.pyplot as plt

    idx = np.arange(len(coefs["Lasso"]))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for start in idx[::4]:
        ax.axvspan(start - 0.5, start + 1.5, color="0.93")
    ax.bar(idx - 0.2, coefs["Lasso"], 0.4, label="Lasso")
    ax.bar(idx + 0.2, coefs["Elastic Net 0.5"], 0.4, label="Elastic Net (l1_ratio = 0.5)")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(idx, [f"x{j + 1}\npair {j // 2 + 1}" for j in idx], fontsize=8)
    ax.set(ylabel="coefficient (standardized features)", title="Weights within correlated pairs")
    ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main() -> None:
    X, y = make_pair_data()
    print(f"{X.shape[0]} samples, {X.shape[1]} features in {X.shape[1] // 2} pairs")
    print(f"Effects of the pairs on y: {PAIR_COEF}")
    coefs = fit_models(X, y)
    for name, coef in coefs.items():
        print(f"{name:>15}: {coef.round(2)}, balance {pair_balance(coef).round(2)}")
    for name, share in share_of_first_member().items():
        print(f"{name}: pair 3 share on its first member {share.min():.2f} to {share.max():.2f}")
    print(f"Saved {plot_coefficients(coefs)}")
    # TODO 4: why does the L2 part make the two members share the weight?


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        print(f"Not finished yet: {error}")
