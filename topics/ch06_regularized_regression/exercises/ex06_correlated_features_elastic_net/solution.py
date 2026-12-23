"""Solution for Chapter 6, Exercise 6: Correlated Features and Elastic Net (Hard).

Features come in pairs: the second member is a copy of the first plus a little
noise, and only the first member of a pair enters ``y``. Lasso tends to put a
pair's weight on one member. Elastic Net tends to keep or drop both together.

Why: when two columns are equal, only the sum ``w_a + w_b`` affects the
predictions. The L1 penalty costs the same for every split of that sum between
weights of one sign, so when the columns are nearly equal the noise in the data
decides which member Lasso prefers. The L2 penalty is smallest for an even
split, so Elastic Net shares the weight.

For a fair comparison every model with an L1 part uses the same L1 strength:
``alpha * l1_ratio = 0.1`` (Lasso has ``l1_ratio = 1``).
"""

from __future__ import annotations

import os

import numpy as np

from ml_from_scratch import ElasticNetRegression, LassoRegression, RidgeRegression, StandardScaler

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
    settings = {"max_iter": 5000, "tol": 1e-5}
    coefs = {
        "Ridge": RidgeRegression(alpha=l1_strength * len(y)).fit_normal_equation(X, y).coef_,
        "Lasso": LassoRegression(alpha=l1_strength, **settings).fit(X, y).coef_,
    }
    for ratio in l1_ratios:
        model = ElasticNetRegression(alpha=l1_strength / ratio, l1_ratio=ratio, **settings)
        coefs[f"Elastic Net {ratio:g}"] = model.fit(X, y).coef_
    return coefs


def pair_balance(coef: np.ndarray) -> np.ndarray:
    """Smaller divided by larger ``|w|`` in each pair: 1 = shared evenly, 0 = one member only.

    Pairs with two zero weights give NaN.
    """
    pairs = np.abs(coef).reshape(-1, 2)
    larger = pairs.max(axis=1)
    return np.divide(pairs.min(axis=1), larger, out=np.full(len(pairs), np.nan), where=larger > 0)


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


def main() -> dict[str, np.ndarray]:
    X, y = make_pair_data()
    corr = [np.corrcoef(X[:, j], X[:, j + 1])[0, 1] for j in range(0, X.shape[1], 2)]
    coefs = fit_models(X, y)
    print(f"{X.shape[0]} samples, {len(corr)} pairs, correlation within pairs >= {min(corr):.3f}")
    print(f"Effects of the pairs on y: {PAIR_COEF}\n")
    header = " | ".join(f"{f'pair {k + 1}':>13}" for k in range(len(corr)))
    print(f"{'model':>15} | {header} | nonzero")
    for name, coef in coefs.items():
        cells = " | ".join(f"{a:>6.2f} {b:>6.2f}" for a, b in coef.reshape(-1, 2))
        print(f"{name:>15} | {cells} | {np.count_nonzero(coef):>7}")

    print("\nShare of pair 3's weight on its first member, over 10 fresh datasets:")
    for name, share in share_of_first_member().items():
        print(f"{name:>15}: from {share.min():.2f} to {share.max():.2f}, "
              f"one member dropped in {np.mean((share == 0) | (share == 1)):.0%} of them")
    print("\nWhich member Lasso prefers changes from sample to sample, although only the first")
    print("one enters y. Elastic Net with l1_ratio 0.5 splits the weight almost evenly and drops")
    print("both members of the two pairs that have no effect. Ridge shares too, but it keeps")
    print("every feature.")
    print(f"Saved {plot_coefficients(coefs)}")
    return coefs


if __name__ == "__main__":
    main()
