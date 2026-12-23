"""
Solution for Exercise 1: BIC vs AIC
Chapter 12 - Gaussian Mixture Models
Difficulty: Easy

Fit the standardized heart features with 2 to 6 components (best of five starts),
compute BIC and AIC, and find the number of components each criterion picks. Then
repeat with another seed and see how much the curves move.
"""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ml_from_scratch import GaussianMixture, StandardScaler, load_heart_disease  # noqa: E402

FIGURE_PATH = Path("figures/generated/bic_vs_aic.png")
K_VALUES = (2, 3, 4, 5, 6)


def load_standardized_heart():
    """Return the 13 heart features with mean 0 and standard deviation 1."""
    X, _ = load_heart_disease()  # the labels are not used
    return StandardScaler().fit_transform(X)


def n_free_parameters(k, d):
    """Weights, means and symmetric covariances of a full-covariance mixture."""
    return (k - 1) + k * d + k * d * (d + 1) // 2


def information_criteria(log_likelihood, n_params, n_samples):
    """Return ``(bic, aic)`` for a total log-likelihood; lower is better."""
    bic = -2 * log_likelihood + n_params * np.log(n_samples)
    aic = -2 * log_likelihood + 2 * n_params
    return float(bic), float(aic)


def criteria_curves(X, k_values=K_VALUES, n_init=5, random_state=0):
    """Fit one mixture per K; return a dict of arrays and the K each criterion picks."""
    log_likelihood, bic, aic = [], [], []
    for k in k_values:
        model = GaussianMixture(
            n_components=k, n_init=n_init, tol=1e-4, random_state=random_state
        ).fit(X)
        log_likelihood.append(model.lower_bound_)
        bic.append(model.bic(X))
        aic.append(model.aic(X))
    return {
        "log_likelihood": np.array(log_likelihood),
        "bic": np.array(bic),
        "aic": np.array(aic),
        "best_bic": k_values[int(np.argmin(bic))],
        "best_aic": k_values[int(np.argmin(aic))],
    }


def plot_criteria(curves, k_values=K_VALUES, path=FIGURE_PATH):
    """BIC and AIC against K, one color per seed; save and return the path."""
    path = Path(path)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, (seed, c) in enumerate(curves.items()):
        ax.plot(k_values, c["bic"], "o-", color=f"C{i}", label=f"BIC, random_state={seed}")
        ax.plot(k_values, c["aic"], "s--", color=f"C{i}", label=f"AIC, random_state={seed}")
    ax.set_xticks(list(k_values))
    ax.set_xlabel("Number of components K")
    ax.set_ylabel("Criterion (lower is better)")
    ax.legend()
    fig.tight_layout()
    os.makedirs(path.parent, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main(n_init=5):
    X = load_standardized_heart()
    print("Exercise 12.1: BIC vs AIC on the standardized heart features")
    print(f"Data: {X.shape[0]} rows, {X.shape[1]} features; best of {n_init} starts per fit")
    curves = {seed: criteria_curves(X, n_init=n_init, random_state=seed) for seed in (0, 1)}
    for seed, c in curves.items():
        print(f"\nrandom_state={seed}")
        print(f"{'K':>3} {'log-likelihood':>15} {'BIC':>9} {'AIC':>9}")
        for k, ll, bic, aic in zip(K_VALUES, c["log_likelihood"], c["bic"], c["aic"]):
            print(f"{k:>3} {ll:>15.1f} {bic:>9.0f} {aic:>9.0f}")
        print(f"BIC picks K = {c['best_bic']}, AIC picks K = {c['best_aic']}")

    gaps = np.abs(curves[0]["bic"] - curves[1]["bic"])
    print(f"\nLargest change in BIC between the two seeds: {gaps.max():.0f} "
          f"at K = {K_VALUES[int(gaps.argmax())]}")
    print(
        "Both criteria pick the largest K on offer, so the search range set the answer.\n"
        "Extra components keep winning because they make a yes/no column constant and its\n"
        "variance collapses to reg_covar. Which column is found depends on the start. A curve\n"
        "that moves by thousands with the seed says that the Gaussian model does not fit."
    )
    print(f"\nPlot saved to {plot_criteria(curves)}")
    return curves


if __name__ == "__main__":
    main()
