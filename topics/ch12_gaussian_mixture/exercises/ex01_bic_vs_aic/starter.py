"""
Starter for Exercise 1: BIC vs AIC
Chapter 12 - Gaussian Mixture Models
Difficulty: Easy

Fit the standardized heart features with 2 to 6 components (best of five starts),
compute BIC and AIC, and find the K each criterion picks. Repeat with another
seed. The data is loaded for you; fill in the functions marked TODO.
"""

import os  # noqa: F401
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402,F401
import numpy as np  # noqa: E402,F401

from ml_from_scratch import (  # noqa: E402
    GaussianMixture,  # noqa: F401
    StandardScaler,
    load_heart_disease,
)

FIGURE_PATH = Path("figures/generated/bic_vs_aic.png")
K_VALUES = (2, 3, 4, 5, 6)


def load_standardized_heart():
    """Return the 13 heart features with mean 0 and standard deviation 1 (provided)."""
    X, _ = load_heart_disease()
    return StandardScaler().fit_transform(X)


def n_free_parameters(k, d):
    """Free parameters: K - 1 weights, K means and K symmetric covariance matrices."""
    # TODO
    raise NotImplementedError("TODO: n_free_parameters")


def information_criteria(log_likelihood, n_params, n_samples):
    """Return ``(bic, aic)``; check them against ``model.bic(X)`` and ``model.aic(X)``."""
    # TODO
    raise NotImplementedError("TODO: information_criteria")


def criteria_curves(X, k_values=K_VALUES, n_init=5, random_state=0):
    """Fit one ``GaussianMixture`` per K (use ``tol=1e-4``).

    Return a dict with the arrays ``log_likelihood``, ``bic`` and ``aic`` and the chosen
    ``best_bic`` and ``best_aic``.
    """
    # TODO
    raise NotImplementedError("TODO: criteria_curves")


def plot_criteria(curves, k_values=K_VALUES, path=FIGURE_PATH):
    """Plot BIC and AIC against K for ``{seed: curves}``; save and return the path."""
    # TODO
    raise NotImplementedError("TODO: plot_criteria")


def main():
    X = load_standardized_heart()
    print(f"Heart features: {X.shape}")
    try:
        curves = {seed: criteria_curves(X, random_state=seed) for seed in (0, 1)}
        for seed, c in curves.items():
            print(f"seed {seed}: BIC picks {c['best_bic']}, AIC picks {c['best_aic']}")
        print("Plot saved to", plot_criteria(curves))
    except NotImplementedError as exc:
        print(f"Not implemented yet: {exc}")


if __name__ == "__main__":
    main()
