"""
Starter for Exercise 3: Diagonal Covariance
Chapter 12 - Gaussian Mixture Models
Difficulty: Medium

Change the M-step so that it sets the off-diagonal covariance elements to zero
after each update, then compare shapes and log-likelihood with the full version.
The data is provided; fill in the TODOs.
"""

import os  # noqa: F401
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402,F401
import numpy as np  # noqa: E402

from ml_from_scratch import GaussianMixture  # noqa: E402

FIGURE_PATH = Path("figures/generated/diagonal_vs_full_covariance.png")


class GaussianMixtureDiagonal(GaussianMixture):
    """Full-covariance EM whose M-step keeps only the variances."""

    def _m_step(self, X, responsibilities):
        # TODO: call super()._m_step(X, responsibilities), then zero the off-diagonal
        #       elements of self.covariances_, shape (n_components, n_features, n_features)
        raise NotImplementedError("TODO: GaussianMixtureDiagonal._m_step")

    def _n_parameters(self):
        # TODO: (K - 1) weights + K * d means + K * d variances, used by bic() and aic()
        raise NotImplementedError("TODO: GaussianMixtureDiagonal._n_parameters")


def make_overlap_data():
    """The chapter's three overlapping Gaussian clusters, 150 points each (provided)."""
    rng = np.random.default_rng(42)
    n = 150
    c1 = rng.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], n)
    c2 = rng.multivariate_normal([3, 3], [[1.5, -0.3], [-0.3, 0.5]], n)
    c3 = rng.multivariate_normal([0, 4], [[0.8, 0], [0, 1.2]], n)
    return np.vstack([c1, c2, c3])


def plot_shapes(X, models, path=FIGURE_PATH):
    """Draw the points and an ellipse per component for each model; save, return the path."""
    # TODO: np.linalg.eigh(cov) gives the squared half-axes and their directions
    raise NotImplementedError("TODO: plot_shapes")


def main():
    X = make_overlap_data()
    settings = dict(n_components=3, tol=1e-4, max_iter=500, random_state=0)
    full = GaussianMixture(**settings).fit(X)
    print(f"Full covariance: log-likelihood {full.lower_bound_:.2f}, BIC {full.bic(X):.1f}")
    try:
        diagonal = GaussianMixtureDiagonal(**settings).fit(X)
        print(f"Diagonal: log-likelihood {diagonal.lower_bound_:.2f}, BIC {diagonal.bic(X):.1f}")
        print("Plot saved to", plot_shapes(X, {"full": full, "diagonal": diagonal}))
    except NotImplementedError as exc:
        print(f"Not implemented yet: {exc}")


if __name__ == "__main__":
    main()
