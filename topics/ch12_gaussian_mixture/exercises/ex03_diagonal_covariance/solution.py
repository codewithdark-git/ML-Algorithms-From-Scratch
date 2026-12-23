"""
Solution for Exercise 3: Diagonal Covariance
Chapter 12 - Gaussian Mixture Models
Difficulty: Medium

Change the M-step so that it sets the off-diagonal covariance elements to zero
after each update, and compare the cluster shapes and the log-likelihood with the
full-covariance model on the chapter's overlapping data.
"""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

from ml_from_scratch import GaussianMixture  # noqa: E402

FIGURE_PATH = Path("figures/generated/diagonal_vs_full_covariance.png")


class GaussianMixtureDiagonal(GaussianMixture):
    """Full-covariance EM whose M-step keeps only the variances.

    Zeroing the off-diagonal elements gives the exact maximum-likelihood update for
    diagonal covariances, because each variance is estimated on its own. The
    log-likelihood therefore still rises at every iteration.
    """

    def _m_step(self, X, responsibilities):
        super()._m_step(X, responsibilities)
        keep = np.eye(X.shape[1], dtype=bool)
        self.covariances_ = np.where(keep, self.covariances_, 0.0)

    def _n_parameters(self):
        """Fewer free parameters for BIC and AIC: K * d variances, no covariances."""
        k, d = self.means_.shape
        return (k - 1) + k * d + k * d


def make_overlap_data():
    """The chapter's three overlapping Gaussian clusters, 150 points each."""
    rng = np.random.default_rng(42)
    n = 150
    c1 = rng.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], n)
    c2 = rng.multivariate_normal([3, 3], [[1.5, -0.3], [-0.3, 0.5]], n)
    c3 = rng.multivariate_normal([0, 4], [[0.8, 0], [0, 1.2]], n)
    return np.vstack([c1, c2, c3])


def fit_both(X, n_components=3, random_state=0):
    """Return ``{"full": model, "diagonal": model}``."""
    settings = dict(n_components=n_components, tol=1e-4, max_iter=500, random_state=random_state)
    return {
        "full": GaussianMixture(**settings).fit(X),
        "diagonal": GaussianMixtureDiagonal(**settings).fit(X),
    }


def ellipse_axes(cov):
    """Return ``(width, height, angle)`` of the 1-standard-deviation ellipse of ``cov``.

    The angle, in degrees above -90 and up to 90, is the direction of the longer axis.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    vx, vy = eigenvectors[:, -1]
    angle = 90 - (90 - np.degrees(np.arctan2(vy, vx))) % 180
    return 2 * np.sqrt(eigenvalues[-1]), 2 * np.sqrt(eigenvalues[0]), angle


def fraction_reassigned(models, X):
    """Share of points whose cluster differs, after pairing components by nearest mean."""
    full, diagonal = models["full"], models["diagonal"]
    distances = np.linalg.norm(diagonal.means_[:, None] - full.means_, axis=2)
    renamed = distances.argmin(axis=1)[diagonal.predict(X)]
    return float(np.mean(renamed != full.predict(X)))


def plot_shapes(X, models, path=FIGURE_PATH):
    """Points and 1- and 2-standard-deviation ellipses of each model; return the path."""
    path = Path(path)
    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 5), squeeze=False)
    for ax, (name, model) in zip(axes[0], models.items()):
        ax.scatter(X[:, 0], X[:, 1], c=model.predict(X), cmap="tab10", vmax=9, s=10, alpha=0.6)
        for mean, cov in zip(model.means_, model.covariances_):
            width, height, angle = ellipse_axes(cov)
            for scale, style in ((1, "-"), (2, "--")):
                ax.add_patch(Ellipse(mean, scale * width, scale * height, angle=angle,
                                     fill=False, linestyle=style, linewidth=2))
        ax.set_title(f"{name} covariance, log-likelihood {model.lower_bound_:.1f}")
        ax.set_aspect("equal")
    fig.tight_layout()
    os.makedirs(path.parent, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main(random_state=0):
    X = make_overlap_data()
    models = fit_both(X, random_state=random_state)
    print("Exercise 12.3: Diagonal vs full covariance")
    print(f"\n{'covariance':<11} {'log-likelihood':>15} {'BIC':>8} {'AIC':>8} {'iterations':>11}")
    for name, model in models.items():
        print(f"{name:<11} {model.lower_bound_:>15.2f} {model.bic(X):>8.1f} "
              f"{model.aic(X):>8.1f} {model.n_iter_:>11}")

    print(f"\n{'covariance':<11} {'component mean':<16} {'correlation':>11} {'tilt':>7}")
    for name, model in models.items():
        for mean, cov in zip(model.means_, model.covariances_):
            correlation = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
            print(f"{name:<11} ({mean[0]:5.2f}, {mean[1]:5.2f})   {correlation:>11.2f} "
                  f"{ellipse_axes(cov)[2]:>6.0f}")
    print(f"\nPoints that change cluster: {fraction_reassigned(models, X):.1%}")
    print(
        "The diagonal ellipses cannot tilt: their axes stay parallel to the coordinate axes.\n"
        "The model has 3 fewer parameters and a lower log-likelihood. BIC still prefers the\n"
        "full covariance here, because the features really are correlated inside clusters."
    )
    print(f"\nPlot saved to {plot_shapes(X, models)}")
    return models


if __name__ == "__main__":
    main()
