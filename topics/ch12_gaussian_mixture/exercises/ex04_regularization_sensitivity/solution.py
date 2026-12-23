"""
Solution for Exercise 4: Regularization Sensitivity
Chapter 12 - Gaussian Mixture Models
Difficulty: Medium

Fit the mixture with ``reg_covar`` from 1e-8 to 1e-1, on the chapter's 450 points
and on a version with only five points per cluster, and record the final
log-likelihood, the smallest covariance eigenvalue and the condition number.
"""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ml_from_scratch import GaussianMixture  # noqa: E402

FIGURE_PATH = Path("figures/generated/reg_covar_sensitivity.png")
# The four values of the exercise, and one that is clearly too large.
REG_VALUES = (1e-8, 1e-6, 1e-4, 1e-2, 1e-1)


def make_clusters(rng, n):
    """``n`` points from each of the chapter's three overlapping Gaussians."""
    c1 = rng.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], n)
    c2 = rng.multivariate_normal([3, 3], [[1.5, -0.3], [-0.3, 0.5]], n)
    c3 = rng.multivariate_normal([0, 4], [[0.8, 0], [0, 1.2]], n)
    return np.vstack([c1, c2, c3])


def make_overlap_data():
    """The chapter's data: 150 points per cluster."""
    return make_clusters(np.random.default_rng(42), 150)


def make_small_data():
    """The same three cluster shapes with only five points each."""
    return make_clusters(np.random.default_rng(0), 5)


def covariance_health(covariances):
    """Smallest eigenvalue and largest condition number over all components."""
    eigenvalues = np.linalg.eigvalsh(covariances)  # ascending, one row per component
    return float(eigenvalues[:, 0].min()), float((eigenvalues[:, -1] / eigenvalues[:, 0]).max())


def sweep(X, reg_values=REG_VALUES, n_components=3, n_init=10, random_state=0):
    """Fit one model per ``reg_covar`` (best of ``n_init`` random starts); list of dicts.

    Random starts can reach collapsed solutions that a K-Means start misses, and the best
    of several starts prefers them, because they have the higher likelihood.
    """
    rows = []
    for reg in reg_values:
        model = GaussianMixture(
            n_components=n_components,
            reg_covar=reg,
            init_params="random",
            n_init=n_init,
            tol=1e-4,
            max_iter=500,
            random_state=random_state,
        ).fit(X)
        smallest, condition = covariance_health(model.covariances_)
        rows.append({
            "reg_covar": reg,
            "log_likelihood": model.lower_bound_,
            "min_eigenvalue": smallest,
            "condition_number": condition,
            "smallest_component": float(model.weights_.min() * len(X)),
            # True when only reg_covar keeps some covariance from being singular.
            "collapsed": bool(smallest < 1.1 * reg),
        })
    return rows


def fails_without_regularization():
    """Fit points on the x-axis with ``reg_covar=0``; return the error message."""
    t = np.linspace(0, 1, 20)
    try:
        GaussianMixture(n_components=1, reg_covar=0.0).fit(np.column_stack([t, np.zeros(20)]))
    except ValueError as error:
        return str(error)
    return None


def plot_sweeps(sweeps, path=FIGURE_PATH):
    """Log-likelihood and smallest eigenvalue against ``reg_covar``; save, return the path."""
    path = Path(path)
    fig, axes = plt.subplots(1, len(sweeps) + 1, figsize=(5 * (len(sweeps) + 1), 4.5))
    for i, (name, rows) in enumerate(sweeps.items()):
        reg = [r["reg_covar"] for r in rows]
        axes[i].semilogx(reg, [r["log_likelihood"] for r in rows], "o-", color=f"C{i}")
        axes[i].set_title(name)
        axes[i].set_xlabel("reg_covar")
        axes[i].set_ylabel("Final log-likelihood")
        axes[-1].loglog(reg, [r["min_eigenvalue"] for r in rows], "o-", color=f"C{i}", label=name)
    axes[-1].loglog(REG_VALUES, REG_VALUES, "k:", label="reg_covar itself")
    axes[-1].set_xlabel("reg_covar")
    axes[-1].set_ylabel("Smallest covariance eigenvalue")
    axes[-1].legend()
    fig.tight_layout()
    os.makedirs(path.parent, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main():
    print("Exercise 12.4: Sensitivity to reg_covar")
    sweeps = {
        "150 points per cluster": sweep(make_overlap_data(), n_init=2),
        "5 points per cluster": sweep(make_small_data(), n_init=10),
    }
    for name, rows in sweeps.items():
        print(f"\n{name}")
        print(f"{'reg_covar':>9} {'log-lik.':>10} {'min eigenvalue':>15} {'condition':>10} "
              f"{'smallest component':>19} {'collapsed':>10}")
        for r in rows:
            print(f"{r['reg_covar']:>9.0e} {r['log_likelihood']:>10.2f} "
                  f"{r['min_eigenvalue']:>15.2e} {r['condition_number']:>10.1e} "
                  f"{r['smallest_component']:>12.1f} points {str(r['collapsed']):>10}")
    print(
        "\nWith 150 points per cluster reg_covar hardly matters up to 0.01.\n"
        "With 5 points per cluster one component settles on two points. Two points lie on a\n"
        "line, so the variance across that line is reg_covar and nothing else. Making\n"
        "reg_covar 100 times smaller then raises the log-likelihood by 2 * log(100) / 2 = 4.6\n"
        "without describing the data any better. At 0.01 the collapse no longer pays."
    )
    print(f"\nreg_covar = 0 on points that lie on the x-axis: {fails_without_regularization()}")
    print(f"\nPlot saved to {plot_sweeps(sweeps)}")
    return sweeps


if __name__ == "__main__":
    main()
