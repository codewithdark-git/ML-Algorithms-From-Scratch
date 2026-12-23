"""
Solution for Exercise 5: Iris Comparison
Chapter 12 - Gaussian Mixture Models
Difficulty: Hard

Fit a three-component mixture and K-Means to Iris, score both against the species
with the Adjusted Rand Index, and look at the within-species covariances to see
why the mixture agrees better. The comparison runs on the raw measurements, as in
Chapter 11, and on standardized ones.
"""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.datasets import load_iris  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

from ml_from_scratch import GaussianMixture, KMeans, StandardScaler  # noqa: E402

FIGURE_PATH = Path("figures/generated/iris_comparison.png")
SPECIES = ("setosa", "versicolor", "virginica")


def contingency(y_true, labels):
    """Count matrix: rows are species, columns are clusters."""
    clusters = np.unique(labels)
    return np.array(
        [[np.sum((y_true == s) & (labels == c)) for c in clusters] for s in np.unique(y_true)]
    )


def compare(X, y, random_state=0, init_params="kmeans"):
    """Fit both models to ``X``; return labels, ARI scores and the fitted mixture."""
    kmeans = KMeans(n_clusters=3, init="kmeans++", n_init=10, random_state=random_state).fit(X)
    gmm = GaussianMixture(
        n_components=3,
        init_params=init_params,
        tol=1e-4,
        max_iter=500,
        random_state=random_state,
    ).fit(X)
    gmm_labels = gmm.predict(X)
    return {
        "kmeans_labels": kmeans.labels_,
        "gmm_labels": gmm_labels,
        "kmeans_ari": float(adjusted_rand_score(y, kmeans.labels_)),
        "gmm_ari": float(adjusted_rand_score(y, gmm_labels)),
        "gmm": gmm,
    }


def elongation(X, y):
    """For each species, the ratio of the longest to the shortest standard deviation."""
    ratios = {}
    for s in np.unique(y):
        eigenvalues = np.linalg.eigvalsh(np.cov(X[y == s].T))
        ratios[SPECIES[s]] = float(np.sqrt(eigenvalues[-1] / eigenvalues[0]))
    return ratios


def plot_iris(X, y, result, path=FIGURE_PATH):
    """Petal length and width colored by species, K-Means and mixture; return the path."""
    path = Path(path)
    panels = (
        ("true species", y),
        (f"K-Means, ARI {result['kmeans_ari']:.3f}", result["kmeans_labels"]),
        (f"Gaussian mixture, ARI {result['gmm_ari']:.3f}", result["gmm_labels"]),
    )
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    for ax, (title, labels) in zip(axes, panels):
        ax.scatter(X[:, 2], X[:, 3], c=labels, cmap="tab10", vmax=9, s=20)
        ax.set_title(title)
        ax.set_xlabel("petal length (cm)")
    axes[0].set_ylabel("petal width (cm)")
    fig.tight_layout()
    os.makedirs(path.parent, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main(random_state=0):
    X, y = load_iris(return_X_y=True)
    results = {
        "raw": compare(X, y, random_state),
        "standardized": compare(StandardScaler().fit_transform(X), y, random_state),
    }
    print("Exercise 12.5: Gaussian mixture vs K-Means on Iris")
    print(f"\n{'features':<13} {'K-Means ARI':>12} {'GMM ARI':>9}")
    for name, r in results.items():
        print(f"{name:<13} {r['kmeans_ari']:>12.3f} {r['gmm_ari']:>9.3f}")

    raw = results["raw"]
    print("\nSpecies (rows) by cluster (columns), raw features")
    for title, labels in (("K-Means", raw["kmeans_labels"]), ("mixture", raw["gmm_labels"])):
        print(f"  {title}")
        for species, row in zip(SPECIES, contingency(y, labels)):
            print(f"    {species:<11} {row}")
    unsure = int(np.sum(raw["gmm"].predict_proba(X).max(axis=1) < 0.75))
    print(f"Flowers whose largest responsibility is below 0.75: {unsure} of {len(X)}")

    ratios = {species: round(r, 1) for species, r in elongation(X, y).items()}
    print(f"\nLongest / shortest spread inside each species: {ratios}")
    print(
        "The species are long, tilted ellipsoids. A full covariance can follow them, and\n"
        "rescaling the features does not change the grouping. K-Means looks for round\n"
        "clusters of similar size, mixes versicolor and virginica, and depends on the scaling."
    )

    random_start = compare(X, y, random_state, init_params="random")
    print(f"\nOne random start: log-likelihood {random_start['gmm'].lower_bound_:.1f}, "
          f"ARI {random_start['gmm_ari']:.3f} (K-Means start: {raw['gmm'].lower_bound_:.1f}, "
          f"{raw['gmm_ari']:.3f})")
    print(
        "The mixture can also do worse than K-Means: it has 44 parameters for 150 flowers\n"
        "and can stop in a poor local optimum when it starts badly."
    )
    print(f"\nPlot saved to {plot_iris(X, y, raw)}")
    return {**results, "random_start": random_start}


if __name__ == "__main__":
    main()
