"""
Solution for Exercise 2: Responsibility Vector
Chapter 12 - Gaussian Mixture Models
Difficulty: Easy

Pick the most ambiguous point of the chapter's overlapping data, compute its
responsibility vector by hand, check that it sums to 1, and compare it with the
hard assignment of K-Means.
"""

import numpy as np

from ml_from_scratch import GaussianMixture, KMeans


def make_overlap_data():
    """The chapter's three overlapping Gaussian clusters, 150 points each."""
    rng = np.random.default_rng(42)
    n = 150
    c1 = rng.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], n)
    c2 = rng.multivariate_normal([3, 3], [[1.5, -0.3], [-0.3, 0.5]], n)
    c3 = rng.multivariate_normal([0, 4], [[0.8, 0], [0, 1.2]], n)
    return np.vstack([c1, c2, c3])


def gaussian_density(x, mean, cov):
    """Density of ``N(mean, cov)`` at the point ``x``."""
    diff = x - mean
    mahalanobis = diff @ np.linalg.solve(cov, diff)
    return float(np.exp(-0.5 * mahalanobis) / np.sqrt(np.linalg.det(2 * np.pi * cov)))


def responsibilities_by_hand(x, weights, means, covariances):
    """Weight times density for every component, divided by the sum over components.

    Plain densities are fine near the data. Far from every component they underflow to
    0 / 0, which is why the maintained class works with logarithms.
    """
    weighted = np.array(
        [w * gaussian_density(x, m, c) for w, m, c in zip(weights, means, covariances)]
    )
    return weighted / weighted.sum()


def hard_vector(x, gmm, kmeans):
    """The K-Means assignment of ``x`` as 0/1 entries in the order of the GMM components.

    The two models number their clusters differently, so each mixture component is paired
    with the nearest K-Means center first.
    """
    distances = np.linalg.norm(gmm.means_[:, None] - kmeans.cluster_centers_, axis=2)
    center_of_component = distances.argmin(axis=1)
    label = kmeans.predict(x[None, :])[0]
    return (center_of_component == label).astype(float)


def main():
    X = make_overlap_data()
    gmm = GaussianMixture(n_components=3, tol=1e-4, random_state=0).fit(X)
    kmeans = KMeans(n_clusters=3, init="kmeans++", n_init=10, random_state=0).fit(X)
    print("Exercise 12.2: Responsibility vector")
    print(f"Fit: log-likelihood {gmm.lower_bound_:.2f} after {gmm.n_iter_} iterations")

    proba = gmm.predict_proba(X)
    index = int(proba.max(axis=1).argmin())
    x = X[index]
    by_hand = responsibilities_by_hand(x, gmm.weights_, gmm.means_, gmm.covariances_)
    hard = hard_vector(x, gmm, kmeans)

    print(f"\nMost ambiguous point: number {index} at ({x[0]:.3f}, {x[1]:.3f})")
    print(f"{'component mean':<18} {'by hand':>8} {'predict_proba':>14} {'K-Means':>8}")
    for mean, r, p, h in zip(gmm.means_, by_hand, proba[index], hard):
        print(f"({mean[0]:6.2f}, {mean[1]:6.2f})   {r:>8.4f} {p:>14.4f} {h:>8.0f}")
    print(f"{'sum':<18} {by_hand.sum():>8.4f} {proba[index].sum():>14.4f} {hard.sum():>8.0f}")

    n_ambiguous = int(np.sum(proba.max(axis=1) < 0.75))
    print(f"\nPoints whose largest responsibility is below 0.75: {n_ambiguous} of {len(X)}")
    print("K-Means gives each of them a hard label and hides the doubt.")
    return {"index": index, "by_hand": by_hand, "proba": proba, "hard": hard}


if __name__ == "__main__":
    main()
