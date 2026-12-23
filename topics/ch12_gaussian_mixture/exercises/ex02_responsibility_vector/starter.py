"""
Starter for Exercise 2: Responsibility Vector
Chapter 12 - Gaussian Mixture Models
Difficulty: Easy

Pick a point in the overlap of the chapter's synthetic data, compute its
responsibility vector by hand, check that it sums to 1, and compare it with the
hard K-Means assignment. The data and both fits are provided; fill in the TODOs.
"""

import numpy as np

from ml_from_scratch import GaussianMixture, KMeans


def make_overlap_data():
    """The chapter's three overlapping Gaussian clusters, 150 points each (provided)."""
    rng = np.random.default_rng(42)
    n = 150
    c1 = rng.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], n)
    c2 = rng.multivariate_normal([3, 3], [[1.5, -0.3], [-0.3, 0.5]], n)
    c3 = rng.multivariate_normal([0, 4], [[0.8, 0], [0, 1.2]], n)
    return np.vstack([c1, c2, c3])


def gaussian_density(x, mean, cov):
    """Density of ``N(mean, cov)`` at the point ``x``."""
    # TODO: use np.linalg.solve and np.linalg.det
    raise NotImplementedError("TODO: gaussian_density")


def responsibilities_by_hand(x, weights, means, covariances):
    """Weight times density for every component, divided by the sum over components."""
    # TODO
    raise NotImplementedError("TODO: responsibilities_by_hand")


def hard_vector(x, gmm, kmeans):
    """The K-Means assignment of ``x`` as 0/1 entries in the order of the GMM components.

    K-Means and the mixture number their clusters differently, so pair each GMM mean with
    the nearest K-Means center first.
    """
    # TODO
    raise NotImplementedError("TODO: hard_vector")


def main():
    X = make_overlap_data()
    gmm = GaussianMixture(n_components=3, tol=1e-4, random_state=0).fit(X)
    kmeans = KMeans(n_clusters=3, init="kmeans++", n_init=10, random_state=0).fit(X)
    print(f"Data: {X.shape}; mixture weights {np.round(gmm.weights_, 3)}")
    try:
        # TODO: replace 0 with the index of a point in the overlap region
        x = X[0]
        r = responsibilities_by_hand(x, gmm.weights_, gmm.means_, gmm.covariances_)
        print("By hand:      ", r, "sum", r.sum())
        print("predict_proba:", gmm.predict_proba(x[None, :])[0])
        print("K-Means:      ", hard_vector(x, gmm, kmeans))
    except NotImplementedError as exc:
        print(f"Not implemented yet: {exc}")


if __name__ == "__main__":
    main()
