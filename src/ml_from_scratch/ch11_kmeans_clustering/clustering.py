"""K-Means clustering (Chapter 11).

``GaussianMixture`` is also importable from this module; it is maintained in
:mod:`ml_from_scratch.ch12_gaussian_mixture.clustering`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Union

import numpy as np

from .._estimator import BaseEstimator
from ..ch03_gradient_descent.validation import check_features, check_is_fitted

if TYPE_CHECKING:
    from ..ch12_gaussian_mixture.clustering import GaussianMixture

__all__ = ["GaussianMixture", "KMeans", "kmeans_plusplus_init"]


def __getattr__(name: str) -> Any:
    # Loaded on demand: the Chapter 12 module imports KMeans from this one.
    if name == "GaussianMixture":
        from ..ch12_gaussian_mixture.clustering import GaussianMixture

        return GaussianMixture
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _squared_distances(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances, shape (n_samples, n_centers)."""
    return np.sum((X[:, np.newaxis] - centers) ** 2, axis=2)


def kmeans_plusplus_init(X: np.ndarray, n_clusters: int, rng: np.random.Generator) -> np.ndarray:
    """
    K-Means++ initialization.

    The first centroid is a uniformly random sample. Each later one is a sample
    drawn with probability proportional to its squared distance to the nearest
    centroid chosen so far.
    """
    n_samples = X.shape[0]
    centroids = np.zeros((n_clusters, X.shape[1]))
    centroids[0] = X[rng.integers(n_samples)]

    for i in range(1, n_clusters):
        distances = np.min(_squared_distances(X, centroids[:i]), axis=1)
        total = distances.sum()
        # total == 0 when every sample coincides with a centroid: choose uniformly.
        probs = distances / total if total > 0 else None
        centroids[i] = X[rng.choice(n_samples, p=probs)]

    return centroids


class KMeans(BaseEstimator):
    """
    K-Means clustering (Lloyd's algorithm).

    Parameters
    ----------
    n_clusters : int, default=8
        Number of clusters.
    init : {'k-means++', 'kmeans++', 'random'} or ndarray, default='k-means++'
        Initialization method (both spellings of k-means++ are accepted), or
        starting centers with shape (n_clusters, n_features).
    n_init : int, default=10
        Number of runs with different starting centers; the run with the lowest
        inertia is kept. A single run is made when ``init`` is an array.
    max_iter : int, default=300
        Maximum iterations per run.
    tol : float, default=1e-4
        Stop when the centers move by at most this much (Euclidean norm over
        all centers, in the units of ``X``).
    verbose : bool, default=False
        Print progress.
    random_state : int, optional
        Random seed.

    Attributes
    ----------
    cluster_centers_ : ndarray, shape (n_clusters, n_features)
        Cluster centers.
    labels_ : ndarray, shape (n_samples,)
        Labels for each training sample.
    inertia_ : float
        Sum of squared distances to the closest cluster center.
    n_iter_ : int
        Number of iterations of the best run.
    """

    def __init__(
        self,
        n_clusters: int = 8,
        init: Union[str, np.ndarray] = "k-means++",
        n_init: int = 10,
        max_iter: int = 300,
        tol: float = 1e-4,
        verbose: bool = False,
        random_state: Optional[int] = None,
    ):
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.verbose = verbose
        self.random_state = random_state

        self.cluster_centers_: Optional[np.ndarray] = None
        self.labels_: Optional[np.ndarray] = None
        self.inertia_: Optional[float] = None
        self.n_iter_: Optional[int] = None

    def _initialize_centroids(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Starting centers for one run."""
        if not isinstance(self.init, str):
            centers = np.array(self.init, dtype=float)
            if centers.shape != (self.n_clusters, X.shape[1]):
                raise ValueError(
                    f"init has shape {centers.shape}, expected {(self.n_clusters, X.shape[1])}"
                )
            return centers
        if self.init in ("k-means++", "kmeans++"):
            return kmeans_plusplus_init(X, self.n_clusters, rng)
        if self.init == "random":
            return X[rng.choice(X.shape[0], self.n_clusters, replace=False)]
        raise ValueError(f"Unknown init method: {self.init!r}")

    def _update_centers(
        self, X: np.ndarray, labels: np.ndarray, distances: np.ndarray
    ) -> np.ndarray:
        """Mean of each cluster; an empty cluster moves to the worst-fitted sample."""
        centers = np.zeros((self.n_clusters, X.shape[1]))
        # Samples ordered from farthest to nearest to their current center.
        farthest = iter(np.argsort(-distances[np.arange(len(X)), labels], kind="stable"))
        for k in range(self.n_clusters):
            mask = labels == k
            centers[k] = X[mask].mean(axis=0) if mask.any() else X[next(farthest)]
        return centers

    def _kmeans_single(
        self, X: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, float, int]:
        """One run of Lloyd's algorithm: (centers, labels, inertia, n_iter)."""
        centers = self._initialize_centroids(X, rng)
        n_iter = 0
        for n_iter in range(1, self.max_iter + 1):
            distances = _squared_distances(X, centers)
            labels = np.argmin(distances, axis=1)
            new_centers = self._update_centers(X, labels, distances)
            shift = np.linalg.norm(new_centers - centers)
            centers = new_centers
            if shift <= self.tol:
                if self.verbose:
                    print(f"Converged at iteration {n_iter}")
                break

        distances = _squared_distances(X, centers)
        labels = np.argmin(distances, axis=1)
        inertia = float(np.sum(distances[np.arange(len(X)), labels]))
        return centers, labels, inertia, n_iter

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "KMeans":
        """Cluster ``X``; ``y`` is ignored."""
        X = check_features(X)
        if not 1 <= self.n_clusters <= X.shape[0]:
            raise ValueError(
                f"n_clusters must be between 1 and n_samples={X.shape[0]}, got {self.n_clusters}"
            )
        if self.n_init < 1 or self.max_iter < 1:
            raise ValueError("n_init and max_iter must be >= 1")

        rng = np.random.default_rng(self.random_state)
        n_runs = self.n_init if isinstance(self.init, str) else 1
        best = self._kmeans_single(X, rng)
        for _ in range(n_runs - 1):
            run = self._kmeans_single(X, rng)
            if run[2] < best[2]:
                best = run
        self.cluster_centers_, self.labels_, self.inertia_, self.n_iter_ = best
        return self

    def _distances_to_centers(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, ["cluster_centers_"])
        assert self.cluster_centers_ is not None
        X = check_features(X, self.cluster_centers_.shape[1])
        return _squared_distances(X, self.cluster_centers_)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Index of the closest cluster center for each sample."""
        return np.argmin(self._distances_to_centers(X), axis=1)

    def fit_predict(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
        """Fit and return the training labels."""
        self.fit(X)
        assert self.labels_ is not None
        return self.labels_

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Euclidean distance from each sample to every center."""
        return np.sqrt(self._distances_to_centers(X))

    def score(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> float:
        """Negative inertia on ``X`` (higher is better), as in scikit-learn."""
        return float(-np.sum(np.min(self._distances_to_centers(X), axis=1)))
