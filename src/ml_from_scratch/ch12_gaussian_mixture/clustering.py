"""Gaussian mixture models fitted with Expectation-Maximization (Chapter 12).

All densities are handled as logarithms and combined with the log-sum-exp
trick, so a point far from every component does not underflow to 0 / 0.
Covariances are factored with a Cholesky decomposition instead of being
inverted.

``KMeans`` is also importable from this module; it is maintained in
:mod:`ml_from_scratch.ch11_kmeans_clustering.clustering`.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .._estimator import BaseEstimator
from ..ch03_gradient_descent.validation import check_features, check_is_fitted
from ..ch11_kmeans_clustering.clustering import (
    KMeans,
    _squared_distances,
    kmeans_plusplus_init,
)

__all__ = ["GaussianMixture", "KMeans", "kmeans_plusplus_init"]

KMEANS_ROUNDS = 20  # K-Means updates of the starting means, as in Chapter 12


def _logsumexp(a: np.ndarray) -> np.ndarray:
    """``log(sum(exp(a), axis=1))`` without overflow or underflow."""
    a_max = np.max(a, axis=1, keepdims=True)
    return (a_max + np.log(np.sum(np.exp(a - a_max), axis=1, keepdims=True)))[:, 0]


class GaussianMixture(BaseEstimator):
    """
    Gaussian mixture model fitted with Expectation-Maximization (EM).

    Parameters
    ----------
    n_components : int, default=1
        Number of mixture components.
    covariance_type : {'full', 'tied', 'diag', 'spherical'}, default='full'
        ``'full'``: one covariance matrix per component; ``'tied'``: one matrix
        shared by all; ``'diag'``: one variance per component and feature;
        ``'spherical'``: one variance per component.
    max_iter : int, default=100
        Maximum number of EM iterations per run.
    tol : float, default=1e-3
        Stop when the total log-likelihood of the training data changes by
        less than ``tol``. (The Chapter 12 class uses 1e-4. scikit-learn
        applies its ``tol`` to the mean per sample.)
    reg_covar : float, default=1e-6
        Added to every variance so that no covariance becomes singular.
    init_params : {'kmeans', 'random'}, default='kmeans'
        Both start with equal weights, randomly chosen samples as means and the
        covariance of the whole dataset for every component, as in Chapter 12
        (whose class calls this argument ``init``). ``'kmeans'`` then moves the
        means with 20 rounds of K-Means. scikit-learn also takes the starting
        weights and covariances from the K-Means clusters, so it can reach a
        different optimum. EM finds a local optimum, and neither start is
        always better: compare both, or raise ``n_init``.
    verbose : bool, default=False
        Print progress.
    random_state : int, optional
        Random seed.
    n_init : int, default=1
        Number of EM runs from different starts; the run with the highest
        log-likelihood is kept.

    Attributes
    ----------
    weights_ : ndarray, shape (n_components,)
        Mixing weights; they sum to 1.
    means_ : ndarray, shape (n_components, n_features)
        Component means.
    covariances_ : ndarray
        Shape ``(n_components, n_features, n_features)`` for 'full',
        ``(n_features, n_features)`` for 'tied', ``(n_components, n_features)``
        for 'diag' and ``(n_components,)`` for 'spherical'.
    converged_ : bool
        Whether the kept run met ``tol`` before ``max_iter``.
    n_iter_ : int
        Number of EM iterations of the kept run.
    lower_bound_ : float
        Total log-likelihood of the training data under the final parameters.
    log_likelihood_history_ : list of float
        Total log-likelihood after every iteration of the kept run.
    """

    def __init__(
        self,
        n_components: int = 1,
        covariance_type: str = "full",
        max_iter: int = 100,
        tol: float = 1e-3,
        reg_covar: float = 1e-6,
        init_params: str = "kmeans",
        verbose: bool = False,
        random_state: Optional[int] = None,
        n_init: int = 1,
    ):
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.max_iter = max_iter
        self.tol = tol
        self.reg_covar = reg_covar
        self.init_params = init_params
        self.verbose = verbose
        self.random_state = random_state
        self.n_init = n_init

        self.means_: Optional[np.ndarray] = None
        self.covariances_: Optional[np.ndarray] = None
        self.weights_: Optional[np.ndarray] = None
        self.converged_ = False
        self.n_iter_ = 0
        self.lower_bound_ = -np.inf
        self.log_likelihood_history_: list[float] = []

    # ----- initialization ---------------------------------------------------

    def _initialize_parameters(self, X: np.ndarray, rng: np.random.Generator) -> None:
        """Set starting weights, means and covariances as in Chapter 12."""
        n_samples, n_features = X.shape
        K = self.n_components
        if self.init_params not in ("kmeans", "random"):
            raise ValueError(f"init_params must be 'kmeans' or 'random', got {self.init_params!r}")

        self.weights_ = np.full(K, 1.0 / K)
        self.means_ = X[rng.choice(n_samples, K, replace=False)].copy()
        if self.init_params == "kmeans":
            for _ in range(KMEANS_ROUNDS):
                labels = _squared_distances(X, self.means_).argmin(axis=1)
                for k in range(K):
                    if np.any(labels == k):  # an empty cluster keeps its mean
                        self.means_[k] = X[labels == k].mean(axis=0)

        # Every component starts with the sample covariance of the whole dataset.
        cov = np.atleast_2d(np.cov(X.T, ddof=min(1, n_samples - 1)))
        cov = cov + self.reg_covar * np.eye(n_features)
        if self.covariance_type == "full":
            self.covariances_ = np.tile(cov, (K, 1, 1))
        elif self.covariance_type == "tied":
            self.covariances_ = cov
        elif self.covariance_type == "diag":
            self.covariances_ = np.tile(np.diag(cov), (K, 1))
        else:  # spherical
            self.covariances_ = np.full(K, np.diag(cov).mean())

    # ----- EM steps ---------------------------------------------------------

    def _log_gaussian(self, X: np.ndarray, k: int) -> np.ndarray:
        """Log density of component ``k`` at every row of ``X``."""
        assert self.means_ is not None and self.covariances_ is not None
        n_features = X.shape[1]
        diff = X - self.means_[k]
        cov = self.covariances_ if self.covariance_type == "tied" else self.covariances_[k]

        if self.covariance_type in ("full", "tied"):
            try:
                L = np.linalg.cholesky(cov)
            except np.linalg.LinAlgError as error:
                raise ValueError(
                    f"The covariance of component {k} is not positive definite. The component "
                    "may have collapsed onto a few samples; use fewer components or a larger "
                    "reg_covar."
                ) from error
            z = np.linalg.solve(L, diff.T)  # cov = L L^T, so diff^T cov^-1 diff = |L^-1 diff|^2
            mahalanobis = np.sum(z**2, axis=0)
            log_det = 2.0 * np.sum(np.log(np.diag(L)))
        else:
            variances = np.broadcast_to(cov, (n_features,))
            if np.any(variances <= 0):
                raise ValueError(f"Component {k} has zero variance; use a larger reg_covar.")
            mahalanobis = np.sum(diff**2 / variances, axis=1)
            log_det = np.sum(np.log(variances))
        return -0.5 * (n_features * np.log(2.0 * np.pi) + log_det + mahalanobis)

    def _log_weighted_densities(self, X: np.ndarray) -> np.ndarray:
        """``log(weight_k * N(x_i | mean_k, cov_k))``, shape (n_samples, n_components)."""
        assert self.weights_ is not None
        with np.errstate(divide="ignore"):  # a component with weight 0 contributes log 0 = -inf
            log_weights = np.log(self.weights_)
        return log_weights + np.column_stack(
            [self._log_gaussian(X, k) for k in range(self.n_components)]
        )

    def _e_step(self, X: np.ndarray) -> np.ndarray:
        """Responsibilities: posterior probability of each component for each sample."""
        log_wd = self._log_weighted_densities(X)
        return np.exp(log_wd - _logsumexp(log_wd)[:, None])

    def _m_step(self, X: np.ndarray, responsibilities: np.ndarray) -> None:
        """Re-estimate the parameters from the responsibilities."""
        n_samples, n_features = X.shape
        # The tiny constant avoids 0 / 0 for a component that lost all its samples.
        nk = responsibilities.sum(axis=0) + 10 * np.finfo(float).eps
        self.weights_ = nk / nk.sum()
        self.means_ = (responsibilities.T @ X) / nk[:, None]

        scatter = np.zeros((self.n_components, n_features, n_features))
        for k in range(self.n_components):
            diff = X - self.means_[k]
            scatter[k] = (responsibilities[:, k : k + 1] * diff).T @ diff

        ridge = self.reg_covar * np.eye(n_features)
        if self.covariance_type == "full":
            self.covariances_ = scatter / nk[:, None, None] + ridge
        elif self.covariance_type == "tied":
            self.covariances_ = scatter.sum(axis=0) / n_samples + ridge
        else:
            variances = np.diagonal(scatter, axis1=1, axis2=2) / nk[:, None] + self.reg_covar
            if self.covariance_type == "diag":
                self.covariances_ = variances
            else:  # spherical
                self.covariances_ = variances.mean(axis=1)

    def _compute_log_likelihood(self, X: np.ndarray) -> float:
        """Total log-likelihood ``sum_i log sum_k weight_k N(x_i | mean_k, cov_k)``."""
        return float(np.sum(_logsumexp(self._log_weighted_densities(X))))

    def _run_em(self, X: np.ndarray, rng: np.random.Generator) -> tuple[list[float], bool]:
        """One EM run; returns the log-likelihood history and whether it converged."""
        self._initialize_parameters(X, rng)
        history: list[float] = []
        previous = -np.inf
        for iteration in range(1, self.max_iter + 1):
            self._m_step(X, self._e_step(X))
            current = self._compute_log_likelihood(X)
            history.append(current)
            if self.verbose and iteration % 10 == 0:
                print(f"Iteration {iteration}: log-likelihood = {current:.4f}")
            if abs(current - previous) < self.tol:
                if self.verbose:
                    print(f"Converged at iteration {iteration}")
                return history, True
            previous = current
        return history, False

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "GaussianMixture":
        """Fit the mixture to ``X`` with EM; ``y`` is ignored."""
        X = check_features(X)
        if self.covariance_type not in ("full", "tied", "diag", "spherical"):
            raise ValueError(f"Unknown covariance_type: {self.covariance_type!r}")
        if not 1 <= self.n_components <= X.shape[0]:
            raise ValueError(
                f"n_components must be between 1 and n_samples={X.shape[0]}, "
                f"got {self.n_components}"
            )
        if self.n_init < 1 or self.max_iter < 1:
            raise ValueError("n_init and max_iter must be >= 1")

        rng = np.random.default_rng(self.random_state)
        best = None
        for _ in range(self.n_init):
            history, converged = self._run_em(X, rng)
            if best is None or history[-1] > best[3][-1]:
                best = (self.weights_, self.means_, self.covariances_, history, converged)
        assert best is not None
        self.weights_, self.means_, self.covariances_, history, self.converged_ = best
        self.log_likelihood_history_ = history
        self.lower_bound_ = history[-1]
        self.n_iter_ = len(history)
        return self

    # ----- prediction and model selection -----------------------------------

    def _check_X(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, ["means_"])
        assert self.means_ is not None
        return check_features(X, self.means_.shape[1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Index of the most probable component for each sample."""
        return np.argmax(self._log_weighted_densities(self._check_X(X)), axis=1)

    def fit_predict(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
        """Fit the model and return the component index of each training sample."""
        return self.fit(X).predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Responsibilities, shape (n_samples, n_components); each row sums to 1."""
        return self._e_step(self._check_X(X))

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """Log density of the mixture at each sample."""
        return _logsumexp(self._log_weighted_densities(self._check_X(X)))

    def score(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> float:
        """Mean log-likelihood per sample (higher is better); ``y`` is ignored."""
        return float(np.mean(self.score_samples(X)))

    def _n_parameters(self) -> int:
        """Number of free parameters: K - 1 weights, K * d means and the covariances."""
        assert self.means_ is not None
        K, d = self.means_.shape
        covariance_parameters = {
            "full": K * d * (d + 1) // 2,
            "tied": d * (d + 1) // 2,
            "diag": K * d,
            "spherical": K,
        }[self.covariance_type]
        return (K - 1) + K * d + covariance_parameters

    def bic(self, X: np.ndarray) -> float:
        """Bayesian information criterion, ``-2 log L + p log(n)`` (lower is better)."""
        log_likelihood = np.sum(self.score_samples(X))
        return float(-2 * log_likelihood + self._n_parameters() * np.log(len(X)))

    def aic(self, X: np.ndarray) -> float:
        """Akaike information criterion, ``-2 log L + 2 p`` (lower is better)."""
        return float(-2 * np.sum(self.score_samples(X)) + 2 * self._n_parameters())
