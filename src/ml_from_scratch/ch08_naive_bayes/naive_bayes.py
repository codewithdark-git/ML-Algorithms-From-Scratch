"""Naive Bayes classifiers (Chapter 8): Gaussian, Multinomial and Bernoulli.

All three compute a joint log-likelihood ``log P(y) + sum_j log P(x_j | y)``
and normalize it with the log-sum-exp trick, so probabilities never underflow.
Their conventions follow ``sklearn.naive_bayes``.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .._estimator import BaseEstimator
from ..ch03_gradient_descent.validation import check_features, check_is_fitted, check_labels
from ..metrics import accuracy_score


def _logsumexp(a: np.ndarray, axis: int = 1) -> np.ndarray:
    a_max = np.max(a, axis=axis, keepdims=True)
    return (a_max + np.log(np.sum(np.exp(a - a_max), axis=axis, keepdims=True))).squeeze(axis)


def _smoothing(alpha: float) -> float:
    """``alpha``, but at least 1e-10: a zero count would give ``0 * log(0) = NaN``."""
    if alpha < 0:
        raise ValueError(f"alpha must be >= 0, got {alpha}")
    return max(float(alpha), 1e-10)


class _BaseNB(BaseEstimator):
    """Shared prediction code for the Naive Bayes classifiers."""

    classes_: Optional[np.ndarray]

    def _joint_log_likelihood(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _check_X(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, ["classes_"])
        return check_features(X, getattr(self, "n_features_in_", None))

    def predict_log_proba(self, X: np.ndarray) -> np.ndarray:
        """Log posterior probabilities, shape (n_samples, n_classes)."""
        jll = self._joint_log_likelihood(self._check_X(X))
        return jll - _logsumexp(jll, axis=1)[:, None]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Posterior probabilities, shape (n_samples, n_classes), columns ordered as ``classes_``."""
        return np.exp(self.predict_log_proba(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Most probable class for each sample."""
        jll = self._joint_log_likelihood(self._check_X(X))
        assert self.classes_ is not None
        return self.classes_[np.argmax(jll, axis=1)]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Mean accuracy on (X, y)."""
        return float(accuracy_score(np.asarray(y).ravel(), self.predict(X)))

    @staticmethod
    def _prepare_fit(
        X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        X = check_features(X)
        y = check_labels(y)
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same number of samples")
        sw = np.ones(X.shape[0]) if sample_weight is None else np.asarray(sample_weight, float)
        if sw.shape != y.shape:
            raise ValueError(f"sample_weight must have shape {y.shape}, got {sw.shape}")
        if not np.all(np.isfinite(sw)) or np.any(sw < 0):
            raise ValueError("sample_weight must be finite and >= 0")
        classes = np.unique(y)
        Y = (y[:, None] == classes[None, :]).astype(float) * sw[:, None]  # weighted one-hot
        return X, classes, Y, sw


class GaussianNB(_BaseNB):
    """
    Gaussian Naive Bayes.

    Each feature is modelled, within each class, as an independent normal
    distribution with the class mean ``theta_`` and variance ``var_``.

    Parameters
    ----------
    var_smoothing : float, default=1e-9
        Fraction of the largest feature variance (over the whole training
        set) added to every variance for numerical stability, exactly as in
        scikit-learn: ``epsilon_ = var_smoothing * max(X.var(axis=0))``.

    Attributes
    ----------
    classes_ : ndarray, shape (n_classes,)
    class_prior_ : ndarray, shape (n_classes,)
        Class probabilities (weighted by ``sample_weight`` if given).
    class_count_ : ndarray, shape (n_classes,)
    theta_ : ndarray, shape (n_classes, n_features)
        Per-class feature means.
    var_ : ndarray, shape (n_classes, n_features)
        Per-class feature variances (including ``epsilon_``).
    epsilon_ : float
        Absolute amount added to the variances.
    """

    def __init__(self, var_smoothing: float = 1e-9):
        self.var_smoothing = var_smoothing
        self.classes_ = None
        self.class_prior_: Optional[np.ndarray] = None
        self.class_count_: Optional[np.ndarray] = None
        self.theta_: Optional[np.ndarray] = None
        self.var_: Optional[np.ndarray] = None
        self.epsilon_: float = 0.0

    def fit(
        self, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None
    ) -> "GaussianNB":
        """Estimate per-class means, variances and priors."""
        if self.var_smoothing < 0:
            raise ValueError(f"var_smoothing must be >= 0, got {self.var_smoothing}")
        X, classes, Y, _ = self._prepare_fit(X, y, sample_weight)
        self.classes_ = classes
        self.n_features_in_ = X.shape[1]

        counts = Y.sum(axis=0)  # (n_classes,)
        if np.any(counts == 0):
            raise ValueError(
                f"the rows of class {classes[counts == 0][0]} all have weight 0, "
                "so its mean and variance are undefined"
            )
        self.class_count_ = counts
        self.class_prior_ = counts / counts.sum()
        self.theta_ = (Y.T @ X) / counts[:, None]
        # Two-pass (centred) variance: avoids the cancellation of E[x^2] - E[x]^2.
        self.var_ = np.vstack(
            [(Y[:, k] @ (X - self.theta_[k]) ** 2) / counts[k] for k in range(len(classes))]
        )

        self.epsilon_ = float(self.var_smoothing * np.max(np.var(X, axis=0)))
        self.var_ = self.var_ + self.epsilon_
        return self

    def _joint_log_likelihood(self, X: np.ndarray) -> np.ndarray:
        assert self.theta_ is not None and self.var_ is not None
        assert self.class_prior_ is not None
        # log N(x | mu, var) summed over features, for every class at once
        log_norm = -0.5 * np.sum(np.log(2.0 * np.pi * self.var_), axis=1)  # (n_classes,)
        sq = ((X[:, None, :] - self.theta_[None, :, :]) ** 2) / self.var_[None, :, :]
        return np.log(self.class_prior_) + log_norm - 0.5 * sq.sum(axis=2)


class MultinomialNB(_BaseNB):
    """
    Multinomial Naive Bayes for count features (e.g. word counts).

    Parameters
    ----------
    alpha : float, default=1.0
        Additive (Laplace/Lidstone) smoothing; values below 1e-10 count as 1e-10.
    fit_prior : bool, default=True
        Learn class priors; if False use a uniform prior.

    Attributes
    ----------
    classes_ : ndarray
    class_count_ : ndarray, shape (n_classes,)
    class_log_prior_ : ndarray, shape (n_classes,)
    feature_count_ : ndarray, shape (n_classes, n_features)
    feature_log_prob_ : ndarray, shape (n_classes, n_features)
        ``log P(feature j | class)``.
    """

    def __init__(self, alpha: float = 1.0, fit_prior: bool = True):
        self.alpha = alpha
        self.fit_prior = fit_prior
        self.classes_ = None
        self.class_log_prior_: Optional[np.ndarray] = None
        self.feature_log_prob_: Optional[np.ndarray] = None
        self.class_count_: Optional[np.ndarray] = None
        self.feature_count_: Optional[np.ndarray] = None

    def fit(
        self, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None
    ) -> "MultinomialNB":
        """Count features per class and compute smoothed log probabilities."""
        X, classes, Y, _ = self._prepare_fit(X, y, sample_weight)
        if np.any(X < 0):
            raise ValueError("MultinomialNB requires non-negative feature values")
        self.classes_ = classes
        self.n_features_in_ = X.shape[1]

        self.class_count_ = Y.sum(axis=0)
        self.feature_count_ = Y.T @ X
        if self.fit_prior:
            self.class_log_prior_ = np.log(self.class_count_ / self.class_count_.sum())
        else:
            self.class_log_prior_ = np.full(len(classes), -np.log(len(classes)))

        alpha = _smoothing(self.alpha)
        smoothed_fc = self.feature_count_ + alpha
        self.feature_log_prob_ = np.log(smoothed_fc) - np.log(
            smoothed_fc.sum(axis=1, keepdims=True)
        )
        return self

    def _joint_log_likelihood(self, X: np.ndarray) -> np.ndarray:
        assert self.feature_log_prob_ is not None and self.class_log_prior_ is not None
        return X @ self.feature_log_prob_.T + self.class_log_prior_


class BernoulliNB(_BaseNB):
    """
    Bernoulli Naive Bayes for binary (present/absent) features.

    Parameters
    ----------
    alpha : float, default=1.0
        Additive smoothing; values below 1e-10 count as 1e-10.
    fit_prior : bool, default=True
        Learn class priors; if False use a uniform prior.
    binarize : float or None, default=0.0
        Threshold: values ``> binarize`` become 1, others 0. ``None`` means the
        input is already binary. Binarization is applied exactly once, in
        ``fit`` and in every prediction method.

    Attributes
    ----------
    classes_ : ndarray
    class_count_ : ndarray, shape (n_classes,)
    class_log_prior_ : ndarray, shape (n_classes,)
    feature_count_ : ndarray, shape (n_classes, n_features)
    feature_log_prob_ : ndarray, shape (n_classes, n_features)
        ``log P(x_j = 1 | class)``.
    """

    def __init__(self, alpha: float = 1.0, fit_prior: bool = True, binarize: Optional[float] = 0.0):
        self.alpha = alpha
        self.fit_prior = fit_prior
        self.binarize = binarize
        self.classes_ = None
        self.class_log_prior_: Optional[np.ndarray] = None
        self.feature_log_prob_: Optional[np.ndarray] = None
        self.class_count_: Optional[np.ndarray] = None
        self.feature_count_: Optional[np.ndarray] = None

    def _binarize_X(self, X: np.ndarray) -> np.ndarray:
        if self.binarize is None:
            return X
        return (X > self.binarize).astype(float)

    def fit(
        self, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None
    ) -> "BernoulliNB":
        """Estimate smoothed per-class feature probabilities."""
        X, classes, Y, _ = self._prepare_fit(X, y, sample_weight)
        X = self._binarize_X(X)
        self.classes_ = classes
        self.n_features_in_ = X.shape[1]

        self.class_count_ = Y.sum(axis=0)
        self.feature_count_ = Y.T @ X
        if self.fit_prior:
            self.class_log_prior_ = np.log(self.class_count_ / self.class_count_.sum())
        else:
            self.class_log_prior_ = np.full(len(classes), -np.log(len(classes)))

        alpha = _smoothing(self.alpha)
        smoothed_fc = self.feature_count_ + alpha
        smoothed_cc = self.class_count_[:, None] + 2.0 * alpha
        self.feature_log_prob_ = np.log(smoothed_fc) - np.log(smoothed_cc)
        return self

    def _joint_log_likelihood(self, X: np.ndarray) -> np.ndarray:
        """sum_j [x_j log p_j + (1 - x_j) log(1 - p_j)] + log prior; X binarized here only."""
        assert self.feature_log_prob_ is not None and self.class_log_prior_ is not None
        X = self._binarize_X(X)
        log_p = self.feature_log_prob_
        log_1mp = np.log1p(-np.exp(log_p))
        return X @ (log_p - log_1mp).T + log_1mp.sum(axis=1) + self.class_log_prior_
