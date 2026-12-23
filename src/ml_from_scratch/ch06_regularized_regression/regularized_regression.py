"""Regularized linear regression (Chapter 6): Ridge, Lasso and Elastic Net.

The objectives use the same scaling as scikit-learn, so ``alpha`` means the
same thing here and in ``sklearn.linear_model``:

* Ridge:       ``||y - X w||^2 + alpha * ||w||^2``  (sum of squares, no 1/n)
* Lasso:       ``(1 / 2n) * ||y - X w||^2 + alpha * ||w||_1``
* Elastic Net: ``(1 / 2n) * ||y - X w||^2 + alpha * l1_ratio * ||w||_1
  + 0.5 * alpha * (1 - l1_ratio) * ||w||^2``

The intercept is never penalized.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..ch03_gradient_descent.validation import check_array
from .base import BaseLinearModel


def _check_alpha(alpha: float) -> None:
    if alpha < 0:
        raise ValueError(f"alpha must be >= 0, got {alpha}")


def soft_threshold(x: float, threshold: float) -> float:
    """Soft-thresholding operator ``sign(x) * max(|x| - threshold, 0)``."""
    if x > threshold:
        return x - threshold
    if x < -threshold:
        return x + threshold
    return 0.0


class RidgeRegression(BaseLinearModel):
    """
    Ridge regression (L2 regularization).

    Minimizes ``||y - X w||^2 + alpha * ||w||^2`` (intercept not penalized),
    which is the objective of ``sklearn.linear_model.Ridge``.

    :meth:`fit_normal_equation` solves ``(X^T X + alpha * I') w = X^T y``
    exactly. :meth:`fit` runs gradient descent on the same objective divided by
    ``2n`` (which does not move the minimum), i.e. on
    ``(1 / 2n) ||X w - y||^2 + (alpha / 2n) ||w||^2`` with gradient
    ``X^T (X w - y) / n + (alpha / n) * w``. Both paths converge to the same
    weights.

    Parameters
    ----------
    alpha : float, default=1.0
        Regularization strength (>= 0).
    fit_intercept : bool, default=True
        Whether to learn an (unpenalized) intercept.
    learning_rate, n_iters, batch_size, tol, lr_schedule, verbose, random_state, n_iterations
        Gradient-descent settings; see :class:`BaseLinearModel`.

    Attributes
    ----------
    coef_ : ndarray
        Estimated coefficients.
    intercept_ : float
        Intercept term.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        fit_intercept: bool = True,
        learning_rate: float = 0.01,
        n_iters: int = 1000,
        batch_size: Optional[int] = None,
        tol: Optional[float] = None,
        lr_schedule: str = "constant",
        verbose: bool = False,
        random_state: Optional[int] = None,
        n_iterations: Optional[int] = None,
    ):
        super().__init__(
            fit_intercept=fit_intercept,
            learning_rate=learning_rate,
            n_iters=n_iters,
            batch_size=batch_size,
            tol=tol,
            lr_schedule=lr_schedule,
            verbose=verbose,
            random_state=random_state,
            n_iterations=n_iterations,
        )
        self.alpha = alpha
        self._n_total = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeRegression":
        """Fit by gradient descent (see class docstring for the scaling)."""
        # The penalty is scaled by the size of the *whole* training set, so a
        # mini-batch gradient is an unbiased estimate of the full gradient.
        _check_alpha(self.alpha)
        self._n_total = check_array(X, ensure_2d=True).shape[0]
        super().fit(X, y)
        return self

    def _compute_gradient(self, X: np.ndarray, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """X^T (X w - y) / n_batch + (alpha / n_total) * w (intercept excluded)."""
        errors = X @ weights - y
        grad = X.T @ errors / X.shape[0]
        n_total = self._n_total or X.shape[0]
        return grad + (self.alpha / n_total) * weights * self._penalty_mask(weights.shape[0])

    def _compute_cost(self, X: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
        """(1 / 2n) ||X w - y||^2 + (alpha / 2n) ||w||^2 (intercept excluded)."""
        n = X.shape[0]
        errors = X @ weights - y
        w_reg = weights * self._penalty_mask(weights.shape[0])
        return float(np.sum(errors**2) / (2 * n) + self.alpha * np.sum(w_reg**2) / (2 * n))

    def fit_normal_equation(self, X: np.ndarray, y: np.ndarray) -> "RidgeRegression":
        """Closed form: solve ``(X^T X + alpha * I') w = X^T y`` (I' has 0 for the intercept)."""
        _check_alpha(self.alpha)
        X, y = self._validate_fit_data(X, y)
        X_prep = self._prepare_data(X)
        penalty = self.alpha * np.diag(self._penalty_mask(X_prep.shape[1]))
        A = X_prep.T @ X_prep + penalty
        b = X_prep.T @ y
        try:
            weights = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            weights, *_ = np.linalg.lstsq(A, b, rcond=None)

        self.weights_ = weights
        self.cost_history_ = []
        self.n_iter_ = 0
        return self


class _CoordinateDescentModel(BaseLinearModel):
    """Shared coordinate-descent solver for Lasso and Elastic Net.

    Minimizes ``(1 / 2n) ||y - X w||^2 + l1 * ||w||_1 + 0.5 * l2 * ||w||^2``.
    For each coordinate ``j`` with the others fixed the exact minimizer is

        w_j = S(rho_j, l1) / (||x_j||^2 / n + l2),
        rho_j = x_j^T (y - X w + x_j w_j) / n,

    where ``S`` is the soft-thresholding operator. Dividing by the column norm
    ``||x_j||^2 / n`` matters whenever the features are not standardized.

    With an intercept, ``X`` and ``y`` are centred first and the intercept
    follows from the means. Updating it as one more coordinate gives the same
    minimum, but crawls when a feature's mean is large next to its spread (a
    calendar year, say), because such a column is almost a multiple of the
    column of ones.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        fit_intercept: bool = True,
        max_iter: int = 1000,
        tol: float = 1e-4,
        verbose: bool = False,
    ):
        super().__init__(
            fit_intercept=fit_intercept,
            learning_rate=0.0,  # not used by coordinate descent
            n_iters=max_iter,
            verbose=verbose,
        )
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol: float = tol

    def _penalties(self) -> tuple[float, float]:
        raise NotImplementedError

    @staticmethod
    def _soft_threshold(x: float, threshold: float) -> float:
        return soft_threshold(x, threshold)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_CoordinateDescentModel":
        """Fit by cyclic coordinate descent."""
        _check_alpha(self.alpha)
        if self.max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {self.max_iter}")
        X, y = self._validate_fit_data(X, y)
        n_samples, n_features = X.shape
        x_mean, y_mean = np.zeros(n_features), 0.0
        if self.fit_intercept:
            x_mean, y_mean = X.mean(axis=0), float(y.mean())
            constant = np.ptp(X, axis=0) == 0
            X, y = X - x_mean, y - y_mean
            X[:, constant] = 0.0  # exactly, whatever the rounding of the mean
        l1, l2 = self._penalties()
        col_norms = np.sum(X**2, axis=0) / n_samples
        col_rms = np.sqrt(col_norms)
        tol = float(self.tol) * min(1.0, float(np.sqrt(np.mean(y**2))))

        coef = np.zeros(n_features)
        residual = y.copy()  # y - X w, kept up to date after every coordinate step
        cost_history: list[float] = []
        n_iter = 0

        for iteration in range(self.max_iter):
            max_change = 0.0
            for j in range(n_features):
                x_j = X[:, j]
                old = coef[j]
                if col_norms[j] == 0.0:
                    new = 0.0  # a constant column carries no information
                else:
                    rho = x_j @ residual / n_samples + col_norms[j] * old
                    new = soft_threshold(rho, l1) / (col_norms[j] + l2)
                if new != old:
                    residual -= x_j * (new - old)
                    coef[j] = new
                    # Size of the change in the predictions, so units do not matter.
                    max_change = max(max_change, abs(new - old) * float(col_rms[j]))

            penalty = l1 * np.sum(np.abs(coef)) + 0.5 * l2 * np.sum(coef**2)
            cost_history.append(float(np.sum(residual**2) / (2 * n_samples) + penalty))
            n_iter = iteration + 1
            if self.verbose and iteration % 100 == 0:
                print(f"Iteration {iteration}: Cost = {cost_history[-1]:.6f}, "
                      f"max change = {max_change:.6g}")
            if max_change <= tol:
                if self.verbose:
                    print(f"Converged at iteration {iteration}")
                break

        weights = coef
        if self.fit_intercept:
            weights = np.concatenate(([y_mean - x_mean @ coef], coef))
        self.weights_ = weights
        self.cost_history_ = cost_history
        self.n_iter_ = n_iter
        return self

    def _compute_gradient(self, X: np.ndarray, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
        raise NotImplementedError(f"{type(self).__name__} is fitted by coordinate descent")

    def _compute_cost(self, X: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
        l1, l2 = self._penalties()
        errors = X @ weights - y
        w_reg = weights * self._penalty_mask(weights.shape[0])
        mse = np.sum(errors**2) / (2 * X.shape[0])
        return float(mse + l1 * np.sum(np.abs(w_reg)) + 0.5 * l2 * np.sum(w_reg**2))

    def fit_normal_equation(self, X: np.ndarray, y: np.ndarray) -> "_CoordinateDescentModel":
        raise NotImplementedError(
            f"{type(self).__name__} has no closed-form solution; use fit()"
        )


class LassoRegression(_CoordinateDescentModel):
    """
    Lasso regression (L1 regularization) fitted by coordinate descent.

    Minimizes ``(1 / 2n) * ||y - X w||^2 + alpha * ||w||_1`` (the
    ``sklearn.linear_model.Lasso`` objective). Large ``alpha`` sets some
    coefficients exactly to zero.

    Parameters
    ----------
    alpha : float, default=1.0
        Regularization strength.
    fit_intercept : bool, default=True
        Whether to learn an (unpenalized) intercept.
    max_iter : int, default=1000
        Maximum number of full coordinate sweeps.
    tol : float, default=1e-4
        Stop when no coefficient update in a sweep changes the predictions by
        more than ``tol`` (root mean square, in the units of ``y``). If ``y``
        varies by less than 1, ``tol`` is scaled down by its standard deviation.
    verbose : bool, default=False
        Print progress.

    Attributes
    ----------
    coef_ : ndarray
        Estimated coefficients (sparse for large ``alpha``).
    intercept_ : float
        Intercept term.
    n_iter_ : int
        Number of sweeps run.
    """

    def _penalties(self) -> tuple[float, float]:
        return float(self.alpha), 0.0


class ElasticNetRegression(_CoordinateDescentModel):
    """
    Elastic Net regression (L1 + L2) fitted by coordinate descent.

    Minimizes ``(1 / 2n) ||y - X w||^2 + alpha * l1_ratio * ||w||_1
    + 0.5 * alpha * (1 - l1_ratio) * ||w||^2`` (the
    ``sklearn.linear_model.ElasticNet`` objective).

    Parameters
    ----------
    alpha : float, default=1.0
        Overall regularization strength.
    l1_ratio : float, default=0.5
        Mix between the penalties: 0 = pure L2 (ridge-like), 1 = pure L1 (lasso).
    fit_intercept : bool, default=True
        Whether to learn an (unpenalized) intercept.
    max_iter : int, default=1000
        Maximum number of coordinate sweeps.
    tol : float, default=1e-4
        Convergence tolerance; see :class:`LassoRegression`.
    verbose : bool, default=False
        Print progress.

    Attributes
    ----------
    coef_ : ndarray
        Estimated coefficients.
    intercept_ : float
        Intercept term.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        l1_ratio: float = 0.5,
        fit_intercept: bool = True,
        max_iter: int = 1000,
        tol: float = 1e-4,
        verbose: bool = False,
    ):
        super().__init__(
            alpha=alpha, fit_intercept=fit_intercept, max_iter=max_iter, tol=tol, verbose=verbose
        )
        self.l1_ratio = l1_ratio

    def _penalties(self) -> tuple[float, float]:
        if not 0 <= self.l1_ratio <= 1:
            raise ValueError(f"l1_ratio must be between 0 and 1, got {self.l1_ratio}")
        return float(self.alpha * self.l1_ratio), float(self.alpha * (1.0 - self.l1_ratio))
