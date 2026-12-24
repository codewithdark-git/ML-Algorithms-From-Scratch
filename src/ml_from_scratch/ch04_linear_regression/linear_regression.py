"""Linear Regression (Chapter 4)."""

from __future__ import annotations

import numpy as np

from .base import BaseLinearModel


class LinearRegression(BaseLinearModel):
    """
    Ordinary least-squares linear regression.

    Minimizes the mean squared error with the 1/2 convention,
    ``J(w) = (1 / (2 n)) * ||X w - y||^2``, either by gradient descent
    (:meth:`fit`) or in closed form (:meth:`fit_normal_equation`).

    Parameters
    ----------
    fit_intercept : bool, default=True
        Whether to learn an intercept.
    learning_rate : float, default=0.01
        Step size for gradient descent.
    n_iters : int, default=1000
        Number of iterations (epochs when ``batch_size`` is set).
    batch_size : int, optional
        ``None`` = batch GD, ``1`` = SGD, ``k > 1`` = mini-batch GD.
    tol : float, optional
        Stop early when the cost changes by less than ``tol``.
    lr_schedule : str, default="constant"
        Learning-rate schedule (see ``learning_rate_schedule``).
    verbose : bool, default=False
        Print progress.
    random_state : int, optional
        Seed for mini-batch shuffling.
    n_iterations : int, optional
        Alias for ``n_iters``.

    Attributes
    ----------
    coef_ : ndarray, shape (n_features,)
        Estimated coefficients.
    intercept_ : float
        Intercept (bias) term.
    weights_ : ndarray
        Full weight vector (intercept first if ``fit_intercept=True``).
    cost_history_ : list of float
        Cost after each iteration.
    n_iter_ : int
        Iterations actually run.

    Examples
    --------
    >>> import numpy as np
    >>> X = np.arange(10.0).reshape(-1, 1)
    >>> y = 3 * X.ravel() + 2
    >>> model = LinearRegression().fit_normal_equation(X, y)
    >>> round(model.coef_[0], 6), round(model.intercept_, 6)
    (3.0, 2.0)
    """

    def _compute_gradient(self, X: np.ndarray, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Gradient of the half-MSE cost: X^T (X w - y) / n."""
        errors = X @ weights - y
        return X.T @ errors / X.shape[0]

    def _compute_cost(self, X: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
        """Half mean squared error, (1 / 2n) * sum((X w - y)^2)."""
        errors = X @ weights - y
        return float(np.sum(errors**2) / (2 * X.shape[0]))
