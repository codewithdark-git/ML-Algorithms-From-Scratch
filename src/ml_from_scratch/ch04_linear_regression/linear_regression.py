"""Linear Regression implementation."""

import numpy as np
from typing import Optional
from .base import BaseLinearModel


class LinearRegression(BaseLinearModel):
    """
    Linear Regression using gradient descent or normal equation.
    
    Parameters
    ----------
    fit_intercept : bool, default=True
        Whether to calculate intercept.
    learning_rate : float, default=0.01
        Step size for gradient descent.
    n_iters : int, default=1000
        Number of iterations for gradient descent.
    batch_size : int, optional
        Batch size. None = batch GD, 1 = SGD, >1 = mini-batch.
    verbose : bool, default=False
        Print progress.
    random_state : int, optional
        Random seed.
        
    Attributes
    ----------
    coef_ : ndarray, shape (n_features,)
        Estimated coefficients.
    intercept_ : float
        Intercept (bias) term.
    weights_ : ndarray
        Full weight vector (includes intercept if fit_intercept=True).
    cost_history_ : list
        Cost at each iteration.
    """
    
    def __init__(
        self,
        fit_intercept: bool = True,
        learning_rate: float = 0.01,
        n_iters: int = 1000,
        batch_size: Optional[int] = None,
        verbose: bool = False,
        random_state: Optional[int] = None,
    ):
        super().__init__(
            fit_intercept=fit_intercept,
            learning_rate=learning_rate,
            n_iters=n_iters,
            batch_size=batch_size,
            verbose=verbose,
            random_state=random_state,
        )
    
    def _compute_gradient(
        self, X: np.ndarray, y: np.ndarray, weights: np.ndarray
    ) -> np.ndarray:
        """Compute gradient of MSE cost function."""
        n_samples = X.shape[0]
        predictions = X @ weights
        errors = predictions - y
        gradient = X.T @ errors / n_samples
        return gradient
    
    def _compute_cost(
        self, X: np.ndarray, y: np.ndarray, weights: np.ndarray
    ) -> float:
        """Compute MSE cost (with 1/2 factor)."""
        n_samples = X.shape[0]
        predictions = X @ weights
        errors = predictions - y
        return np.sum(errors ** 2) / (2 * n_samples)
    
    def get_params(self, deep: bool = True) -> dict:
        """Get parameters for sklearn compatibility."""
        return {
            "fit_intercept": self.fit_intercept,
            "learning_rate": self.learning_rate,
            "n_iters": self.n_iters,
            "batch_size": self.batch_size,
            "verbose": self.verbose,
            "random_state": self.random_state,
        }
    
    def set_params(self, **params) -> "LinearRegression":
        """Set parameters for sklearn compatibility."""
        for key, value in params.items():
            setattr(self, key, value)
        return self