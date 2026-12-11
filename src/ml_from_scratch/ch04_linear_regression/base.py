"""Base classes for linear models."""

import numpy as np
from abc import ABC, abstractmethod
from typing import Optional
from ..ch03_gradient_descent.validation import check_array, check_is_fitted
from ..ch03_gradient_descent.optimization import learning_rate_schedule


class BaseLinearModel(ABC):
    """Base class for linear models."""
    
    def __init__(
        self,
        fit_intercept: bool = True,
        learning_rate: float = 0.01,
        n_iters: int = 1000,
        batch_size: Optional[int] = None,
        verbose: bool = False,
        random_state: Optional[int] = None,
    ):
        self.fit_intercept = fit_intercept
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.batch_size = batch_size
        self.verbose = verbose
        self.random_state = random_state
        
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: Optional[float] = None
        self.weights_: Optional[np.ndarray] = None
        self.cost_history_: Optional[list] = None
    
    def _prepare_data(self, X: np.ndarray) -> np.ndarray:
        """Add intercept column if needed."""
        X = check_array(X, ensure_2d=True)
        if self.fit_intercept:
            X = np.column_stack((np.ones(X.shape[0]), X))
        return X
    
    def _extract_coef_intercept(self, weights: np.ndarray) -> None:
        """Split weights into coef_ and intercept_."""
        if self.fit_intercept:
            self.intercept_ = float(weights[0])
            self.coef_ = weights[1:]
        else:
            self.intercept_ = 0.0
            self.coef_ = weights
    
    @abstractmethod
    def _compute_gradient(self, X: np.ndarray, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Compute gradient. Must be implemented by subclasses."""
        pass
    
    @abstractmethod
    def _compute_cost(self, X: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
        """Compute cost. Must be implemented by subclasses."""
        pass
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaseLinearModel":
        """Fit model using gradient descent."""
        X = check_array(X, ensure_2d=True)
        y = np.asarray(y, dtype=float).ravel()
        
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have same number of samples")
        
        X_prep = self._prepare_data(X)
        n_samples, n_features = X_prep.shape
        
        # Initialize weights
        weights = np.zeros(n_features)
        cost_history = []
        
        # Gradient descent loop
        for iteration in range(self.n_iters):
            # Learning rate schedule support
            current_lr = learning_rate_schedule(
                self.learning_rate, "inverse_time", iteration, self.n_iters
            )
            
            gradient = self._compute_gradient(X_prep, y, weights)
            weights -= current_lr * gradient
            
            cost = self._compute_cost(X_prep, y, weights)
            cost_history.append(cost)
            
            if self.verbose and iteration % 100 == 0:
                print(f"Iteration {iteration}: Cost = {cost:.6f}")
        
        self.weights_ = weights
        self.cost_history_ = cost_history
        self._extract_coef_intercept(weights)
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using the linear model."""
        check_is_fitted(self, ["weights_"])
        X = check_array(X, ensure_2d=True)
        
        if self.fit_intercept:
            X = np.column_stack((np.ones(X.shape[0]), X))
        
        return X @ self.weights_
    
    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """R^2 score."""
        from ..metrics import r2_score
        y_pred = self.predict(X)
        return r2_score(y, y_pred)
    
    def fit_normal_equation(self, X: np.ndarray, y: np.ndarray) -> "BaseLinearModel":
        """
        Fit using closed-form normal equation.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Training data.
        y : array-like, shape (n_samples,)
            Target values.
            
        Returns
        -------
        self : BaseLinearModel
        """
        X = check_array(X, ensure_2d=True)
        y = np.asarray(y, dtype=float).ravel()
        
        X_prep = self._prepare_data(X)
        
        # Solve (X^T X) w = X^T y using numpy's solver (more stable than inverse)
        weights = np.linalg.solve(X_prep.T @ X_prep, X_prep.T @ y)
        
        self.weights_ = weights
        self._extract_coef_intercept(weights)
        
        return self