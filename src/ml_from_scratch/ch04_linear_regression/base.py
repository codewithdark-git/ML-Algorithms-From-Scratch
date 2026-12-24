"""Base class for linear models trained by gradient descent (Chapters 4-7).

Subclasses supply the cost function and its gradient; this class supplies the
training loop, the closed-form solver and prediction.
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np

from .._estimator import BaseEstimator
from ..ch03_gradient_descent.optimization import learning_rate_schedule
from ..ch03_gradient_descent.validation import check_array, check_features, check_is_fitted, check_targets


class BaseLinearModel(BaseEstimator, ABC):
    """
    Base class for linear models.

    Parameters
    ----------
    fit_intercept : bool, default=True
        Whether to learn an intercept (bias) term. The intercept is never
        regularized.
    learning_rate : float, default=0.01
        Step size for gradient descent.
    n_iters : int, default=1000
        Number of gradient-descent iterations. With mini-batches
        (``batch_size`` set) one iteration is one pass (epoch) over the data.
    batch_size : int, optional
        ``None`` (or a value >= n_samples) uses the full batch at every step,
        ``1`` is stochastic gradient descent and any other value is
        mini-batch gradient descent. Mini-batches are drawn from a shuffled
        order generated with ``np.random.default_rng(random_state)``.
    tol : float, optional
        Early stopping: training stops when the full-data cost changes by less
        than ``tol`` between two iterations. ``None`` (default) always runs
        ``n_iters`` iterations.
    lr_schedule : str, default="constant"
        Learning-rate schedule passed to
        :func:`~ml_from_scratch.ch03_gradient_descent.optimization.learning_rate_schedule`
        ("constant", "step", "exponential", "inverse_time" or "cosine").
    verbose : bool, default=False
        Print the cost every 100 iterations.
    random_state : int, optional
        Seed for mini-batch shuffling.
    n_iterations : int, optional
        Alias for ``n_iters`` (used in Chapter 15). If given it overrides
        ``n_iters``.

    Attributes
    ----------
    weights_ : ndarray
        Full weight vector (intercept first when ``fit_intercept=True``).
    coef_ : ndarray, shape (n_features,)
        Feature weights, a view into ``weights_``: changing or assigning them
        on a fitted model changes its predictions.
    intercept_ : float
        Intercept term (0.0 when ``fit_intercept=False``). Assigning it changes
        the predictions too.
    cost_history_ : list of float
        Full-data cost after every iteration.
    n_iter_ : int
        Number of iterations actually run.
    """

    def __init__(
        self,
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
        self.fit_intercept = fit_intercept
        self.learning_rate = learning_rate
        self.n_iters = n_iters if n_iterations is None else n_iterations
        self.batch_size = batch_size
        self.tol = tol
        self.lr_schedule = lr_schedule
        self.verbose = verbose
        self.random_state = random_state

        self.weights_: Optional[np.ndarray] = None
        self.cost_history_: Optional[list[float]] = None
        self.n_iter_: int = 0

    # ``n_iterations`` is an alias of ``n_iters`` so that both spellings work.
    @property
    def n_iterations(self) -> int:
        return self.n_iters

    @n_iterations.setter
    def n_iterations(self, value: int) -> None:
        self.n_iters = value

    @classmethod
    def _param_names(cls) -> list[str]:
        # The alias is not reported by get_params, so clones are not ambiguous.
        return [p for p in super()._param_names() if p != "n_iterations"]

    def set_params(self, **params: Any) -> "BaseLinearModel":
        """Set hyperparameters; ``n_iterations`` is accepted for ``n_iters`` where it exists.

        Changing ``fit_intercept`` discards the fitted weights, because it changes
        what their first entry means. Call ``fit`` again afterwards.
        """
        if "n_iterations" in params and "n_iters" in self._param_names():
            params["n_iters"] = params.pop("n_iterations")
        had_intercept = self.fit_intercept
        super().set_params(**params)
        if bool(self.fit_intercept) != bool(had_intercept):
            self.weights_ = None
        return self

    def _prepare_data(self, X: np.ndarray) -> np.ndarray:
        """Validate X and add a column of ones when fitting an intercept."""
        X = check_array(X, ensure_2d=True)
        if self.fit_intercept:
            X = np.column_stack((np.ones(X.shape[0]), X))
        return X

    # ``coef_`` and ``intercept_`` read and write ``weights_``, the vector that
    # ``predict`` uses, so the three can never disagree. Both are None before ``fit``.
    @property
    def coef_(self) -> Optional[np.ndarray]:
        return None if self.weights_ is None else self.weights_[int(self.fit_intercept) :]

    @coef_.setter
    def coef_(self, value: np.ndarray) -> None:
        check_is_fitted(self, ["weights_"])
        assert self.weights_ is not None
        value = np.asarray(value, dtype=float)
        expected = (len(self.weights_) - int(self.fit_intercept),)
        if value.shape != expected:
            raise ValueError(f"coef_ must have shape {expected}, got {value.shape}")
        self.weights_[int(self.fit_intercept) :] = value

    @property
    def intercept_(self) -> Optional[float]:
        if self.weights_ is None:
            return None
        return float(self.weights_[0]) if self.fit_intercept else 0.0

    @intercept_.setter
    def intercept_(self, value: float) -> None:
        check_is_fitted(self, ["weights_"])
        assert self.weights_ is not None
        if not self.fit_intercept:
            raise ValueError("The model has no intercept: it was created with fit_intercept=False")
        self.weights_[0] = float(value)

    def _penalty_mask(self, n_weights: int) -> np.ndarray:
        """1.0 for weights that are regularized, 0.0 for the intercept."""
        mask = np.ones(n_weights)
        if self.fit_intercept:
            mask[0] = 0.0
        return mask

    @abstractmethod
    def _compute_gradient(self, X: np.ndarray, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Gradient of the cost with respect to ``weights`` (averaged over rows of X)."""

    @abstractmethod
    def _compute_cost(self, X: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
        """Cost on (X, y); X already contains the intercept column."""

    def _validate_targets(self, y: np.ndarray) -> np.ndarray:
        return check_targets(y).ravel()

    def _validate_fit_data(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X = check_features(X)
        y = self._validate_targets(y)
        if X.shape[0] != y.shape[0]:
            raise ValueError(
                f"X and y must have the same number of samples: {X.shape[0]} vs {y.shape[0]}"
            )
        return X, y

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaseLinearModel":
        """Fit the model with (batch, mini-batch or stochastic) gradient descent."""
        X, y = self._validate_fit_data(X, y)
        if self.n_iters < 1:
            raise ValueError(f"n_iters must be >= 1, got {self.n_iters}")

        X_prep = self._prepare_data(X)
        n_samples, n_weights = X_prep.shape
        rng = np.random.default_rng(self.random_state)

        batch_size = self.batch_size
        if batch_size is not None and batch_size < 1:
            raise ValueError(f"batch_size must be >= 1 or None, got {batch_size}")
        full_batch = batch_size is None or batch_size >= n_samples

        weights = np.zeros(n_weights)
        cost_history: list[float] = []
        prev_cost = np.inf
        n_iter = 0

        for iteration in range(self.n_iters):
            lr = learning_rate_schedule(
                self.learning_rate, self.lr_schedule, iteration, self.n_iters  # type: ignore[arg-type]
            )
            if full_batch:
                weights -= lr * self._compute_gradient(X_prep, y, weights)
            else:
                assert batch_size is not None
                order = rng.permutation(n_samples)
                for start in range(0, n_samples, batch_size):
                    idx = order[start : start + batch_size]
                    weights -= lr * self._compute_gradient(X_prep[idx], y[idx], weights)

            cost = float(self._compute_cost(X_prep, y, weights))
            cost_history.append(cost)
            n_iter = iteration + 1

            if not np.isfinite(cost):
                warnings.warn(
                    f"{type(self).__name__}: cost diverged at iteration {iteration}; "
                    "try a smaller learning_rate or scale the features.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                break
            if self.verbose and iteration % 100 == 0:
                print(f"Iteration {iteration}: Cost = {cost:.6f}")
            if self.tol is not None and abs(prev_cost - cost) < self.tol:
                if self.verbose:
                    print(f"Converged at iteration {iteration}")
                break
            prev_cost = cost

        self.weights_ = weights
        self.cost_history_ = cost_history
        self.n_iter_ = n_iter
        return self

    def _linear_output(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, ["weights_"])
        assert self.weights_ is not None
        X = check_features(X, self.weights_.shape[0] - int(self.fit_intercept))
        return self._prepare_data(X) @ self.weights_

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict with the linear model: ``X @ coef_ + intercept_``."""
        return self._linear_output(X)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Coefficient of determination R^2 of the prediction."""
        from ..metrics import r2_score

        return float(r2_score(y, self.predict(X)))

    def fit_normal_equation(self, X: np.ndarray, y: np.ndarray) -> "BaseLinearModel":
        """
        Fit with the closed-form least-squares solution.

        Solves ``min ||X w - y||^2`` with :func:`numpy.linalg.lstsq`, which is
        equivalent to the normal equation ``(X^T X) w = X^T y`` but also works
        when ``X^T X`` is singular (it then returns the minimum-norm solution).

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
        X, y = self._validate_fit_data(X, y)
        X_prep = self._prepare_data(X)
        weights, *_ = np.linalg.lstsq(X_prep, y, rcond=None)

        self.weights_ = weights
        self.cost_history_ = []
        self.n_iter_ = 0
        return self
