"""Logistic Regression (Chapter 7)."""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..ch03_gradient_descent.validation import check_is_fitted, check_labels
from ..metrics import accuracy_score
from .base import BaseLinearModel


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function ``1 / (1 + exp(-z))``."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def log_loss(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-15) -> float:
    """Mean binary cross-entropy for labels in {0, 1}."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), eps, 1 - eps)
    return float(-np.mean(y_true * np.log(y_prob) + (1 - y_true) * np.log(1 - y_prob)))


class LogisticRegression(BaseLinearModel):
    """
    Binary logistic regression trained by gradient descent.

    The model is ``P(y = classes_[1] | x) = sigmoid(x @ coef_ + intercept_)``.
    Training minimizes the mean cross-entropy plus an optional L2 penalty with
    the scikit-learn meaning of ``C``::

        J(w) = mean(log_loss) + (1 / (2 * C * n)) * ||w||^2

    which has the same minimizer as sklearn's ``C * sum(log_loss) + 0.5 * ||w||^2``.
    Larger ``C`` means weaker regularization; ``penalty=None`` (or ``"none"``)
    switches it off. The intercept is never penalized.

    Parameters
    ----------
    fit_intercept : bool, default=True
        Whether to learn an intercept.
    learning_rate : float, default=0.01
        Gradient-descent step size.
    n_iters : int, default=1000
        Number of iterations (epochs when ``batch_size`` is set).
    batch_size : int, optional
        ``None`` = batch GD, ``1`` = SGD, ``k > 1`` = mini-batch.
    C : float, default=1.0
        Inverse regularization strength (as in scikit-learn). Must be > 0.
    penalty : {"l2", None, "none"}, default="l2"
        Regularization type.
    tol : float, optional
        Stop early when the cost changes by less than ``tol``.
    lr_schedule : str, default="constant"
        Learning-rate schedule.
    verbose : bool, default=False
        Print progress.
    random_state : int, optional
        Seed for mini-batch shuffling.
    n_iterations : int, optional
        Alias for ``n_iters`` (the spelling used in Chapter 15).

    Attributes
    ----------
    coef_ : ndarray, shape (n_features,)
        Estimated coefficients. Assigning new values on a fitted model changes
        its predictions.
    intercept_ : float
        Intercept term; it can be assigned in the same way.
    classes_ : ndarray, shape (2,)
        The two class labels; ``classes_[1]`` is the positive class.
    cost_history_ : list of float
        Cost after each iteration.
    """

    def __init__(
        self,
        fit_intercept: bool = True,
        learning_rate: float = 0.01,
        n_iters: int = 1000,
        batch_size: Optional[int] = None,
        C: float = 1.0,
        penalty: Optional[str] = "l2",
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
        self.C = C
        self.penalty = penalty
        self.classes_: Optional[np.ndarray] = None
        self._n_total = 0

    def _l2_strength(self) -> float:
        """Coefficient ``lam`` of ``(lam / 2) * ||w||^2`` in the mean-loss objective."""
        if self.penalty in (None, "none"):
            return 0.0
        if self.penalty != "l2":
            raise ValueError(f"penalty must be 'l2' or None, got {self.penalty!r}")
        if self.C <= 0:
            raise ValueError(f"C must be > 0, got {self.C}")
        n_total = self._n_total or 1
        return 1.0 / (self.C * n_total)

    def _compute_gradient(self, X: np.ndarray, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """X^T (sigmoid(X w) - y) / n + lam * w (intercept excluded)."""
        errors = sigmoid(X @ weights) - y
        grad = X.T @ errors / X.shape[0]
        return grad + self._l2_strength() * weights * self._penalty_mask(weights.shape[0])

    def _compute_cost(self, X: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
        """Mean cross-entropy + (lam / 2) ||w||^2 (intercept excluded)."""
        loss = log_loss(y, sigmoid(X @ weights))
        w_reg = weights * self._penalty_mask(weights.shape[0])
        return loss + 0.5 * self._l2_strength() * float(np.sum(w_reg**2))

    def _validate_targets(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y).ravel()
        if self.classes_ is None:
            raise ValueError("classes_ must be set before converting targets")
        return (y == self.classes_[1]).astype(float)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegression":
        """Fit the model to binary labels ``y`` (any two distinct values)."""
        y = check_labels(y)
        classes = np.unique(y)
        if len(classes) != 2:
            raise ValueError(
                f"LogisticRegression supports binary classification only; got {len(classes)} "
                "classes. Use one-vs-rest or a softmax model for more classes."
            )
        self.classes_ = classes
        self._n_total = y.shape[0]
        super().fit(X, y)
        return self

    def fit_normal_equation(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegression":
        raise NotImplementedError("Logistic regression has no closed-form solution; use fit()")

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Log-odds ``X @ coef_ + intercept_`` of the positive class."""
        return self._linear_output(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Class probabilities, shape (n_samples, 2), columns ordered as ``classes_``."""
        p = sigmoid(self.decision_function(X))
        return np.column_stack((1 - p, p))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict labels: ``classes_[1]`` where P(positive) >= 0.5, else ``classes_[0]``."""
        check_is_fitted(self, ["weights_", "classes_"])
        assert self.classes_ is not None
        return np.where(self.decision_function(X) >= 0, self.classes_[1], self.classes_[0])

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Mean accuracy on (X, y)."""
        return float(accuracy_score(np.asarray(y).ravel(), self.predict(X)))
