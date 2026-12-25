"""Input validation utilities."""

import numpy as np
from typing import Optional


def check_array(
    array: np.ndarray,
    ensure_2d: bool = True,
    dtype: type = float,
    copy: bool = False,
) -> np.ndarray:
    """
    Validate and convert input to numpy array.
    
    Parameters
    ----------
    array : array-like
        Input array.
    ensure_2d : bool, default=True
        Ensure output is 2D.
    dtype : type, default=float
        Desired dtype.
    copy : bool, default=False
        Whether to force a copy.
        
    Returns
    -------
    validated : ndarray
        Validated array.
    """
    arr: np.ndarray = np.asarray(array, dtype=dtype)
    
    if arr.ndim == 0:
        arr = arr.reshape(1, 1)
    elif arr.ndim == 1 and ensure_2d:
        arr = arr.reshape(-1, 1)
    elif arr.ndim > 2:
        raise ValueError(f"Array must be 1D or 2D, got {arr.ndim}D")
    
    if copy:
        arr = arr.copy()
    
    return arr


def check_features(X: np.ndarray, n_features: Optional[int] = None) -> np.ndarray:
    """
    Validate a feature matrix that a model is about to learn from or predict on.

    A NaN would otherwise pass through many models without an error: every
    comparison with NaN is False, so a classifier just returns one class.

    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
        Features.
    n_features : int, optional
        Number of columns seen in ``fit``; checked if given.

    Returns
    -------
    X : ndarray of float, shape (n_samples, n_features)

    Raises
    ------
    ValueError
        If ``X`` is empty, holds NaN or infinite values, or has the wrong
        number of columns.
    """
    X = check_array(X, ensure_2d=True)
    if X.shape[0] == 0:
        raise ValueError("X is empty")
    if n_features is not None and X.shape[1] != n_features:
        raise ValueError(f"X has {X.shape[1]} features, but the model expects {n_features}")
    if not np.isfinite(X).all():
        raise ValueError(
            "X contains NaN or infinite values; impute missing values first (see SimpleImputer)"
        )
    return X


def check_targets(y: np.ndarray) -> np.ndarray:
    """Numeric targets as a float array of the same shape; NaN and infinity raise ValueError."""
    y = np.asarray(y, dtype=float)
    if not np.isfinite(y).all():
        raise ValueError("y contains NaN or infinite values")
    return y


def check_labels(y: np.ndarray) -> np.ndarray:
    """Class labels of any type as a 1-D array; a NaN label raises ValueError.

    NaN equals nothing, not even itself, so it would become a class with no members.
    """
    y = np.asarray(y).ravel()
    if y.dtype.kind == "f" and np.isnan(y).any():
        raise ValueError("y contains NaN labels")
    return y


def validate_data(
    X: np.ndarray,
    y: Optional[np.ndarray] = None,
    ensure_2d: bool = True,
    dtype: type = float,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Validate X and optionally y.
    
    Parameters
    ----------
    X : array-like
        Features.
    y : array-like, optional
        Targets.
    ensure_2d : bool, default=True
        Ensure X is 2D.
    dtype : type, default=float
        Desired dtype.
        
    Returns
    -------
    X_validated, y_validated : tuple
        Validated arrays.
    """
    X = check_array(X, ensure_2d=ensure_2d, dtype=dtype)
    
    if y is not None:
        y = np.asarray(y, dtype=dtype).ravel()
        if X.shape[0] != y.shape[0]:
            raise ValueError(
                f"X and y have different number of samples: "
                f"{X.shape[0]} vs {y.shape[0]}"
            )
    
    return X, y


def check_is_fitted(estimator, attributes: list[str]) -> None:
    """
    Check if estimator is fitted by verifying attributes exist.
    
    Parameters
    ----------
    estimator : object
        Estimator to check. An attribute counts as fitted when it exists and
        is not ``None``.
    attributes : list of str
        Attributes that should exist after fitting.
        
    Raises
    ------
    ValueError
        If estimator is not fitted.
    """
    # Estimators in this package initialise fitted attributes to ``None`` in
    # ``__init__``, so an attribute that exists but is ``None`` means "not fitted".
    if not all(getattr(estimator, attr, None) is not None for attr in attributes):
        raise ValueError(
            f"This {type(estimator).__name__} instance is not fitted yet. "
            f"Call 'fit' with appropriate arguments before using this estimator."
        )


def check_consistent_length(*arrays: np.ndarray) -> None:
    """
    Check that all arrays have consistent first dimension.
    
    Parameters
    ----------
    *arrays : array-like
        Arrays to check.
        
    Raises
    ------
    ValueError
        If lengths are inconsistent.
    """
    lengths = [np.asarray(arr).shape[0] for arr in arrays]
    if len(set(lengths)) > 1:
        raise ValueError(f"Inconsistent lengths: {lengths}")
