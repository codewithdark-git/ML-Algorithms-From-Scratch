"""Preprocessing utilities (Chapter 5): imputation, scaling, splitting, polynomial features.

The transformers accept an unused ``y`` in ``fit`` and ``fit_transform`` so that
they can be steps of a pipeline.
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np

from .._estimator import BaseEstimator
from ..ch03_gradient_descent.randomness import check_random_state, get_rng, train_test_split_indices
from ..ch03_gradient_descent.validation import check_array


class SimpleImputer(BaseEstimator):
    """
    Impute missing values using mean, median, or most frequent strategy.
    
    Parameters
    ----------
    strategy : str, default='mean'
        The imputation strategy:
        - 'mean': replace missing values using the mean along each column
        - 'median': replace missing values using the median along each column
        - 'most_frequent': replace missing values using the most frequent value
          (the smallest one if several are tied)

    Attributes
    ----------
    fill_values_ : ndarray, shape (n_features,)
        Value used for each column. A column with no observed value at all is
        filled with 0.
    """
    
    def __init__(self, strategy: str = 'mean'):
        if strategy not in ('mean', 'median', 'most_frequent'):
            raise ValueError(f"Invalid strategy: {strategy}")
        self.strategy = strategy
        self.fill_values_: Optional[np.ndarray] = None
    
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "SimpleImputer":
        """
        Compute imputation values for each column.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Training data.
            
        Returns
        -------
        self : SimpleImputer
        """
        X = check_array(X, ensure_2d=True)
        
        n_features = X.shape[1]
        self.fill_values_ = np.zeros(n_features)
        
        for i in range(n_features):
            col = X[:, i]
            valid = col[~np.isnan(col)]
            
            if len(valid) == 0:
                self.fill_values_[i] = 0.0
            elif self.strategy == 'mean':
                self.fill_values_[i] = np.mean(valid)
            elif self.strategy == 'median':
                self.fill_values_[i] = np.median(valid)
            elif self.strategy == 'most_frequent':
                values, counts = np.unique(valid, return_counts=True)
                self.fill_values_[i] = values[np.argmax(counts)]
        
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Impute missing values in X.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Data to transform.
            
        Returns
        -------
        X_imputed : ndarray
            Imputed data.
        """
        if self.fill_values_ is None:
            raise ValueError("Imputer not fitted. Call fit() first.")
        
        X = check_array(X, ensure_2d=True)
        if X.shape[1] != len(self.fill_values_):
            raise ValueError(
                f"X has {X.shape[1]} features, but imputer was fitted with {len(self.fill_values_)}"
            )
        X_imputed = X.copy()
        
        for i in range(X.shape[1]):
            missing = np.isnan(X_imputed[:, i])
            X_imputed[missing, i] = self.fill_values_[i]
        
        return X_imputed
    
    def fit_transform(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
        """Fit and transform in one step."""
        return self.fit(X).transform(X)


class StandardScaler(BaseEstimator):
    """
    Standardize features by removing mean and scaling to unit variance.
    
    The standard score of a sample x is calculated as:
        z = (x - u) / s
    where u is the mean of the training samples and s is the standard deviation
    (computed with 1/n). A constant feature is centered but not scaled. NaN counts
    as a missing value: ``fit`` ignores it and ``transform`` leaves it in place.

    Parameters
    ----------
    with_mean : bool, default=True
        Subtract the mean.
    with_std : bool, default=True
        Divide by the standard deviation.

    Attributes
    ----------
    mean_, var_, scale_ : ndarray, shape (n_features,)
        Training mean, variance and the divisor used for each feature.
    """
    
    def __init__(self, with_mean: bool = True, with_std: bool = True):
        self.with_mean = with_mean
        self.with_std = with_std
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None
        self.var_: Optional[np.ndarray] = None
    
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "StandardScaler":
        """
        Compute mean and std for scaling.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Training data.
            
        Returns
        -------
        self : StandardScaler
        """
        X = check_array(X, ensure_2d=True)
        
        if self.with_mean:
            self.mean_ = np.nanmean(X, axis=0)
        else:
            self.mean_ = np.zeros(X.shape[1])
        
        if self.with_std:
            self.var_ = np.nanvar(X, axis=0)
            self.scale_ = np.sqrt(self.var_)
            # Avoid division by zero. The variance of a constant column such as 0.1, 0.1, ...
            # can come out as tiny round-off instead of exactly 0, so compare the values.
            self.scale_[np.nanmax(X, axis=0) == np.nanmin(X, axis=0)] = 1.0
            self.scale_[self.scale_ == 0] = 1.0
        else:
            self.var_ = np.ones(X.shape[1])
            self.scale_ = np.ones(X.shape[1])
        
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Scale features using fitted parameters.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Data to transform.
            
        Returns
        -------
        X_scaled : ndarray
            Scaled data.
        """
        if self.mean_ is None or self.scale_ is None:
            raise ValueError("Scaler not fitted. Call fit() first.")
        
        X = check_array(X, ensure_2d=True)
        
        if X.shape[1] != len(self.mean_):
            raise ValueError(
                f"X has {X.shape[1]} features, but scaler was fitted with {len(self.mean_)}"
            )
        
        X_scaled = X - self.mean_
        X_scaled = X_scaled / self.scale_
        
        return X_scaled
    
    def fit_transform(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Fit and transform in one step.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Training data.
            
        Returns
        -------
        X_scaled : ndarray
            Scaled data.
        """
        return self.fit(X).transform(X)
    
    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform scaled data back to original space.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Scaled data.
            
        Returns
        -------
        X_original : ndarray
            Data in original scale.
        """
        if self.mean_ is None or self.scale_ is None:
            raise ValueError("Scaler not fitted. Call fit() first.")
        
        X = check_array(X, ensure_2d=True)
        if X.shape[1] != len(self.mean_):
            raise ValueError(
                f"X has {X.shape[1]} features, but scaler was fitted with {len(self.mean_)}"
            )
        
        X_original = X * self.scale_ + self.mean_
        return X_original


def train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: Optional[Union[int, np.random.Generator]] = None,
    shuffle: bool = True,
    stratify: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split arrays into random train and test subsets.
    
    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
        Features.
    y : array-like, shape (n_samples,)
        Targets.
    test_size : float, default=0.2
        Fraction of test samples, strictly between 0 and 1. The count is
        rounded down (within each class when ``stratify`` is given).
    random_state : int or Generator, optional
        Random seed or generator.
    shuffle : bool, default=True
        Whether to shuffle before splitting.
    stratify : array-like, shape (n_samples,), optional
        If not None, data is split in a stratified fashion, using this as
        the class labels. Default is None.
        
    Returns
    -------
    X_train, X_test, y_train, y_test : tuple of ndarray
        Split data.
    """
    X = check_array(X, ensure_2d=True)
    y = np.asarray(y).ravel()
    
    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y must have same number of samples")
    if not 0 < test_size < 1:
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}")
    
    n_samples = X.shape[0]
    if stratify is not None and not shuffle:
        raise ValueError("A stratified split needs shuffle=True")
    
    if shuffle:
        if stratify is not None:
            # Stratified split
            stratify = np.asarray(stratify).ravel()
            if stratify.shape[0] != n_samples:
                raise ValueError("stratify must have same number of samples as X")
            
            rng = get_rng() if random_state is None else check_random_state(random_state)
            indices = np.arange(n_samples)
            
            # Group indices by class
            unique_classes, class_counts = np.unique(stratify, return_counts=True)
            train_parts = []
            test_parts = []
            
            for cls, count in zip(unique_classes, class_counts):
                cls_indices = indices[stratify == cls]
                rng.shuffle(cls_indices)
                n_test_cls = int(count * test_size)
                test_parts.append(cls_indices[:n_test_cls])
                train_parts.append(cls_indices[n_test_cls:])
            
            train_indices = np.concatenate(train_parts)
            test_indices = np.concatenate(test_parts)
            rng.shuffle(train_indices)
            rng.shuffle(test_indices)
        else:
            train_indices, test_indices = train_test_split_indices(
                n_samples, test_size, random_state
            )
    else:
        n_test = int(n_samples * test_size)
        train_indices = np.arange(n_samples - n_test)
        test_indices = np.arange(n_samples - n_test, n_samples)
    
    if len(test_indices) == 0:
        raise ValueError(f"test_size={test_size} of {n_samples} samples leaves the test set empty")
    
    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]


class PolynomialFeatures(BaseEstimator):
    """
    Generate polynomial and interaction features.
    
    Generate a new feature matrix consisting of all polynomial combinations
    of the features with degree less than or equal to the specified degree.
    Columns are ordered by degree, e.g. ``1, a, b, a^2, a b, b^2``.

    Parameters
    ----------
    degree : int, default=2
        Largest total degree, at least 1.
    interaction_only : bool, default=False
        Keep only products of distinct features (no powers).
    include_bias : bool, default=True
        Add a column of ones first. Leave it out for a model that fits its own
        intercept.
    """
    
    def __init__(
        self,
        degree: int = 2,
        interaction_only: bool = False,
        include_bias: bool = True,
    ):
        self.degree = degree
        self.interaction_only = interaction_only
        self.include_bias = include_bias
        self.n_input_features_: Optional[int] = None
        self.n_output_features_: Optional[int] = None
    
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "PolynomialFeatures":
        """
        Compute number of output features.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Training data.
            
        Returns
        -------
        self : PolynomialFeatures
        """
        if self.degree < 1:
            raise ValueError(f"degree must be >= 1, got {self.degree}")
        X = check_array(X, ensure_2d=True)
        self.n_input_features_ = X.shape[1]
        self.n_output_features_ = self._n_output_features()
        return self
    
    def _n_output_features(self) -> int:
        """Calculate number of output features."""
        from math import comb
        
        assert self.n_input_features_ is not None
        n = self.n_input_features_
        d = self.degree
        
        if self.interaction_only:
            # Sum of combinations: C(n, 1) + C(n, 2) + ... + C(n, min(d, n))
            total = sum(comb(n, k) for k in range(1, min(d, n) + 1))
            if self.include_bias:
                total += 1
            return total
        else:
            # Full polynomial: C(n + d, d) - 1 (excluding bias)
            total = comb(n + d, d) - 1
            if self.include_bias:
                total += 1
            return total
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform data to polynomial features.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Data to transform.
            
        Returns
        -------
        X_poly : ndarray, shape (n_samples, n_output_features)
            Polynomial features.
        """
        if self.n_input_features_ is None:
            raise ValueError("PolynomialFeatures not fitted. Call fit() first.")
        
        X = check_array(X, ensure_2d=True)
        
        if X.shape[1] != self.n_input_features_:
            raise ValueError(
                f"X has {X.shape[1]} features, but PolynomialFeatures "
                f"was fitted with {self.n_input_features_}"
            )
        
        n_samples = X.shape[0]
        features = []
        
        if self.include_bias:
            features.append(np.ones((n_samples, 1)))
        
        if self.interaction_only:
            # Only interaction terms (no powers > 1)
            from itertools import combinations
            for k in range(1, self.degree + 1):
                for combo in combinations(range(self.n_input_features_), k):
                    if k == 1:
                        features.append(X[:, [combo[0]]])
                    else:
                        prod = X[:, combo[0]]
                        for idx in combo[1:]:
                            prod = prod * X[:, idx]
                        features.append(prod.reshape(-1, 1))
        else:
            # Full polynomial including powers
            from itertools import combinations_with_replacement
            for k in range(1, self.degree + 1):
                for combo in combinations_with_replacement(
                    range(self.n_input_features_), k
                ):
                    if k == 1:
                        features.append(X[:, [combo[0]]])
                    else:
                        prod = X[:, combo[0]]
                        for idx in combo[1:]:
                            prod = prod * X[:, idx]
                        features.append(prod.reshape(-1, 1))
        
        return np.hstack(features)
    
    def fit_transform(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
        """Fit and transform."""
        return self.fit(X).transform(X)
