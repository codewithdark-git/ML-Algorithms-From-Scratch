"""Pipelines and cross-validation (Chapter 15)."""

from __future__ import annotations

import inspect
import warnings
from typing import Any, Callable, Iterator, Optional, Union

import numpy as np

from .._estimator import BaseEstimator, clone
from ..ch03_gradient_descent.validation import check_array, check_is_fitted

Step = tuple[str, Any]


def _fit_transformer(transformer: Any, X: np.ndarray, y: Optional[np.ndarray]) -> Any:
    """Fit a transformer, passing ``y`` only if its ``fit`` has a parameter of that name."""
    if "y" in inspect.signature(transformer.fit).parameters:
        return transformer.fit(X, y)
    return transformer.fit(X)


class _NamedSteps(BaseEstimator):
    """Parameter access shared by :class:`Pipeline` and :class:`FeatureUnion`."""

    _steps_name: str  # name of the attribute that holds the (name, estimator) pairs

    def _step_list(self) -> list[Step]:
        return getattr(self, self._steps_name)

    def _check_names(self) -> None:
        steps = self._step_list()
        if not steps:
            raise ValueError(f"{type(self).__name__} requires at least one step")
        names = [name for name, _ in steps]
        if len(set(names)) != len(names):
            raise ValueError("Step names must be unique")
        if any("__" in name for name in names):
            raise ValueError("Step names must not contain a double underscore")

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Parameters of this object; ``deep`` adds ``step`` and ``step__param`` entries."""
        params = super().get_params(deep=False)
        if deep:
            for name, step in self._step_list():
                params[name] = step
                if hasattr(step, "get_params"):
                    for key, value in step.get_params(deep=True).items():
                        params[f"{name}__{key}"] = value
        return params

    def set_params(self, **params: Any) -> "_NamedSteps":
        """Set ``step__param=value``, or replace a whole step with ``step=estimator``."""
        for key, value in params.items():
            name, _, sub_key = key.partition("__")
            if key == self._steps_name:
                setattr(self, key, value)
                continue
            steps = self._step_list()
            names = [step_name for step_name, _ in steps]
            if name not in names:
                raise ValueError(f"Invalid parameter {key!r}. Steps: {names}")
            position = names.index(name)
            if sub_key:
                steps[position][1].set_params(**{sub_key: value})
            else:
                steps[position] = (name, value)
        return self


class Pipeline(_NamedSteps):
    """
    Chain of transformers followed by a final estimator.

    ``fit`` learns every transformer from the training data only, so a
    pipeline inside :func:`cross_val_score` cannot leak statistics of the test
    fold. The given step objects are fitted in place.

    Parameters
    ----------
    steps : list of (name, estimator) tuples
        All steps but the last need ``fit`` and ``transform``. The last one
        needs ``fit`` and either ``predict`` or ``transform``.

    Examples
    --------
    >>> from ml_from_scratch import LogisticRegression, StandardScaler
    >>> X, y = np.array([[0.0], [1.0], [2.0], [3.0]]), np.array([0, 0, 1, 1])
    >>> pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression())])
    >>> pipe.fit(X, y).predict(X).tolist()
    [0, 0, 1, 1]
    """

    _steps_name = "steps"

    def __init__(self, steps: list[Step]):
        self.steps = steps
        self._fitted_steps: Optional[list[Step]] = None

    @property
    def named_steps(self) -> dict[str, Any]:
        """The steps as a dict, name -> estimator."""
        return dict(self.steps)

    def _validate_steps(self) -> None:
        """Check the step names and that each step has the methods it needs."""
        self._check_names()
        for name, estimator in self.steps[:-1]:
            if not hasattr(estimator, "fit") or not hasattr(estimator, "transform"):
                raise TypeError(f"Step '{name}' (not last) must implement fit and transform")
        name, final = self.steps[-1]
        if not hasattr(final, "fit") or not (
            hasattr(final, "predict") or hasattr(final, "transform")
        ):
            raise TypeError(f"Last step '{name}' must implement fit and predict (or transform)")

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None, **fit_params: Any) -> "Pipeline":
        """Fit the transformers in order, then the final step (which gets ``fit_params``)."""
        self._validate_steps()
        X = check_array(X, ensure_2d=True)
        for _, transformer in self.steps[:-1]:
            _fit_transformer(transformer, X, y)
            X = transformer.transform(X)

        final = self.steps[-1][1]
        if y is None or not hasattr(final, "predict"):
            _fit_transformer(final, X, y)
        else:
            final.fit(X, y, **fit_params)
        self._fitted_steps = list(self.steps)
        return self

    def _final_step(self) -> Any:
        check_is_fitted(self, ["_fitted_steps"])
        assert self._fitted_steps is not None
        return self._fitted_steps[-1][1]

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Apply the transformers to ``X``.

        If the last step is a predictor, this returns the features that it
        receives; if it is a transformer, it is applied too.
        """
        final = self._final_step()
        assert self._fitted_steps is not None
        X = check_array(X, ensure_2d=True)
        for _, transformer in self._fitted_steps[:-1]:
            X = transformer.transform(X)
        return X if hasattr(final, "predict") else final.transform(X)

    def fit_transform(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
        """Fit, then return ``transform(X)``."""
        return self.fit(X, y).transform(X)

    def _final_method(self, name: str) -> Callable[..., Any]:
        final = self._final_step()
        if not hasattr(final, name):
            raise AttributeError(f"The last step ({type(final).__name__}) has no {name} method")
        return getattr(final, name)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predictions of the final step on the transformed data."""
        return self._final_method("predict")(self.transform(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Class probabilities, if the final step supports them."""
        return self._final_method("predict_proba")(self.transform(X))

    def score(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> float:
        """Score of the final step on the transformed data."""
        method = self._final_method("score")
        X = self.transform(X)
        return method(X) if y is None else method(X, y)


class FeatureUnion(_NamedSteps):
    """
    Apply several transformers to the same input and join their columns.

    Parameters
    ----------
    transformer_list : list of (name, transformer) tuples
        The outputs are placed side by side in this order.
    """

    _steps_name = "transformer_list"

    def __init__(self, transformer_list: list[Step]):
        self.transformer_list = transformer_list

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "FeatureUnion":
        """Fit every transformer on ``X``."""
        self._check_names()
        X = check_array(X, ensure_2d=True)
        for _, transformer in self.transformer_list:
            _fit_transformer(transformer, X, y)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transform ``X`` with every transformer and stack the results horizontally."""
        X = check_array(X, ensure_2d=True)
        return np.hstack([transformer.transform(X) for _, transformer in self.transformer_list])

    def fit_transform(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
        """Fit, then transform."""
        return self.fit(X, y).transform(X)


class KFold(BaseEstimator):
    """
    K-fold cross-validator: every sample is in the test set exactly once.

    Parameters
    ----------
    n_splits : int, default=5
        Number of folds (at least 2). Fold sizes differ by at most one.
    shuffle : bool, default=False
        Shuffle the samples before splitting. Without it, folds are blocks of
        consecutive rows, which is wrong for data sorted by class.
    random_state : int, optional
        Seed for the shuffling.
    """

    def __init__(
        self, n_splits: int = 5, shuffle: bool = False, random_state: Optional[int] = None
    ):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def _check_n_splits(self, n_samples: int) -> None:
        if not 2 <= self.n_splits <= n_samples:
            raise ValueError(
                f"n_splits must be between 2 and n_samples={n_samples}, got {self.n_splits}"
            )

    def split(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        groups: Optional[np.ndarray] = None,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield ``(train indices, test indices)`` for each fold."""
        n_samples = len(X)
        self._check_n_splits(n_samples)
        indices: np.ndarray = np.arange(n_samples)
        if self.shuffle:
            indices = np.random.default_rng(self.random_state).permutation(indices)
        folds = np.array_split(indices, self.n_splits)
        for i, test in enumerate(folds):
            yield np.concatenate(folds[:i] + folds[i + 1 :]), test

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        """Number of folds."""
        return self.n_splits


class StratifiedKFold(KFold):
    """
    K-fold cross-validator that keeps the class proportions in every fold.

    For each class, the counts in any two folds differ by at most one, and so
    do the fold sizes. Parameters are those of :class:`KFold`.
    """

    def split(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        groups: Optional[np.ndarray] = None,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield ``(train indices, test indices)`` for each fold; ``y`` holds the class labels."""
        if y is None:
            raise ValueError("StratifiedKFold.split needs the class labels y")
        y = np.asarray(y).ravel()
        if len(y) != len(X):
            raise ValueError(f"X and y have different lengths: {len(X)} vs {len(y)}")
        self._check_n_splits(len(y))
        classes, counts = np.unique(y, return_counts=True)
        if counts.min() < self.n_splits:
            warnings.warn(
                f"The smallest class has {counts.min()} samples, fewer than "
                f"n_splits={self.n_splits}, so some folds will not contain it.",
                stacklevel=2,
            )

        rng = np.random.default_rng(self.random_state)
        # List the samples class by class and deal them out to the folds like cards.
        order = []
        for c in classes:
            members = np.flatnonzero(y == c)
            order.append(rng.permutation(members) if self.shuffle else members)
        fold_of = np.empty(len(y), dtype=int)
        fold_of[np.concatenate(order)] = np.arange(len(y)) % self.n_splits
        for i in range(self.n_splits):
            yield np.flatnonzero(fold_of != i), np.flatnonzero(fold_of == i)


def cross_val_score(
    estimator: Any,
    X: np.ndarray,
    y: Optional[np.ndarray] = None,
    cv: Any = 5,
    scoring: Optional[Union[str, Callable[[Any, np.ndarray, Any], float]]] = None,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Evaluate an estimator by cross-validation.

    An unfitted clone is trained for every fold; ``estimator`` itself is not
    changed.

    Parameters
    ----------
    estimator : estimator object
        The estimator (or :class:`Pipeline`) to evaluate.
    X : array-like, shape (n_samples, n_features)
        Data.
    y : array-like, shape (n_samples,), optional
        Target.
    cv : int or splitter, default=5
        An integer means that many folds of shuffled samples, not stratified.
        For stratified folds pass ``StratifiedKFold(5, shuffle=True)``.
    scoring : str or callable, optional
        ``None`` uses ``estimator.score``. Otherwise 'accuracy', 'precision',
        'recall', 'f1', 'roc_auc' (needs ``predict_proba``), 'r2',
        'neg_mean_squared_error', or a function ``scoring(estimator, X, y)``.
    random_state : int, optional
        Seed for the shuffling when ``cv`` is an integer.

    Returns
    -------
    scores : ndarray, shape (n_folds,)
        Test score of each fold.
    """
    scorer = _get_scorer(scoring)
    X = np.asarray(X)
    y = None if y is None else np.asarray(y)
    if isinstance(cv, (int, np.integer)):
        cv = KFold(int(cv), shuffle=True, random_state=random_state)

    scores = []
    for train, test in cv.split(X, y):
        model = clone(estimator)
        if y is None:
            model.fit(X[train])
            scores.append(scorer(model, X[test], None))
        else:
            model.fit(X[train], y[train])
            scores.append(scorer(model, X[test], y[test]))
    return np.array(scores, dtype=float)


def _get_scorer(
    scoring: Optional[Union[str, Callable[[Any, np.ndarray, Any], float]]],
) -> Callable[[Any, np.ndarray, Any], float]:
    from .. import metrics

    if callable(scoring):
        return scoring
    if scoring is None:
        return lambda m, X, y: m.score(X) if y is None else m.score(X, y)
    if scoring == "roc_auc":
        return lambda m, X, y: metrics.roc_auc_score(y, m.predict_proba(X)[:, 1])
    if scoring == "neg_mean_squared_error":
        return lambda m, X, y: -metrics.mean_squared_error(y, m.predict(X))
    functions: dict[str, Callable[..., float]] = {
        "accuracy": metrics.accuracy_score,
        "precision": metrics.precision_score,
        "recall": metrics.recall_score,
        "f1": metrics.f1_score,
        "r2": metrics.r2_score,
    }
    if scoring not in functions:
        names = [*functions, "roc_auc", "neg_mean_squared_error"]
        raise ValueError(f"Unknown scoring {scoring!r}; choose from {names} or pass a function")
    return lambda m, X, y: functions[scoring](y, m.predict(X))
