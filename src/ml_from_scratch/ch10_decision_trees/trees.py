"""Decision trees (Chapter 10): CART-style classifier and regressor.

Each node greedily picks the feature and threshold with the largest impurity
decrease. Thresholds are midpoints between consecutive sorted feature values.
Class counts (or target sums) are accumulated along the sorted column, so all
thresholds of one feature are scored in a single pass.

The classifier grows the same trees as the class printed in Chapter 10: features
are examined in column order, thresholds from low to high, and the first of
several equally good splits wins. Only the attribute names differ (``tree_`` is
the book's ``root``, ``Node.feature`` its ``feature_idx``).
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Union

import numpy as np

from .._estimator import BaseEstimator
from ..ch03_gradient_descent.validation import check_features, check_is_fitted, check_targets
from ..metrics import accuracy_score, r2_score

# Gains closer than this are ties; the first candidate examined wins.
_GAIN_TOL = 1e-12


class Node:
    """
    Decision tree node.

    Attributes
    ----------
    feature, threshold : int, float
        Split rule of an internal node: go left when ``x[feature] <= threshold``.
    left, right : Node
        Children (``None`` for a leaf).
    value : scalar
        Prediction of a leaf (majority class, mean or median).
    impurity : float
        Impurity of the training samples that reach the node.
    n_samples : int
        Number of training samples that reach the node.
    class_counts : ndarray, optional
        Classifier leaves only: samples per class, ordered as ``classes_``.
    """

    def __init__(
        self,
        feature: Optional[int] = None,
        threshold: Optional[float] = None,
        left: Optional["Node"] = None,
        right: Optional["Node"] = None,
        value: Any = None,
        impurity: float = 0.0,
        n_samples: int = 0,
        class_counts: Optional[np.ndarray] = None,
    ):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
        self.impurity = impurity
        self.n_samples = n_samples
        self.class_counts = class_counts

    def is_leaf(self) -> bool:
        """True when the node has no children."""
        return self.left is None and self.right is None


class DecisionTreeBase(BaseEstimator):
    """Shared tree growing and traversal; see the classifier and regressor."""

    def __init__(
        self,
        criterion: str = "gini",
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        min_impurity_decrease: float = 0.0,
        max_features: Optional[Union[int, float, str]] = None,
        random_state: Optional[int] = None,
    ):
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease
        self.max_features = max_features
        self.random_state = random_state

        self.tree_: Optional[Node] = None
        self.n_features_in_ = 0
        self.n_classes_ = 0
        self.classes_: Optional[np.ndarray] = None
        self.feature_importances_: Optional[np.ndarray] = None
        self._n_total = 0

    # ----- impurities -------------------------------------------------------

    def _get_impurity_function(self) -> Callable[[np.ndarray], float]:
        """Impurity function selected by ``criterion``."""
        functions: dict[str, Callable[[np.ndarray], float]] = {
            "gini": self._gini,
            "entropy": self._entropy,
            "mse": self._mse,
            "mae": self._mae,
        }
        if self.criterion not in functions:
            raise ValueError(f"Unknown criterion: {self.criterion}")
        return functions[self.criterion]

    def _gini(self, y: np.ndarray) -> float:
        """Gini impurity ``1 - sum_k p_k^2``."""
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        probs = counts / len(y)
        return float(1.0 - np.sum(probs**2))

    def _entropy(self, y: np.ndarray) -> float:
        """Entropy in bits, ``-sum_k p_k log2(p_k)``."""
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        probs = counts / len(y)
        return float(max(0.0, -np.sum(probs * np.log2(probs))))

    def _mse(self, y: np.ndarray) -> float:
        """Variance: mean squared deviation from the mean."""
        return float(np.mean((y - np.mean(y)) ** 2)) if len(y) else 0.0

    def _mae(self, y: np.ndarray) -> float:
        """Mean absolute deviation from the median."""
        return float(np.mean(np.abs(y - np.median(y)))) if len(y) else 0.0

    def _split_impurities(self, y_sorted: np.ndarray, cuts: np.ndarray) -> np.ndarray:
        """Size-weighted child impurity for each cut (``cuts[i]`` samples go left)."""
        n = len(y_sorted)
        n_left = cuts.astype(float)
        n_right = n - n_left

        if self.criterion in ("gini", "entropy"):
            _, codes = np.unique(y_sorted, return_inverse=True)
            one_hot = np.eye(int(codes.max()) + 1)[codes]
            cumulative = np.cumsum(one_hot, axis=0)
            left = cumulative[cuts - 1]
            p_left = left / n_left[:, None]
            p_right = (cumulative[-1] - left) / n_right[:, None]
            if self.criterion == "gini":
                i_left = 1.0 - np.sum(p_left**2, axis=1)
                i_right = 1.0 - np.sum(p_right**2, axis=1)
            else:
                # p = 0 contributes 0 because log2 is evaluated at 1 there.
                i_left = -np.sum(p_left * np.log2(np.where(p_left > 0, p_left, 1.0)), axis=1)
                i_right = -np.sum(p_right * np.log2(np.where(p_right > 0, p_right, 1.0)), axis=1)
        elif self.criterion == "mse":
            centred = y_sorted - np.mean(y_sorted)  # centring avoids cancellation
            s, s2 = np.cumsum(centred), np.cumsum(centred**2)
            s_left, s2_left = s[cuts - 1], s2[cuts - 1]
            i_left = s2_left / n_left - (s_left / n_left) ** 2
            i_right = (s2[-1] - s2_left) / n_right - ((s[-1] - s_left) / n_right) ** 2
        else:
            i_left = np.array([self._mae(y_sorted[:c]) for c in cuts])
            i_right = np.array([self._mae(y_sorted[c:]) for c in cuts])
        return (n_left * i_left + n_right * i_right) / n

    # ----- growing the tree -------------------------------------------------

    def _get_max_features(self, n_features: int) -> int:
        """Number of features examined at each split."""
        m = self.max_features
        if m is None:
            return n_features
        if m == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if m == "log2":
            return max(1, int(np.log2(n_features)))
        if isinstance(m, (int, np.integer)) and m >= 1:
            return min(int(m), n_features)
        if isinstance(m, (float, np.floating)) and 0.0 < m <= 1.0:
            return max(1, int(m * n_features))
        raise ValueError(f"Invalid max_features: {m!r}")

    def _best_split(
        self, X: np.ndarray, y: np.ndarray, rng: np.random.Generator
    ) -> tuple[Optional[int], Optional[float]]:
        """Feature and threshold with the largest impurity decrease, or (None, None)."""
        n_samples, n_features = X.shape
        if n_samples < self.min_samples_split:
            return None, None

        parent_impurity = self._get_impurity_function()(y)
        n_candidates = self._get_max_features(n_features)
        if n_candidates == n_features:
            candidates = np.arange(n_features)  # column order, so ties break deterministically
        else:
            candidates = np.sort(rng.choice(n_features, n_candidates, replace=False))
        # As in scikit-learn, the decrease is weighted by the share of samples in the node.
        node_weight = n_samples / (self._n_total or n_samples)

        # Relative to the parent, so that targets measured in tiny units still split.
        gain_tol = _GAIN_TOL * max(parent_impurity, np.finfo(float).tiny)
        # A split with zero gain is allowed (as in the book and scikit-learn): on XOR data
        # the first cut gains nothing, but the cuts below it separate the classes.
        best_gain = -np.inf
        best_feature: Optional[int] = None
        best_threshold: Optional[float] = None

        for feature in candidates:
            order = np.argsort(X[:, feature], kind="stable")
            values = X[order, feature]
            # A cut after position c-1 is valid only between two different values.
            cuts = np.nonzero(values[1:] > values[:-1])[0] + 1
            cuts = cuts[
                (cuts >= self.min_samples_leaf) & (n_samples - cuts >= self.min_samples_leaf)
            ]
            if len(cuts) == 0:
                continue
            gains = parent_impurity - self._split_impurities(y[order], cuts)
            best_here = int(np.argmax(gains >= gains.max() - gain_tol))
            gain = float(gains[best_here])
            if (
                gain > best_gain + gain_tol
                and node_weight * gain >= self.min_impurity_decrease - gain_tol
            ):
                low, high = values[cuts[best_here] - 1], values[cuts[best_here]]
                middle = (low + high) / 2.0
                best_gain = gain
                best_feature = int(feature)
                # Rounding can push the midpoint of adjacent floats up to ``high``.
                best_threshold = float(middle if middle < high else low)

        return best_feature, best_threshold

    def _build_tree(
        self, X: np.ndarray, y: np.ndarray, depth: int, rng: np.random.Generator
    ) -> Node:
        """Recursively grow the tree."""
        n_samples = X.shape[0]
        impurity = self._get_impurity_function()(y)

        if (
            (self.max_depth is not None and depth >= self.max_depth)
            or n_samples < self.min_samples_split
            or np.all(y == y[0])  # the variance of equal floats can round to more than 0
        ):
            return self._create_leaf(y, impurity, n_samples)

        feature, threshold = self._best_split(X, y, rng)
        if feature is None or threshold is None:
            return self._create_leaf(y, impurity, n_samples)

        go_left = X[:, feature] <= threshold
        return Node(
            feature=feature,
            threshold=threshold,
            left=self._build_tree(X[go_left], y[go_left], depth + 1, rng),
            right=self._build_tree(X[~go_left], y[~go_left], depth + 1, rng),
            impurity=impurity,
            n_samples=n_samples,
        )

    def _create_leaf(self, y: np.ndarray, impurity: float, n_samples: int) -> Node:
        raise NotImplementedError

    def _fit_tree(self, X: np.ndarray, y: np.ndarray) -> None:
        X = check_features(X)
        if X.shape[0] != y.shape[0]:
            raise ValueError(
                f"X and y must have the same number of samples: {X.shape[0]} vs {y.shape[0]}"
            )
        if self.min_samples_leaf < 1 or self.min_samples_split < 2:
            raise ValueError("min_samples_leaf must be >= 1 and min_samples_split >= 2")

        self.n_features_in_ = X.shape[1]
        self._n_total = X.shape[0]
        self.tree_ = self._build_tree(X, y, 0, np.random.default_rng(self.random_state))
        self._compute_feature_importances()

    def _compute_feature_importances(self) -> None:
        """
        Mean decrease in impurity (MDI), normalized to sum to 1.

        Every split adds ``n I - n_left I_left - n_right I_right`` to the
        importance of its feature.
        """
        if self.tree_ is None:
            return
        importances = np.zeros(self.n_features_in_)
        stack = [self.tree_]
        while stack:
            node = stack.pop()
            if node.left is None or node.right is None:
                continue
            importances[node.feature] += (
                node.n_samples * node.impurity
                - node.left.n_samples * node.left.impurity
                - node.right.n_samples * node.right.impurity
            )
            stack.extend((node.left, node.right))
        total = importances.sum()
        self.feature_importances_ = importances / total if total > 0 else importances

    # ----- prediction -------------------------------------------------------

    @staticmethod
    def _find_leaf(x: np.ndarray, node: Node) -> Node:
        """Leaf reached by a single sample ``x`` starting from ``node``."""
        while node.left is not None and node.right is not None:
            node = node.left if x[node.feature] <= node.threshold else node.right
        return node

    def _traverse(self, x: np.ndarray, node: Node) -> Any:
        """Prediction for a single sample ``x`` starting from ``node``."""
        return self._find_leaf(x, node).value

    def _leaves(self, X: np.ndarray) -> list[Node]:
        """Leaf reached by every row of ``X``."""
        check_is_fitted(self, ["tree_"])
        assert self.tree_ is not None
        X = check_features(X, self.n_features_in_)
        return [self._find_leaf(x, self.tree_) for x in X]

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Prediction of the leaf that each sample falls into."""
        return np.array([leaf.value for leaf in self._leaves(X)])


class DecisionTreeClassifier(DecisionTreeBase):
    """
    Decision tree classifier.

    Parameters
    ----------
    criterion : {'gini', 'entropy'}, default='gini'
        Impurity measure. Entropy is in bits (log base 2).
    max_depth : int, optional
        Maximum depth; ``None`` grows until the leaves are pure.
    min_samples_split : int, default=2
        Minimum number of samples a node needs to be split.
    min_samples_leaf : int, default=1
        Minimum number of samples in each child.
    min_impurity_decrease : float, default=0.0
        A split must reduce impurity by at least this much, weighted by the
        fraction of training samples in the node (as in scikit-learn; the
        class printed in Chapter 10 omits that weight). With the default 0.0
        an impure node is split whenever a valid cut exists.
    max_features : int, float, 'sqrt', 'log2' or None
        Number (or fraction) of randomly chosen features examined per split;
        ``None`` examines all of them.
    random_state : int, optional
        Seed for choosing the features when ``max_features`` leaves some out.
        Without ``max_features`` the tree is deterministic.

    Attributes
    ----------
    classes_ : ndarray
        Class labels.
    tree_ : Node
        Root node.
    feature_importances_ : ndarray, shape (n_features,)
        Normalized mean decrease in impurity.
    """

    def __init__(
        self,
        criterion: str = "gini",
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        min_impurity_decrease: float = 0.0,
        max_features: Optional[Union[int, float, str]] = None,
        random_state: Optional[int] = None,
    ):
        if criterion not in ("gini", "entropy"):
            raise ValueError("Criterion must be 'gini' or 'entropy' for classification")
        super().__init__(
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_impurity_decrease=min_impurity_decrease,
            max_features=max_features,
            random_state=random_state,
        )

    def _create_leaf(self, y: np.ndarray, impurity: float, n_samples: int) -> Node:
        """Leaf that stores the class counts and predicts the majority class."""
        assert self.classes_ is not None
        counts = np.bincount(np.searchsorted(self.classes_, y), minlength=len(self.classes_))
        return Node(
            value=self.classes_[np.argmax(counts)],
            impurity=impurity,
            n_samples=n_samples,
            class_counts=counts,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTreeClassifier":
        """Grow the tree on features ``X`` and class labels ``y``."""
        y = np.asarray(y).ravel()
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)
        self._fit_tree(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Class proportions in each sample's leaf, shape (n_samples, n_classes)."""
        counts = np.array([leaf.class_counts for leaf in self._leaves(X)], dtype=float)
        return counts / counts.sum(axis=1, keepdims=True)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Mean accuracy on (X, y)."""
        return float(accuracy_score(np.asarray(y).ravel(), self.predict(X)))


class DecisionTreeRegressor(DecisionTreeBase):
    """
    Decision tree regressor.

    Parameters
    ----------
    criterion : {'mse', 'mae'}, default='mse'
        ``'mse'`` splits on variance and predicts leaf means; ``'mae'`` splits
        on absolute deviation and predicts leaf medians (slower).
    max_depth, min_samples_split, min_samples_leaf, min_impurity_decrease
        See :class:`DecisionTreeClassifier`.
    max_features, random_state
        See :class:`DecisionTreeClassifier`.

    Attributes
    ----------
    tree_ : Node
        Root node.
    feature_importances_ : ndarray, shape (n_features,)
        Normalized mean decrease in impurity.
    """

    def __init__(
        self,
        criterion: str = "mse",
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        min_impurity_decrease: float = 0.0,
        max_features: Optional[Union[int, float, str]] = None,
        random_state: Optional[int] = None,
    ):
        if criterion not in ("mse", "mae"):
            raise ValueError("Criterion must be 'mse' or 'mae' for regression")
        super().__init__(
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_impurity_decrease=min_impurity_decrease,
            max_features=max_features,
            random_state=random_state,
        )

    def _create_leaf(self, y: np.ndarray, impurity: float, n_samples: int) -> Node:
        """Leaf that predicts the mean (mse) or median (mae)."""
        value = float(np.mean(y) if self.criterion == "mse" else np.median(y))
        return Node(value=value, impurity=impurity, n_samples=n_samples)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTreeRegressor":
        """Grow the tree on features ``X`` and numeric targets ``y``."""
        self._fit_tree(X, check_targets(y).ravel())
        return self

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Coefficient of determination R^2 on (X, y)."""
        return float(r2_score(np.asarray(y, dtype=float).ravel(), self.predict(X)))
