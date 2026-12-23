"""Evaluation metrics for regression, classification and clustering.

Every function accepts lists or arrays, checks that the inputs have the same
length and returns a Python float (or an array where the name says so).
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from numpy.typing import ArrayLike


def _check_pair(a: ArrayLike, b: ArrayLike, dtype: Any = None) -> tuple[np.ndarray, np.ndarray]:
    """Two flat arrays of the same, non-zero length."""
    first, second = np.asarray(a, dtype=dtype).ravel(), np.asarray(b, dtype=dtype).ravel()
    if first.shape != second.shape:
        raise ValueError(f"Inputs have different lengths: {len(first)} vs {len(second)}")
    if len(first) == 0:
        raise ValueError("Inputs are empty")
    return first, second


# ----- regression -----------------------------------------------------------


def mean_squared_error(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean of the squared errors."""
    y_true, y_pred = _check_pair(y_true, y_pred, float)
    return float(np.mean((y_true - y_pred) ** 2))


def root_mean_squared_error(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Square root of the mean squared error, in the units of the target."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mean_absolute_error(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean of the absolute errors."""
    y_true, y_pred = _check_pair(y_true, y_pred, float)
    return float(np.mean(np.abs(y_true - y_pred)))


def r2_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """
    R^2 (coefficient of determination), ``1 - SS_res / SS_tot``.

    1.0 is a perfect fit, 0.0 is as good as predicting the mean, and a worse
    model scores below 0. For a constant target the ratio is undefined; the
    result is then 1.0 for perfect predictions and 0.0 otherwise.
    """
    y_true, y_pred = _check_pair(y_true, y_pred, float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if np.all(y_true == y_true[0]):  # ss_tot itself can be tiny round-off here
        return 1.0 if ss_res == 0 else 0.0
    return float(1 - ss_res / ss_tot)


# ----- classification -------------------------------------------------------


def accuracy_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Share of predictions that equal the true label."""
    y_true, y_pred = _check_pair(y_true, y_pred)
    return float(np.mean(y_true == y_pred))


def _averaged(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    average: str,
    zero_division: float,
    pos_label: Any,
    name: str,
) -> float:
    """Precision, recall or F1 for one class, or averaged over the classes."""
    y_true, y_pred = _check_pair(y_true, y_pred)
    classes = np.unique(np.concatenate([y_true, y_pred]))
    if average == "binary":
        if len(classes) > 2:
            raise ValueError("average='binary' needs two classes; use 'macro', 'micro' or 'weighted'")
        if len(classes) == 2 and pos_label not in classes.tolist():
            raise ValueError(f"pos_label={pos_label!r} is not one of the labels {classes.tolist()}")
        classes = np.array([pos_label])
    elif average not in ("micro", "macro", "weighted"):
        raise ValueError(f"Unknown average: {average}")

    tp = np.array([np.sum((y_true == c) & (y_pred == c)) for c in classes], dtype=float)
    predicted = np.array([np.sum(y_pred == c) for c in classes], dtype=float)  # tp + fp
    actual = np.array([np.sum(y_true == c) for c in classes], dtype=float)  # tp + fn
    support = actual
    if average == "micro":
        tp, predicted, actual = (np.array([v.sum()]) for v in (tp, predicted, actual))

    if name == "precision":
        top, bottom = tp, predicted
    elif name == "recall":
        top, bottom = tp, actual
    else:
        top, bottom = 2 * tp, predicted + actual  # F1 = 2 TP / (2 TP + FP + FN)
    scores = np.divide(top, bottom, out=np.full_like(top, zero_division), where=bottom > 0)
    return float(np.average(scores, weights=support if average == "weighted" else None))


def precision_score(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    average: str = "binary",
    zero_division: float = 0.0,
    pos_label: Any = 1,
) -> float:
    """
    Precision, ``TP / (TP + FP)``.

    Parameters
    ----------
    y_true, y_pred : array-like
        True and predicted labels.
    average : {'binary', 'micro', 'macro', 'weighted'}, default='binary'
        ``'binary'`` scores the class ``pos_label`` only. ``'macro'`` is the
        plain mean over classes, ``'weighted'`` weights each class by its true
        count, and ``'micro'`` pools the counts of all classes.
    zero_division : float, default=0.0
        Result for a class that is never predicted.
    pos_label : default=1
        Positive class for ``average='binary'``. If the data hold two other
        labels, such as strings, a ValueError asks for the right one.
    """
    return _averaged(y_true, y_pred, average, zero_division, pos_label, "precision")


def recall_score(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    average: str = "binary",
    zero_division: float = 0.0,
    pos_label: Any = 1,
) -> float:
    """
    Recall, ``TP / (TP + FN)``.

    Parameters are those of :func:`precision_score`; ``zero_division`` is the
    result for a class that never occurs in ``y_true``.
    """
    return _averaged(y_true, y_pred, average, zero_division, pos_label, "recall")


def f1_score(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    average: str = "binary",
    zero_division: float = 0.0,
    pos_label: Any = 1,
) -> float:
    """
    F1 score, the harmonic mean of precision and recall.

    With ``average='macro'`` or ``'weighted'`` the F1 of every class is
    averaged (as in scikit-learn), which is not the F1 of the averaged
    precision and recall. Parameters are those of :func:`precision_score`.
    """
    return _averaged(y_true, y_pred, average, zero_division, pos_label, "f1")


def confusion_matrix(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    labels: Optional[ArrayLike] = None,
) -> np.ndarray:
    """
    Confusion matrix: entry ``[i, j]`` counts class ``i`` samples predicted as ``j``.

    ``labels`` sets the order of the classes (default: sorted). Samples with a
    label outside ``labels`` are not counted.
    """
    y_true, y_pred = _check_pair(y_true, y_pred)
    if labels is None:
        classes = np.unique(np.concatenate([y_true, y_pred]))
    else:
        classes = np.asarray(labels).ravel()
    index = {label: i for i, label in enumerate(classes.tolist())}
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        if t in index and p in index:
            cm[index[t], index[p]] += 1
    return cm


def roc_auc_score(y_true: ArrayLike, y_score: ArrayLike) -> float:
    """
    Area under the ROC curve for binary labels.

    Computed as the probability that a random positive scores higher than a
    random negative, with a tie counting one half (the Mann-Whitney form).

    Parameters
    ----------
    y_true : array-like, shape (n_samples,)
        Two distinct labels; the larger one is the positive class.
    y_score : array-like, shape (n_samples,)
        Scores or probabilities of the positive class.

    Raises
    ------
    ValueError
        If ``y_true`` does not contain exactly two classes, or a score is NaN.
    """
    y_true, y_score = _check_pair(y_true, y_score)
    if np.isnan(y_score.astype(float)).any():
        raise ValueError("y_score contains NaN")
    classes = np.unique(y_true)
    if len(classes) != 2:
        raise ValueError(f"ROC AUC needs exactly two classes in y_true, got {len(classes)}")
    positive = y_true == classes[1]
    n_pos = int(positive.sum())
    n_neg = len(y_true) - n_pos

    _, inverse, counts = np.unique(y_score.astype(float), return_inverse=True, return_counts=True)
    average_rank = np.cumsum(counts) - (counts - 1) / 2  # tied scores share a rank
    rank_sum = np.sum(average_rank[inverse][positive])
    return float((rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


# ----- clustering -----------------------------------------------------------


def silhouette_samples(
    X: ArrayLike, labels: ArrayLike, metric: str = "euclidean"
) -> np.ndarray:
    """
    Silhouette coefficient of every sample, ``(b - a) / max(a, b)``.

    ``a`` is the mean distance to the other members of the sample's cluster and
    ``b`` the mean distance to the nearest other cluster. A sample that is
    alone in its cluster scores 0. If all samples share one cluster the
    coefficient is undefined and 0 is returned for each.

    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
    labels : array-like, shape (n_samples,)
        Cluster labels.
    metric : str, default='euclidean'
        Any other name is passed to ``scipy.spatial.distance.cdist``.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    clusters, codes = np.unique(np.asarray(labels).ravel(), return_inverse=True)
    n_samples = X.shape[0]
    if len(codes) != n_samples:
        raise ValueError(f"X and labels have different lengths: {n_samples} vs {len(codes)}")
    if len(clusters) < 2:
        return np.zeros(n_samples)

    if metric == "euclidean":
        centred = X - X.mean(axis=0)  # smaller numbers, so less round-off below
        norms = np.sum(centred**2, axis=1)
        squared = np.maximum(norms[:, None] + norms[None, :] - 2 * centred @ centred.T, 0)
        np.fill_diagonal(squared, 0.0)
        distances = np.sqrt(squared)
    else:
        from scipy.spatial.distance import cdist

        distances = cdist(X, X, metric=metric)

    membership = np.eye(len(clusters))[codes]  # one-hot, shape (n_samples, n_clusters)
    sizes = membership.sum(axis=0)
    sums = distances @ membership  # total distance from each sample to each cluster
    rows = np.arange(n_samples)
    own_size = sizes[codes]
    a = sums[rows, codes] / np.maximum(own_size - 1, 1)  # the sample itself is left out
    means = sums / sizes
    means[rows, codes] = np.inf
    b = means.min(axis=1)

    largest = np.maximum(a, b)
    values = np.divide(b - a, largest, out=np.zeros(n_samples), where=largest > 0)
    values[own_size == 1] = 0.0
    return values


def silhouette_score(X: ArrayLike, labels: ArrayLike, metric: str = "euclidean") -> float:
    """
    Mean silhouette coefficient, between -1 and 1 (higher is better).

    See :func:`silhouette_samples` for the definition and the parameters.
    """
    return float(np.mean(silhouette_samples(X, labels, metric=metric)))


def adjusted_rand_score(labels_true: ArrayLike, labels_pred: ArrayLike) -> float:
    """
    Adjusted Rand Index: agreement of two clusterings, corrected for chance.

    1.0 means identical groupings (the label names do not matter), values near
    0 are what random labels give, and the index can be negative.
    """
    labels_true, labels_pred = _check_pair(labels_true, labels_pred)
    _, rows = np.unique(labels_true, return_inverse=True)
    _, cols = np.unique(labels_pred, return_inverse=True)
    table = np.zeros((rows.max() + 1, cols.max() + 1))
    np.add.at(table, (rows, cols), 1)

    def pairs(counts: np.ndarray) -> float:
        return float(np.sum(counts * (counts - 1)) / 2)

    index = pairs(table)
    true_pairs, pred_pairs = pairs(table.sum(axis=1)), pairs(table.sum(axis=0))
    total_pairs = len(labels_true) * (len(labels_true) - 1) / 2
    expected = true_pairs * pred_pairs / total_pairs if total_pairs else 0.0
    maximum = (true_pairs + pred_pairs) / 2
    if maximum == expected:
        return 1.0  # both clusterings are all singletons, or both are one cluster
    return float((index - expected) / (maximum - expected))
