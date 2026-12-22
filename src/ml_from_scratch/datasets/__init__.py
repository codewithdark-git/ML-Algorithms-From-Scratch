"""The heart disease data used in the book, and synthetic data generators."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np

HEART_FEATURES = (
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
)  # fmt: skip

_HEART_RELATIVE_PATH = Path("data") / "raw" / "heart.csv"


def _find_heart_csv() -> Path:
    """Look for data/raw/heart.csv from the working directory upwards, then in the repository."""
    cwd = Path.cwd()
    repo_root = Path(__file__).resolve().parents[3]
    for folder in (cwd, *cwd.parents, repo_root):
        candidate = folder / _HEART_RELATIVE_PATH
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not find {_HEART_RELATIVE_PATH.as_posix()} in {cwd}, in its parent folders or in "
        f"{repo_root}. Run from a clone of the companion repository, or pass the file's location: "
        "load_heart_disease(path='path/to/heart.csv')."
    )


def load_heart_disease(
    path: Optional[Union[str, Path]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load the heart disease data with labels ``1 = disease``, ``0 = no disease``.

    ``data/raw/heart.csv`` is the widely shared Kaggle copy of the UCI
    Cleveland data. It stores ``target`` reversed (1 = healthy), so this loader
    returns ``y = 1 - target``. The file itself is never changed. Chapter 7
    explains how the reversal was found.

    Only 302 of the 1,025 rows are unique, so a random split puts copies of
    most test patients into the training set. ``np.unique(np.column_stack((X,
    y)), axis=0)`` removes the repeats.

    Parameters
    ----------
    path : str or Path, optional
        Location of ``heart.csv``. By default ``data/raw/heart.csv`` is looked
        up in the working directory, its parents and the repository.

    Returns
    -------
    X : ndarray, shape (1025, 13)
        The columns named in ``HEART_FEATURES``, in that order, unscaled.
    y : ndarray of int, shape (1025,)
        1 = disease (499 rows), 0 = no disease (526 rows).

    Raises
    ------
    FileNotFoundError
        If the file is missing. Synthetic data is never returned instead.
    ValueError
        If the file does not have the expected columns, or ``target`` is not
        coded 0/1.
    """
    csv_path = _find_heart_csv() if path is None else Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Heart disease data not found: {csv_path}")

    with open(csv_path, encoding="utf-8-sig") as file:
        header = [name.strip().strip('"') for name in file.readline().split(",")]
        missing = [name for name in (*HEART_FEATURES, "target") if name not in header]
        if missing:
            raise ValueError(f"{csv_path} is not the expected heart data; missing columns: {missing}")
        table = np.loadtxt(file, delimiter=",", ndmin=2)

    X = table[:, [header.index(name) for name in HEART_FEATURES]]
    raw_target = table[:, header.index("target")]
    if not np.isin(raw_target, (0, 1)).all():
        raise ValueError(f"{csv_path}: 'target' must contain only 0 and 1")
    y = 1 - raw_target.astype(int)  # this copy stores 1 = healthy; make 1 = disease
    return X, y


def make_heart_disease_synthetic(
    n_samples: int = 303,
    n_features: int = 13,
    noise: float = 0.1,
    random_state: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate random data shaped like the heart disease table.

    The numbers are invented: a few columns are given the location and scale of
    age, blood pressure, cholesterol, heart rate and ST depression, and the
    labels come from a random linear rule. Use :func:`load_heart_disease` for
    the real data.

    Parameters
    ----------
    n_samples : int, default=303
        Number of rows.
    n_features : int, default=13
        Number of columns; at least 10.
    noise : float, default=0.1
        Standard deviation of the noise added to the linear score.
    random_state : int, optional
        Random seed.

    Returns
    -------
    X : ndarray, shape (n_samples, n_features)
    y : ndarray of int, shape (n_samples,)
        Invented labels, 1 = "disease"; the two classes are roughly balanced.
    """
    if n_features < 10:
        raise ValueError(f"n_features must be at least 10, got {n_features}")
    rng = np.random.default_rng(random_state)
    Z = rng.standard_normal((n_samples, n_features))

    weights = rng.standard_normal(n_features) * 0.5
    weights[[0, 3, 4, 7]] = [0.3, 0.4, 0.2, -0.3]  # age, trestbps, chol, thalach
    # The rule acts on the standardized values; raw units would give one class only.
    score = Z @ weights + rng.standard_normal(n_samples) * noise
    y = (score > 0).astype(int)

    X = Z.copy()
    X[:, 0] = Z[:, 0] * 10 + 50  # age
    X[:, 3] = Z[:, 3] * 20 + 130  # trestbps
    X[:, 4] = Z[:, 4] * 40 + 250  # chol
    X[:, 7] = Z[:, 7] * 20 + 150  # thalach
    X[:, 9] = np.abs(Z[:, 9]) * 2  # oldpeak is never negative
    return X, y


def make_regression(
    n_samples: int = 100,
    n_features: int = 1,
    n_informative: int = 1,
    noise: float = 0.1,
    bias: float = 0.0,
    random_state: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate a random regression problem.
    
    Parameters
    ----------
    n_samples : int, default=100
        Number of samples.
    n_features : int, default=1
        Number of features.
    n_informative : int, default=1
        Number of informative features.
    noise : float, default=0.1
        Standard deviation of Gaussian noise.
    bias : float, default=0.0
        Bias term.
    random_state : int, optional
        Random seed.
        
    Returns
    -------
    X : ndarray, shape (n_samples, n_features)
        Features.
    y : ndarray, shape (n_samples,)
        Target.
    """
    if not 0 <= n_informative <= n_features:
        raise ValueError(f"n_informative must be between 0 and n_features={n_features}")
    rng = np.random.default_rng(random_state)
    
    X = rng.standard_normal((n_samples, n_features))
    
    # Ground truth weights
    true_weights = np.zeros(n_features)
    true_weights[:n_informative] = rng.standard_normal(n_informative)
    
    y = X @ true_weights + bias + rng.standard_normal(n_samples) * noise
    
    return X, y


def make_classification(
    n_samples: int = 100,
    n_features: int = 20,
    n_informative: int = 2,
    n_redundant: int = 2,
    n_classes: int = 2,
    class_sep: float = 1.0,
    random_state: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate a random classification problem.
    
    Parameters
    ----------
    n_samples : int, default=100
        Number of samples.
    n_features : int, default=20
        Number of features.
    n_informative : int, default=2
        Number of informative features.
    n_redundant : int, default=2
        Number of redundant features: linear combinations of the informative
        ones before the class shift is added, so they carry no class signal
        of their own.
    n_classes : int, default=2
        Number of classes.
    class_sep : float, default=1.0
        Separation between classes.
    random_state : int, optional
        Random seed.
        
    Returns
    -------
    X : ndarray, shape (n_samples, n_features)
        Features.
    y : ndarray, shape (n_samples,)
        Target.
    """
    if not 1 <= n_informative <= n_features:
        raise ValueError(f"n_informative must be between 1 and n_features={n_features}")
    rng = np.random.default_rng(random_state)
    
    # Generate informative features
    n_redundant = min(n_redundant, n_features - n_informative)
    n_useless = n_features - n_informative - n_redundant
    
    X_informative = rng.standard_normal((n_samples, n_informative))
    
    # Generate redundant features as linear combinations
    if n_redundant > 0:
        mix = rng.standard_normal((n_informative, n_redundant))
        X_redundant = X_informative @ mix
    else:
        X_redundant = np.empty((n_samples, 0))
    
    # Useless features
    X_useless = rng.standard_normal((n_samples, n_useless))
    
    X = np.hstack([X_informative, X_redundant, X_useless])
    
    # Generate class centers
    centroids = rng.standard_normal((n_classes, n_informative)) * class_sep
    
    # Assign samples to classes
    y = rng.integers(0, n_classes, n_samples)
    
    # Add class signal to informative features
    for i in range(n_samples):
        X[i, :n_informative] += centroids[y[i]]
    
    return X, y


def make_blobs(
    n_samples: int = 100,
    n_features: int = 2,
    centers: int = 3,
    cluster_std: float = 1.0,
    random_state: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate isotropic Gaussian blobs for clustering.

    Parameters
    ----------
    n_samples : int, default=100
        Total number of points, shared evenly between the blobs (any
        remainder goes to the first).
    n_features : int, default=2
        Number of features.
    centers : int, default=3
        Number of blobs. Their centers are drawn from a normal distribution
        with standard deviation 5, so two blobs can overlap.
    cluster_std : float, default=1.0
        Standard deviation of every blob.
    random_state : int, optional
        Random seed.

    Returns
    -------
    X : ndarray, shape (n_samples, n_features)
    y : ndarray, shape (n_samples,)
        Index of the blob each point came from.
    """
    rng = np.random.default_rng(random_state)
    
    n_centers = centers
    center_coords = rng.standard_normal((n_centers, n_features)) * 5
    
    n_per_center = n_samples // n_centers
    X_list = []
    y_list = []
    
    for i in range(n_centers):
        X_center = center_coords[i] + rng.standard_normal((n_per_center, n_features)) * cluster_std
        X_list.append(X_center)
        y_list.append(np.full(n_per_center, i))
    
    # Handle remainder
    remainder = n_samples - n_centers * n_per_center
    if remainder > 0:
        X_list.append(center_coords[0] + rng.standard_normal((remainder, n_features)) * cluster_std)
        y_list.append(np.full(remainder, 0))
    
    X = np.vstack(X_list)
    y = np.hstack(y_list)
    
    # Shuffle
    idx = rng.permutation(n_samples)
    return X[idx], y[idx]
