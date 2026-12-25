"""Random number generation utilities for reproducibility.

Every stochastic routine in the package takes a ``random_state`` argument and
turns it into a :class:`numpy.random.Generator` with :func:`check_random_state`
(an int seed goes through ``np.random.default_rng``). The global generator from
:func:`set_seed` / :func:`get_rng` is only a fallback for helpers called with
``random_state=None``.

This module used to be called ``random.py``. It was renamed so that it cannot
shadow the standard-library :mod:`random` module.
"""

import numpy as np
from typing import Optional, Union


# Global random state
_global_rng: Optional[np.random.Generator] = None


def set_seed(seed: Optional[int] = None) -> np.random.Generator:
    """
    Set global random seed for reproducibility.
    
    Parameters
    ----------
    seed : int, optional
        Random seed. If None, uses system randomness.
        
    Returns
    -------
    rng : Generator
        The global random number generator.
    """
    global _global_rng
    _global_rng = np.random.default_rng(seed)
    return _global_rng


def get_rng() -> np.random.Generator:
    """
    Get the global random number generator.
    Creates one with system entropy if not already set.
    
    Returns
    -------
    rng : Generator
        The global random number generator.
    """
    global _global_rng
    if _global_rng is None:
        _global_rng = np.random.default_rng()
    return _global_rng


def check_random_state(
    random_state: Optional[Union[int, np.random.Generator]] = None,
) -> np.random.Generator:
    """
    Turn ``random_state`` into a :class:`numpy.random.Generator`.

    Parameters
    ----------
    random_state : int, Generator or None
        ``None`` gives a fresh, unseeded generator, an int seeds
        ``np.random.default_rng``, and a Generator is returned unchanged.

    Returns
    -------
    rng : Generator
    """
    if isinstance(random_state, np.random.Generator):
        return random_state
    return np.random.default_rng(random_state)


def shuffle_arrays(
    *arrays: np.ndarray,
    random_state: Optional[Union[int, np.random.Generator]] = None,
) -> list[np.ndarray]:
    """
    Shuffle multiple arrays in the same order.
    
    Parameters
    ----------
    *arrays : array-like
        Arrays to shuffle (all must have same first dimension).
    random_state : int or Generator, optional
        Random seed or generator.
        
    Returns
    -------
    shuffled : list of ndarray
        Shuffled arrays.
    """
    if not arrays:
        return []
    arrays = tuple(np.asarray(arr) for arr in arrays)
    
    rng = get_rng() if random_state is None else check_random_state(random_state)
    
    n_samples = arrays[0].shape[0]
    for arr in arrays[1:]:
        if arr.shape[0] != n_samples:
            raise ValueError("All arrays must have same first dimension")
    
    indices = rng.permutation(n_samples)
    return [arr[indices] for arr in arrays]


def train_test_split_indices(
    n_samples: int,
    test_size: float = 0.2,
    random_state: Optional[Union[int, np.random.Generator]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate train/test split indices.
    
    Parameters
    ----------
    n_samples : int
        Total number of samples.
    test_size : float, default=0.2
        Fraction of test samples.
    random_state : int or Generator, optional
        Random seed or generator.
        
    Returns
    -------
    train_idx, test_idx : tuple of ndarray
        Training and test indices.
    """
    rng = get_rng() if random_state is None else check_random_state(random_state)
    
    n_test = int(n_samples * test_size)
    indices = rng.permutation(n_samples)
    
    test_idx = indices[:n_test]
    train_idx = indices[n_test:]
    
    return train_idx, test_idx
