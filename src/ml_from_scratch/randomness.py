"""Random-number helpers for reproducible experiments.

Short import path for :mod:`ml_from_scratch.ch03_gradient_descent.randomness`.
The module is deliberately *not* called ``random`` so that it can never shadow
Python's standard-library :mod:`random` module.
"""

from ml_from_scratch.ch03_gradient_descent.randomness import (
    check_random_state,
    get_rng,
    set_seed,
    shuffle_arrays,
    train_test_split_indices,
)

__all__ = [
    "check_random_state",
    "get_rng",
    "set_seed",
    "shuffle_arrays",
    "train_test_split_indices",
]
