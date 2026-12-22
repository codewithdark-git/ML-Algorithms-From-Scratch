"""Deprecated alias for :mod:`ml_from_scratch.randomness`.

``import ml_from_scratch.random`` keeps working for older code, but new code
should import from :mod:`ml_from_scratch.randomness`. The old name matched the
standard-library :mod:`random` module, which could shadow it when a script was
run from inside the package directory.
"""

from ml_from_scratch.ch03_gradient_descent.randomness import (  # noqa: F401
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
