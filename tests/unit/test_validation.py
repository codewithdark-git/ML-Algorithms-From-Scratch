import numpy as np
import pytest

from ml_from_scratch.randomness import check_random_state, shuffle_arrays
from ml_from_scratch.validation import (
    check_array,
    check_consistent_length,
    check_is_fitted,
    validate_data,
)


def test_check_array_turns_lists_into_float_matrices() -> None:
    assert check_array([[1, 2], [3, 4]]).dtype == float
    assert check_array([1, 2, 3]).shape == (3, 1)


def test_check_array_rejects_three_dimensions() -> None:
    with pytest.raises(ValueError, match="1D or 2D"):
        check_array(np.zeros((2, 2, 2)))


def test_validate_data_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="2 vs 1"):
        validate_data([[1.0], [2.0]], [1.0])


def test_check_consistent_length() -> None:
    check_consistent_length([1, 2], [3, 4])
    with pytest.raises(ValueError, match="Inconsistent"):
        check_consistent_length([1, 2], [3])


def test_check_is_fitted_treats_none_as_unfitted() -> None:
    class Model:
        coef_: object = None

    model = Model()
    with pytest.raises(ValueError, match="not fitted"):
        check_is_fitted(model, ["coef_"])
    model.coef_ = np.zeros(1)
    check_is_fitted(model, ["coef_"])


def test_shuffle_arrays_keeps_rows_paired_and_is_seeded() -> None:
    a, b = np.arange(30), 10 * np.arange(30)
    first_a, first_b = shuffle_arrays(a, b, random_state=1)
    np.testing.assert_array_equal(first_b, 10 * first_a)
    np.testing.assert_array_equal(np.sort(first_a), a)
    np.testing.assert_array_equal(shuffle_arrays(a, random_state=1)[0], first_a)


def test_check_random_state_passes_generators_through() -> None:
    rng = np.random.default_rng(0)
    assert check_random_state(rng) is rng
    assert check_random_state(7).random() == np.random.default_rng(7).random()
