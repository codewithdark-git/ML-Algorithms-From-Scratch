import numpy as np
import pytest

from ml_from_scratch.optimization import (
    MomentumOptimizer,
    batch_gradient_descent,
    gradient_descent,
    learning_rate_schedule,
    stochastic_gradient_descent,
)


def least_squares(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(np.column_stack((np.ones(len(X)), X)), y, rcond=None)[0]


def test_batch_descent_reaches_least_squares(linear_data) -> None:
    X, y = linear_data
    weights, cost = batch_gradient_descent(X, y, learning_rate=0.1, n_iters=500)
    np.testing.assert_allclose(weights, least_squares(X, y), atol=1e-8)
    assert np.all(np.diff(cost) <= 1e-12)


def test_first_step_matches_hand_computed_gradient() -> None:
    # w = 0, so the gradient is -X^T y / n = -[mean(y), mean(x * y)] = -[3, 7].
    weights, cost = batch_gradient_descent(
        np.array([[1.0], [3.0]]), np.array([2.0, 4.0]), learning_rate=0.1, n_iters=1
    )
    np.testing.assert_allclose(weights, [0.3, 0.7])
    assert cost == [pytest.approx((4 + 16) / 4)]


@pytest.mark.parametrize("batch_size", [1, 16])
def test_stochastic_variants_approach_least_squares(linear_data, batch_size) -> None:
    X, y = linear_data
    weights, _ = gradient_descent(
        X, y, learning_rate=0.01, n_iters=60, batch_size=batch_size, random_state=0
    )
    assert np.linalg.norm(weights - least_squares(X, y)) < 0.1


def test_same_seed_gives_same_weights(linear_data) -> None:
    X, y = linear_data
    runs = [stochastic_gradient_descent(X, y, n_epochs=3, random_state=s)[0] for s in (5, 5, 6)]
    np.testing.assert_array_equal(runs[0], runs[1])
    assert not np.array_equal(runs[0], runs[2])


def test_shuffling_keeps_rows_and_targets_paired() -> None:
    # The data are exactly linear: any mix-up between X and y would leave an error.
    X = np.linspace(-1, 1, 20).reshape(-1, 1)
    weights, _ = stochastic_gradient_descent(
        X, 1 + 2 * X[:, 0], learning_rate=0.1, n_epochs=200, random_state=0
    )
    np.testing.assert_allclose(weights, [1.0, 2.0], atol=1e-8)


def test_momentum_reaches_least_squares(linear_data) -> None:
    X, y = linear_data
    model = MomentumOptimizer(learning_rate=0.01, n_epochs=300, batch_size=len(y)).fit(X, y)
    np.testing.assert_allclose(model.weights, least_squares(X, y), atol=1e-4)


@pytest.mark.parametrize(
    ("schedule", "expected"),
    [
        ("constant", 0.1),
        ("step", 0.1 * 0.1**2),
        ("exponential", 0.1 * np.exp(-2.0)),
        ("inverse_time", 0.1 / 3),
        ("cosine", 0.1 * 0.5 * (1 + np.cos(0.2 * np.pi))),
    ],
)
def test_learning_rate_schedules_at_epoch_20(schedule, expected) -> None:
    assert learning_rate_schedule(0.1, schedule, epoch=20) == pytest.approx(expected)


def test_unknown_schedule_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown schedule"):
        learning_rate_schedule(0.1, "magic")  # type: ignore[arg-type]


@pytest.mark.parametrize("batch_size", [None, 1, 2])
def test_rows_of_x_and_y_must_match(batch_size) -> None:
    with pytest.raises(ValueError, match="same number of samples"):
        gradient_descent(np.zeros((3, 1)), np.zeros(5), n_iters=1, batch_size=batch_size)
