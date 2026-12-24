import numpy as np
import pytest

import ml_from_scratch


@pytest.mark.parametrize("equation", ["heat", "wave", "burgers"])
def test_data_helper_returns_points_in_the_unit_square(equation) -> None:
    X_data, y_data, X_physics = ml_from_scratch.create_pinn_data(
        equation, n_data=10, n_physics=25, random_state=0
    )
    assert X_data.shape == (10, 2)
    assert len(y_data) == 10
    assert X_physics.shape == (25, 2)
    assert np.all((X_physics >= 0) & (X_physics <= 1))


def test_heat_data_follow_the_exact_solution() -> None:
    X, y, _ = ml_from_scratch.create_pinn_data("heat", n_data=20, random_state=1)
    exact = np.sin(np.pi * X[:, 0]) * np.exp(-(np.pi**2) * X[:, 1])
    np.testing.assert_allclose(np.ravel(y), exact)


def test_poisson_network_learns_the_exact_solution_from_physics() -> None:
    """Only the two boundary values are given; the equation supplies the rest."""
    x = np.linspace(0, 1, 21)[:, None]
    model = ml_from_scratch.PoissonEquation1D(
        hidden_layer_sizes=(16,), learning_rate_init=0.01, max_iter=2000, random_state=0
    ).fit([[0.0], [1.0]], [0.0, 0.0], x)
    np.testing.assert_allclose(model.predict(x), np.sin(np.pi * x[:, 0]), atol=0.02)
    assert model.loss_history_[-1] < 1e-3 * model.loss_history_[0]


@pytest.mark.parametrize("solver", ["adam", "gd"])
def test_training_is_reproducible(solver) -> None:
    def train() -> np.ndarray:
        model = ml_from_scratch.PoissonEquation1D(
            hidden_layer_sizes=(8,), solver=solver, max_iter=20, random_state=3
        )
        return model.fit([[0.0], [1.0]], [0.0, 0.0], [[0.25], [0.5]]).predict([[0.3]])

    np.testing.assert_array_equal(train(), train())


@pytest.mark.parametrize(
    ("name", "settings"),
    [
        ("PoissonEquation1D", {}),
        ("HeatEquation1D", {"alpha": 0.7}),
        ("WaveEquation1D", {"c": 1.5}),
        ("BurgersEquation1D", {"nu": 0.3}),
    ],
)
def test_physics_gradient_matches_finite_differences(name, settings) -> None:
    model = getattr(ml_from_scratch, name)(
        hidden_layer_sizes=(4,), fd_step=1e-2, random_state=0, **settings
    )
    model.net = model._initialize_network()
    X = np.random.default_rng(1).random((6, model.n_inputs))
    _, grads = model._physics_loss_and_gradients(X)
    weights, step = model.net.coefs_[0], 1e-5
    for index in np.ndindex(weights.shape):
        original = weights[index]
        weights[index] = original + step
        up, _ = model._physics_loss_and_gradients(X)
        weights[index] = original - step
        down, _ = model._physics_loss_and_gradients(X)
        weights[index] = original
        candidates = [g[index] for g in grads if g.shape == weights.shape]
        assert candidates == [pytest.approx((up - down) / (2 * step), rel=1e-4, abs=1e-5)]


def test_wrong_input_width_and_unfitted_predict_are_rejected() -> None:
    model = ml_from_scratch.HeatEquation1D(max_iter=1)
    with pytest.raises(ValueError, match="column"):
        model.fit([[0.0]], [0.0], [[0.0, 0.0]])
    with pytest.raises(Exception, match="fit"):
        model.predict([[0.0, 0.0]])
