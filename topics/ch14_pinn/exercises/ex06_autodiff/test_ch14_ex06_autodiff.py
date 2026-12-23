"""Tests for Chapter 14, Exercise 6: Automatic Differentiation."""

import numpy as np
import pytest


def test_backprop_matches_numerical_gradient(solution) -> None:
    x_data, u_data, x_col = solution.make_problem(n_collocation=6, seed=0)
    nn = solution.SimpleNN([1, 4, 4, 1], random_state=0)
    _, _, grad_w, grad_b = solution.loss_and_gradients(nn, x_data, u_data, x_col, solution.f)
    num_w, num_b = solution.numerical_gradient(
        nn,
        lambda: solution.data_loss(nn, x_data, u_data)
        + solution.physics_loss(nn, x_col, solution.f),
    )
    for analytic, numeric in zip(grad_w + grad_b, num_w + num_b):
        scale = np.max(np.abs(numeric)) + 1e-8
        assert np.max(np.abs(analytic - numeric)) / scale < 1e-2


def test_numerical_gradient_is_much_slower_than_backprop(solution) -> None:
    sizes = (1, 10, 10, 1)
    slow = solution.train_numpy_numerical(epochs=1, layer_sizes=sizes, seed=0)
    fast = solution.train_numpy_backprop(epochs=50, layer_sizes=sizes, seed=0)
    assert slow["seconds_per_epoch"] > 10 * fast["seconds_per_epoch"]


def test_comparison_without_torch_skips_torch(solution, monkeypatch) -> None:
    monkeypatch.setattr(solution, "torch", None)
    assert not solution.torch_available()
    with pytest.raises(ImportError):
        solution.train_torch_autodiff(epochs=1)
    results = solution.compare_training_speed(epochs=20, numerical_epochs=1, seed=0)
    assert set(results) == {"numpy numerical gradient", "numpy backprop"}


def test_torch_second_derivative_matches_finite_difference(solution) -> None:
    torch = pytest.importorskip("torch")
    nn = solution.SimpleNN([1, 10, 10, 1], random_state=3)
    model = solution.torch_model_from_numpy(nn)
    x = np.linspace(0.0, 1.0, 25).reshape(-1, 1)
    with torch.no_grad():
        np.testing.assert_allclose(model(torch.from_numpy(x)).numpy(), nn.forward(x), atol=1e-12)
    exact = solution.torch_second_derivative(model, torch.from_numpy(x)).detach().numpy()
    np.testing.assert_allclose(exact, solution.second_derivative(nn, x), atol=1e-3)


def test_torch_training_tracks_numpy_training(solution) -> None:
    pytest.importorskip("torch")
    numpy_run = solution.train_numpy_backprop(epochs=300, seed=42)
    torch_run = solution.train_torch_autodiff(epochs=300, seed=42)
    # Same start, same update rule, gradients that agree to finite-difference accuracy.
    np.testing.assert_allclose(
        torch_run["history"]["physics"][-1], numpy_run["history"]["physics"][-1], rtol=1e-2
    )
    assert torch_run["history"]["physics"][-1] < torch_run["history"]["physics"][0] / 10


def test_starter_is_importable(starter) -> None:
    assert starter.__doc__


@pytest.mark.slow
def test_main_runs_end_to_end(solution) -> None:
    chapter = solution.main()[(1, 8, 1)]
    # Experiment 1 in Chapter 14 prints an MSE of 0.000071 for this network.
    assert chapter["numpy backprop"]["mse"] == pytest.approx(7.1e-5, rel=0.05)
    if "torch autodiff" in chapter:
        assert chapter["torch autodiff"]["mse"] == pytest.approx(7.1e-5, rel=0.05)
