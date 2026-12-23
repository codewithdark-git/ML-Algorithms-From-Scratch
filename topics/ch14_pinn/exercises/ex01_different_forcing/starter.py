"""
Exercise 1: Different Forcing Function (Chapter 14, Easy) -- starter.

Solve u''(x) = f(x) on [0, 1] with a small PINN for several forcing functions and
boundary values. The network class and the gradient helpers are provided; fill in
the TODOs (the finite-difference derivative, the losses and the solver).

Run: python scripts/run_exercise.py --chapter 14 --exercise 1 --variant starter
"""

from __future__ import annotations

import numpy as np


class SimpleNN:
    """Fully connected network with tanh hidden layers and a linear output (provided)."""

    def __init__(self, layer_sizes, learning_rate=0.002, random_state=None):
        rng = np.random.default_rng(random_state)
        self.layer_sizes = list(layer_sizes)
        self.learning_rate = learning_rate
        self.weights = []
        self.biases = []
        for n_in, n_out in zip(self.layer_sizes[:-1], self.layer_sizes[1:]):
            self.weights.append(rng.standard_normal((n_in, n_out)) * np.sqrt(1.0 / n_in))
            self.biases.append(np.zeros((1, n_out)))

    def forward(self, X):
        return self.forward_with_cache(X)[0]

    def forward_with_cache(self, X):
        activations = [np.asarray(X, dtype=float)]
        a = activations[0]
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            a = np.tanh(a @ w + b)
            activations.append(a)
        return a @ self.weights[-1] + self.biases[-1], activations

    def backward(self, activations, grad_output):
        """Gradients w.r.t. weights and biases, given dLoss/dOutput for every input row."""
        grad_w = [np.empty(0)] * len(self.weights)
        grad_b = [np.empty(0)] * len(self.biases)
        delta = grad_output
        for i in range(len(self.weights) - 1, -1, -1):
            grad_w[i] = activations[i].T @ delta
            grad_b[i] = delta.sum(axis=0, keepdims=True)
            if i > 0:
                delta = (delta @ self.weights[i].T) * (1.0 - activations[i] ** 2)
        return grad_w, grad_b


def second_derivative(nn, x, h=1e-4):
    """Central-difference estimate of u''(x) for the network output."""
    # TODO: combine nn.forward at x + h, x and x - h.
    raise NotImplementedError("TODO: second_derivative")


def physics_residual(nn, x, f, h=1e-4):
    """Residual u''(x) - f(x)."""
    # TODO
    raise NotImplementedError("TODO: physics_residual")


def data_loss(nn, x_data, u_data):
    """Mean squared error at the boundary points."""
    # TODO
    raise NotImplementedError("TODO: data_loss")


def physics_loss(nn, x_collocation, f, h=1e-4):
    """Mean squared residual over the collocation points."""
    # TODO
    raise NotImplementedError("TODO: physics_loss")


def loss_and_gradients(nn, x_data, u_data, x_collocation, f, lambda_physics=1.0, h=1e-4):
    """Return (data_loss, physics_loss, grad_w, grad_b) for data + lambda * physics.

    Hint: stack x_data, x_collocation + h, x_collocation and x_collocation - h into
    one input array, run ``nn.forward_with_cache`` once, work out dLoss/dOutput for
    each row (the residual's chain rule gives weights 1, -2, 1 divided by h^2), and
    pass it to ``nn.backward``.
    """
    # TODO
    raise NotImplementedError("TODO: loss_and_gradients")


def numerical_gradient(nn, loss_function, epsilon=1e-5):
    """The chapter's slow central-difference gradient, useful to check your backprop."""
    # TODO: perturb every weight and bias by +/- epsilon.
    raise NotImplementedError("TODO: numerical_gradient")


def train_pinn(nn, x_data, u_data, x_collocation, f, epochs=1500, lambda_physics=1.0):
    """Gradient descent; return {'total': [...], 'data': [...], 'physics': [...]}."""
    # TODO
    raise NotImplementedError("TODO: train_pinn")


def solve_poisson(
    f,
    exact,
    boundary_values=(0.0, 0.0),
    n_collocation=20,
    epochs=3000,
    layer_sizes=(1, 10, 10, 1),
    learning_rate=0.005,
    seed=42,
):
    """Train a PINN for u'' = f with the given boundary values.

    Return a dict with keys 'nn', 'history', 'mse', 'max_error', 'data_loss' and
    'physics_loss' (errors measured on 100 evenly spaced points against ``exact``).
    Draw collocation points with ``np.random.default_rng(seed)``.
    """
    # TODO
    raise NotImplementedError("TODO: solve_poisson")


def forcing_cases():
    """(name, f, exact, (u(0), u(1))) for each problem (provided)."""
    return [
        ("f = -pi^2 sin(pi x)", lambda x: -np.pi**2 * np.sin(np.pi * x),
         lambda x: np.sin(np.pi * x), (0.0, 0.0)),
        ("f = -2", lambda x: -2.0 + 0.0 * x, lambda x: x * (1 - x), (0.0, 0.0)),
        ("f = 6x", lambda x: 6.0 * x, lambda x: x**3 - x, (0.0, 0.0)),
        ("f = 0, u(0)=1, u(1)=2", lambda x: 0.0 * x, lambda x: 1.0 + x, (1.0, 2.0)),
    ]


def main():
    try:
        nn = SimpleNN([1, 10, 10, 1], random_state=42)
        x = np.array([[0.25], [0.75]])
        print("u'' of the untrained network:", np.ravel(second_derivative(nn, x)))
        for name, f, exact, bc in forcing_cases():
            r = solve_poisson(f, exact, bc)
            print(f"{name:<25} MSE={r['mse']:.2e}")
    except NotImplementedError as exc:
        print(f"Starter stops here: {exc}")


if __name__ == "__main__":
    main()
