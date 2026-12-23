"""
Exercise 4: Depth and Width Sweep (Chapter 14, Medium).

Train the chapter's Poisson PINN (u'' = -pi^2 sin(pi x), u(0) = u(1) = 0) with
different depths and widths, e.g. [1, 5, 1] and [1, 20, 20, 20, 1], and compare the
final physics residual and the error against sin(pi x) under the same training
budget. Training backpropagates through the finite-difference loss; the cost of the
chapter's numerical-gradient training is measured separately for each network.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

Forcing = Callable[[np.ndarray], np.ndarray]


class SimpleNN:
    """Fully connected network with tanh hidden layers and a linear output."""

    def __init__(self, layer_sizes, learning_rate=0.002, random_state=None):
        rng = np.random.default_rng(random_state)
        self.layer_sizes = list(layer_sizes)
        self.learning_rate = learning_rate
        self.weights = []
        self.biases = []
        for n_in, n_out in zip(self.layer_sizes[:-1], self.layer_sizes[1:]):
            # LeCun (fan-in) scaling suits tanh.
            self.weights.append(rng.standard_normal((n_in, n_out)) * np.sqrt(1.0 / n_in))
            self.biases.append(np.zeros((1, n_out)))

    def forward(self, X):
        """Network output for inputs ``X`` of shape (n, n_inputs)."""
        return self.forward_with_cache(X)[0]

    def forward_with_cache(self, X):
        """Output plus the input and hidden activations needed by ``backward``."""
        activations = [np.asarray(X, dtype=float)]
        a = activations[0]
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            a = np.tanh(a @ w + b)
            activations.append(a)
        return a @ self.weights[-1] + self.biases[-1], activations

    def backward(self, activations, grad_output):
        """Gradients of a loss w.r.t. weights and biases, given dLoss/dOutput."""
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
    return (nn.forward(x + h) - 2.0 * nn.forward(x) + nn.forward(x - h)) / h**2


def physics_residual(nn, x, f, h=1e-4):
    """Residual u''(x) - f(x); zero where the network satisfies the equation."""
    return second_derivative(nn, x, h) - f(x)


def data_loss(nn, x_data, u_data):
    """Mean squared error at the data (boundary) points."""
    return float(np.mean((nn.forward(x_data) - u_data) ** 2))


def physics_loss(nn, x_collocation, f, h=1e-4):
    """Mean squared physics residual over the collocation points."""
    return float(np.mean(physics_residual(nn, x_collocation, f, h) ** 2))


def loss_and_gradients(nn, x_data, u_data, x_collocation, f, lambda_physics=1.0, h=1e-4):
    """Data loss, physics loss and the gradient of ``data + lambda * physics``.

    All network evaluations (data points and the three shifted copies of the
    collocation points) go through one forward pass, so one backward pass gives the
    exact gradient of the finite-difference loss.
    """
    n_d, n_c = len(x_data), len(x_collocation)
    X = np.vstack([x_data, x_collocation + h, x_collocation, x_collocation - h])
    out, activations = nn.forward_with_cache(X)
    u_d = out[:n_d]
    u_plus = out[n_d : n_d + n_c]
    u_center = out[n_d + n_c : n_d + 2 * n_c]
    u_minus = out[n_d + 2 * n_c :]

    err = u_d - u_data
    residual = (u_plus - 2.0 * u_center + u_minus) / h**2 - f(x_collocation)
    d_loss = float(np.mean(err**2))
    p_loss = float(np.mean(residual**2))

    g_res = lambda_physics * 2.0 * residual / (n_c * h**2)
    grad_out = np.vstack([2.0 * err / n_d, g_res, -2.0 * g_res, g_res])
    grad_w, grad_b = nn.backward(activations, grad_out)
    return d_loss, p_loss, grad_w, grad_b


def numerical_gradient(nn, loss_function, epsilon=1e-5):
    """The chapter's central-difference gradient over every weight and bias (slow)."""
    grads = []
    for params in (nn.weights, nn.biases):
        layer_grads = []
        for p in params:
            g = np.zeros_like(p)
            for idx in np.ndindex(p.shape):
                original = p[idx]
                p[idx] = original + epsilon
                loss_plus = loss_function()
                p[idx] = original - epsilon
                loss_minus = loss_function()
                p[idx] = original
                g[idx] = (loss_plus - loss_minus) / (2.0 * epsilon)
            layer_grads.append(g)
        grads.append(layer_grads)
    return grads[0], grads[1]


def train_pinn(nn, x_data, u_data, x_collocation, f, epochs=1500, lambda_physics=1.0):
    """Plain gradient descent on data_loss + lambda * physics_loss."""
    history = {"total": [], "data": [], "physics": []}
    for _ in range(epochs):
        d, p, grad_w, grad_b = loss_and_gradients(
            nn, x_data, u_data, x_collocation, f, lambda_physics
        )
        for i in range(len(nn.weights)):
            nn.weights[i] -= nn.learning_rate * grad_w[i]
            nn.biases[i] -= nn.learning_rate * grad_b[i]
        history["data"].append(d)
        history["physics"].append(p)
        history["total"].append(d + lambda_physics * p)
    return history


DEFAULT_ARCHITECTURES = (
    (1, 5, 1),
    (1, 8, 1),  # the chapter's network
    (1, 20, 1),
    (1, 10, 10, 1),
    (1, 20, 20, 20, 1),
    (1, 10, 10, 10, 10, 1),
)


def f(x):
    """Forcing term of the chapter's test problem."""
    return -np.pi**2 * np.sin(np.pi * x)


def exact_solution(x):
    """Exact solution u(x) = sin(pi x)."""
    return np.sin(np.pi * x)


def count_parameters(layer_sizes):
    """Number of weights plus biases of a fully connected network."""
    return int(sum((n_in + 1) * n_out for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:])))


def train_architecture(layer_sizes, epochs=1500, learning_rate=0.005, n_collocation=20, seed=42):
    """Train the chapter's Poisson PINN with the given layer sizes.

    Besides the errors, this times one call of the chapter's ``numerical_gradient``
    to estimate how long an epoch would take with numerical-gradient training,
    whose cost grows with the number of parameters.
    """
    rng = np.random.default_rng(seed)
    x_data = np.array([[0.0], [1.0]])
    u_data = np.zeros((2, 1))
    x_collocation = rng.uniform(0.0, 1.0, (n_collocation, 1))

    nn = SimpleNN(layer_sizes, learning_rate=learning_rate, random_state=seed)

    def total_loss():
        return data_loss(nn, x_data, u_data) + physics_loss(nn, x_collocation, f)

    start = time.perf_counter()
    numerical_gradient(nn, total_loss)
    numerical_epoch_seconds = time.perf_counter() - start

    start = time.perf_counter()
    history = train_pinn(nn, x_data, u_data, x_collocation, f, epochs=epochs)
    train_seconds = time.perf_counter() - start

    x_test = np.linspace(0.0, 1.0, 100).reshape(-1, 1)
    error = nn.forward(x_test) - exact_solution(x_test)
    return {
        "layer_sizes": tuple(layer_sizes),
        "n_parameters": count_parameters(layer_sizes),
        "mse": float(np.mean(error**2)),
        "physics_loss": history["physics"][-1],
        "dense_physics_loss": physics_loss(nn, x_test, f),
        "train_seconds": train_seconds,
        "numerical_epoch_seconds": numerical_epoch_seconds,
        "history": history,
    }


def sweep(architectures=DEFAULT_ARCHITECTURES, epochs=1500, seed=42):
    """Train every architecture with the same data, seed and budget."""
    return [train_architecture(sizes, epochs=epochs, seed=seed) for sizes in architectures]


def main(architectures=DEFAULT_ARCHITECTURES, epochs=1500, seed=42):
    print("Exercise 4: depth and width sweep for the Poisson PINN")
    print(f"lr 0.005, {epochs} epochs, 20 collocation points, seed {seed}\n")
    header = (
        f"{'layers':<22} {'params':>6} {'MSE':>10} {'physics':>10} "
        f"{'backprop s':>10} {'num-grad s/epoch':>16}"
    )
    print(header)
    results = sweep(architectures, epochs, seed)
    for r in results:
        print(
            f"{str(list(r['layer_sizes'])):<22} {r['n_parameters']:>6} {r['mse']:>10.2e} "
            f"{r['physics_loss']:>10.2e} {r['train_seconds']:>10.2f} "
            f"{r['numerical_epoch_seconds']:>16.4f}"
        )
    best = min(results, key=lambda r: r["mse"])
    print(f"\nLowest MSE: {list(best['layer_sizes'])} ({best['mse']:.2e}).")
    print(
        f"Numerical-gradient training for {epochs} epochs would take roughly "
        + ", ".join(
            f"{list(r['layer_sizes'])}: {r['numerical_epoch_seconds'] * epochs:.0f} s"
            for r in results
        )
    )
    return results


if __name__ == "__main__":
    main()
