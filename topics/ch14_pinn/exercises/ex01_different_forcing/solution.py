"""
Exercise 1: Different Forcing Function (Chapter 14, Easy).

Solve the 1-D Poisson problem u''(x) = f(x) on [0, 1] with a small physics-informed
neural network (PINN) for several forcing functions and boundary values, and check
that the network recovers each exact solution.

The network, the finite-difference second derivative and the loss functions follow
the chapter. One change keeps the run fast: instead of the chapter's
``numerical_gradient`` (two full loss evaluations per parameter), the training loop
backpropagates through the same finite-difference loss. Both give the gradient of
the same loss; ``numerical_gradient`` is kept so the tests can compare the two.
"""

from __future__ import annotations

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


def solve_poisson(
    f: Forcing,
    exact: Forcing,
    boundary_values=(0.0, 0.0),
    n_collocation=20,
    epochs=3000,
    layer_sizes=(1, 10, 10, 1),
    learning_rate=0.005,
    seed=42,
):
    """Train a PINN for u'' = f on [0, 1] with u(0), u(1) = ``boundary_values``.

    The chapter trains a [1, 8, 1] network for 1500 epochs at lr 0.005. The forcing
    terms here are gentler than -pi^2 sin(pi x), so the physics gradients are smaller
    and that setting leaves u = x(1 - x) short of convergence (MSE about 5e-3). The
    default here, 3000 epochs and two hidden layers, fits every case below.

    Returns a dict with the trained network, the loss history and the error
    against ``exact`` on 100 evenly spaced test points.
    """
    rng = np.random.default_rng(seed)
    x_data = np.array([[0.0], [1.0]])
    u_data = np.array([[boundary_values[0]], [boundary_values[1]]], dtype=float)
    x_collocation = rng.uniform(0.0, 1.0, (n_collocation, 1))

    nn = SimpleNN(layer_sizes, learning_rate=learning_rate, random_state=seed)
    history = train_pinn(nn, x_data, u_data, x_collocation, f, epochs=epochs)

    x_test = np.linspace(0.0, 1.0, 100).reshape(-1, 1)
    error = nn.forward(x_test) - exact(x_test)
    return {
        "nn": nn,
        "history": history,
        "mse": float(np.mean(error**2)),
        "max_error": float(np.max(np.abs(error))),
        "data_loss": history["data"][-1],
        "physics_loss": history["physics"][-1],
    }


def forcing_cases():
    """(name, f, exact, (u(0), u(1))) for each problem solved in ``main``."""
    return [
        (
            "f = -pi^2 sin(pi x)  -> u = sin(pi x)",
            lambda x: -np.pi**2 * np.sin(np.pi * x),
            lambda x: np.sin(np.pi * x),
            (0.0, 0.0),
        ),
        ("f = -2               -> u = x(1 - x)", lambda x: -2.0 + 0.0 * x, lambda x: x * (1 - x),
         (0.0, 0.0)),
        ("f = 6x               -> u = x^3 - x", lambda x: 6.0 * x, lambda x: x**3 - x, (0.0, 0.0)),
        ("f = 0, u(0)=1, u(1)=2 -> u = 1 + x", lambda x: 0.0 * x, lambda x: 1.0 + x, (1.0, 2.0)),
    ]


def main(epochs=3000, learning_rate=0.005, seed=42):
    print("Exercise 1: PINN with different forcing functions, u'' = f on [0, 1]")
    print(
        f"Network [1, 10, 10, 1], 20 collocation points, {epochs} epochs, lr {learning_rate}\n"
    )
    print(f"{'problem':<40} {'MSE':>10} {'max |err|':>10} {'physics':>10}")
    results = {}
    for name, f, exact, bc in forcing_cases():
        r = solve_poisson(f, exact, bc, epochs=epochs, learning_rate=learning_rate, seed=seed)
        results[name] = r
        print(f"{name:<40} {r['mse']:>10.2e} {r['max_error']:>10.2e} {r['physics_loss']:>10.2e}")
    return results


if __name__ == "__main__":
    main()
