"""
Exercise 6: Automatic Differentiation (Chapter 14, Hard) -- starter.

Reimplement the chapter's Poisson PINN with PyTorch autograd (for u'' and for the
weight gradients) and compare its training speed with the NumPy finite-difference
versions. The chapter's NumPy code is provided; fill in the TODOs. PyTorch is
optional: without it, only the NumPy parts can run.

Run: python scripts/run_exercise.py --chapter 14 --exercise 6 --variant starter
"""

from __future__ import annotations

import time  # noqa: F401  (needed for the timing TODOs)

import numpy as np

try:  # PyTorch is optional (the 'pinn' extra); NumPy parts work without it.
    import torch
except ImportError:  # pragma: no cover - depends on the environment
    torch = None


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


def f(x):
    """Forcing term of the chapter's test problem (works for NumPy and torch inputs)."""
    return -(np.pi**2) * (torch.sin(np.pi * x) if _is_tensor(x) else np.sin(np.pi * x))


def exact_solution(x):
    """Exact solution u(x) = sin(pi x)."""
    return np.sin(np.pi * x)


def _is_tensor(x):
    return torch is not None and isinstance(x, torch.Tensor)


def make_problem(n_collocation=20, seed=42):
    """Boundary data and collocation points of the chapter's Poisson problem."""
    rng = np.random.default_rng(seed)
    x_data = np.array([[0.0], [1.0]])
    u_data = np.zeros((2, 1))
    x_collocation = rng.uniform(0.0, 1.0, (n_collocation, 1))
    return x_data, u_data, x_collocation


def _test_mse(predict):
    x_test = np.linspace(0.0, 1.0, 100).reshape(-1, 1)
    return float(np.mean((predict(x_test) - exact_solution(x_test)) ** 2))


# ---------------------------------------------------------------------------
# NumPy baselines
# ---------------------------------------------------------------------------


def train_numpy_numerical(epochs=3, layer_sizes=(1, 8, 1), learning_rate=0.005, seed=42):
    """Train a few epochs with ``numerical_gradient``; return 'nn', 'seconds_per_epoch', 'loss'."""
    # TODO: time the loop with time.perf_counter.
    raise NotImplementedError("TODO: train_numpy_numerical")


def train_numpy_backprop(epochs=1500, layer_sizes=(1, 8, 1), learning_rate=0.005, seed=42):
    """Train with ``train_pinn``; return 'nn', 'history', 'seconds_per_epoch', 'mse'."""
    # TODO
    raise NotImplementedError("TODO: train_numpy_backprop")


def torch_available():
    """True if PyTorch could be imported."""
    return torch is not None


def torch_model_from_numpy(nn):
    """Build a float64 torch.nn.Sequential (Linear + Tanh) with nn's weights copied in.

    Remember torch.nn.Linear stores weights as (out, in), i.e. the transpose.
    """
    # TODO
    raise NotImplementedError("TODO: torch_model_from_numpy")


def torch_second_derivative(model, x):
    """Exact u''(x) via torch.autograd.grad twice (create_graph=True both times)."""
    # TODO
    raise NotImplementedError("TODO: torch_second_derivative")


def train_torch_autodiff(
    epochs=1500, layer_sizes=(1, 8, 1), learning_rate=0.005, seed=42, threads=1
):
    """Train with torch.optim.SGD from the same initial weights as the NumPy version.

    Return 'model', 'history' ({'data': [...], 'physics': [...]}),
    'seconds_per_epoch' and 'mse'. Raise ImportError if torch is missing.
    """
    # TODO
    raise NotImplementedError("TODO: train_torch_autodiff")


def compare_training_speed(epochs=1500, numerical_epochs=3, layer_sizes=(1, 8, 1), seed=42):
    """Return {method name: result} for the available methods, each with an added
    'estimated_full_run_seconds' = seconds_per_epoch * epochs."""
    # TODO
    raise NotImplementedError("TODO: compare_training_speed")


def main():
    try:
        slow = train_numpy_numerical()["seconds_per_epoch"]
        print(f"Numerical gradient: {1000 * slow:.3f} ms/epoch")
        for sizes in ((1, 8, 1), (1, 20, 20, 20, 1)):
            print(sizes)
            for name, r in compare_training_speed(epochs=300, layer_sizes=sizes).items():
                print(f"  {name:<26} {1000 * r['seconds_per_epoch']:.3f} ms/epoch")
    except NotImplementedError as exc:
        print(f"Starter stops here: {exc}")


if __name__ == "__main__":
    main()
