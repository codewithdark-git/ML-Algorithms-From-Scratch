"""
Exercise 6: Automatic Differentiation (Chapter 14, Hard).

Reimplement the chapter's Poisson PINN (u'' = -pi^2 sin(pi x), u(0) = u(1) = 0) with
PyTorch automatic differentiation for both the physics derivative u'' and the weight
gradients, and compare its training speed with the NumPy finite-difference version.

Three methods are timed on the same network and data:

* the chapter's NumPy method: finite differences in x and numerical_gradient
  for the weights (two loss evaluations per parameter per epoch);
* NumPy with finite differences in x but backpropagated weight gradients;
* PyTorch: exact u'' via autograd and loss.backward() for the weights.

PyTorch is optional. Without it the script times only the NumPy versions.
"""

from __future__ import annotations

import time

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
    """The chapter's method: finite differences in x *and* in the weights.

    Only a few epochs are run (one epoch costs two loss evaluations per parameter);
    the returned ``seconds_per_epoch`` is used to estimate a full run.
    """
    x_data, u_data, x_col = make_problem(seed=seed)
    nn = SimpleNN(layer_sizes, learning_rate=learning_rate, random_state=seed)

    def total_loss():
        return data_loss(nn, x_data, u_data) + physics_loss(nn, x_col, f)

    start = time.perf_counter()
    for _ in range(epochs):
        grad_w, grad_b = numerical_gradient(nn, total_loss)
        for i in range(len(nn.weights)):
            nn.weights[i] -= nn.learning_rate * grad_w[i]
            nn.biases[i] -= nn.learning_rate * grad_b[i]
    seconds = time.perf_counter() - start
    return {"nn": nn, "seconds_per_epoch": seconds / epochs, "loss": total_loss()}


def train_numpy_backprop(epochs=1500, layer_sizes=(1, 8, 1), learning_rate=0.005, seed=42):
    """Finite differences in x, exact (backpropagated) gradients in the weights."""
    x_data, u_data, x_col = make_problem(seed=seed)
    nn = SimpleNN(layer_sizes, learning_rate=learning_rate, random_state=seed)
    start = time.perf_counter()
    history = train_pinn(nn, x_data, u_data, x_col, f, epochs=epochs)
    seconds = time.perf_counter() - start
    return {
        "nn": nn,
        "history": history,
        "seconds_per_epoch": seconds / epochs,
        "mse": _test_mse(nn.forward),
    }


# ---------------------------------------------------------------------------
# PyTorch version: automatic differentiation for u'' and for the weight gradients
# ---------------------------------------------------------------------------


def torch_available():
    """True if PyTorch could be imported."""
    return torch is not None


def _require_torch():
    if torch is None:
        raise ImportError(
            "PyTorch is not installed; install the optional 'pinn' extra "
            "(pip install -e '.[pinn]') to run the autodiff version."
        )


def torch_model_from_numpy(nn):
    """A float64 torch MLP with exactly the same weights as the NumPy ``SimpleNN``."""
    _require_torch()
    layers = []
    for i, (w, b) in enumerate(zip(nn.weights, nn.biases)):
        linear = torch.nn.Linear(w.shape[0], w.shape[1], dtype=torch.float64)
        with torch.no_grad():
            linear.weight.copy_(torch.from_numpy(w.T.copy()))
            linear.bias.copy_(torch.from_numpy(b.ravel().copy()))
        layers.append(linear)
        if i < len(nn.weights) - 1:
            layers.append(torch.nn.Tanh())
    return torch.nn.Sequential(*layers)


def torch_second_derivative(model, x):
    """Exact u''(x) of a torch model via two passes of reverse-mode autodiff.

    ``create_graph=True`` keeps the derivative itself differentiable, so the loss
    built from it can be backpropagated to the weights.
    """
    _require_torch()
    x = x.detach().requires_grad_(True)
    u = model(x)
    (u_x,) = torch.autograd.grad(u.sum(), x, create_graph=True)
    (u_xx,) = torch.autograd.grad(u_x.sum(), x, create_graph=True)
    return u_xx


def train_torch_autodiff(
    epochs=1500, layer_sizes=(1, 8, 1), learning_rate=0.005, seed=42, threads=1
):
    """Train the same PINN with torch autograd and plain SGD (same update as NumPy).

    The model starts from the same weights as the NumPy versions, so the only
    differences are exact derivatives and the training speed.
    """
    _require_torch()
    torch.set_num_threads(threads)
    x_data, u_data, x_col = make_problem(seed=seed)
    model = torch_model_from_numpy(SimpleNN(layer_sizes, random_state=seed))
    xd, ud, xc = (torch.from_numpy(a) for a in (x_data, u_data, x_col))
    rhs = f(xc)
    opt = torch.optim.SGD(model.parameters(), lr=learning_rate)

    history = {"data": [], "physics": []}
    start = time.perf_counter()
    for _ in range(epochs):
        opt.zero_grad()
        d = torch.mean((model(xd) - ud) ** 2)
        p = torch.mean((torch_second_derivative(model, xc) - rhs) ** 2)
        (d + p).backward()
        opt.step()
        history["data"].append(d.item())
        history["physics"].append(p.item())
    seconds = time.perf_counter() - start

    def predict(x):
        with torch.no_grad():
            return model(torch.from_numpy(x)).numpy()

    return {
        "model": model,
        "history": history,
        "seconds_per_epoch": seconds / epochs,
        "mse": _test_mse(predict),
    }


def compare_training_speed(epochs=1500, numerical_epochs=3, layer_sizes=(1, 8, 1), seed=42):
    """Seconds per epoch (and full-run estimates) for the three training methods."""
    results = {
        "numpy numerical gradient": train_numpy_numerical(numerical_epochs, layer_sizes, seed=seed),
        "numpy backprop": train_numpy_backprop(epochs, layer_sizes, seed=seed),
    }
    if torch_available():
        results["torch autodiff"] = train_torch_autodiff(epochs, layer_sizes, seed=seed)
    for r in results.values():
        r["estimated_full_run_seconds"] = r["seconds_per_epoch"] * epochs
    return results


def main(epochs=1500, seed=42):
    print("Exercise 6: automatic differentiation vs finite differences (Poisson PINN)")
    print(f"20 collocation points, lr 0.005, {epochs} epochs")
    if not torch_available():
        print("PyTorch is not installed: only the NumPy versions are timed.")
    results = {}
    # The chapter's network (25 parameters) and a larger one (901 parameters).
    for layer_sizes, numerical_epochs in (((1, 8, 1), 20), ((1, 20, 20, 20, 1), 2)):
        runs = compare_training_speed(epochs, numerical_epochs, layer_sizes, seed)
        results[layer_sizes] = runs
        print(f"\nNetwork {list(layer_sizes)}")
        print(f"{'method':<26} {'ms/epoch':>10} {'full run (s)':>13} {'MSE':>10}")
        for name, r in runs.items():
            mse = f"{r['mse']:.2e}" if "mse" in r else "(few ep.)"
            print(
                f"{name:<26} {1000 * r['seconds_per_epoch']:>10.3f} "
                f"{r['estimated_full_run_seconds']:>13.1f} {mse:>10}"
            )
    print("\n(The numerical-gradient full run is extrapolated from a few timed epochs.)")
    return results


if __name__ == "__main__":
    main()
