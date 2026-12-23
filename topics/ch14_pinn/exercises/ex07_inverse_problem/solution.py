"""
Exercise 7 (extra, not in the book): Inverse Problem (Chapter 14).

Use a PINN to *estimate* an unknown physical coefficient. The data obey
k u''(x) = -pi^2 sin(pi x) on [0, 1] with u(0) = u(1) = 0, so u = sin(pi x) / k.
Given a few measurements of u, train the network weights and k together on
data loss + lambda * physics loss and recover k (true value 2).

Two choices differ from the chapter. lambda is 0.01, because the residual k u'' - f is
about pi^2 = 10 times larger than u, so its square would drown the measurements. And Adam
replaces plain gradient descent. With lambda 1 and plain gradient descent, k is still at
2.04 (first guess 1) or 2.93 (first guess 3) after 10,000 epochs.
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


def f(x):
    """Known source term of k u'' = f."""
    return -np.pi**2 * np.sin(np.pi * x)


def exact_solution(x, k):
    """Exact solution of k u'' = -pi^2 sin(pi x), u(0) = u(1) = 0: sin(pi x) / k."""
    return np.sin(np.pi * x) / k


def make_observations(k_true=2.0, n_observations=8, noise_std=0.0, seed=42):
    """Boundary values plus ``n_observations`` interior measurements of u.

    Interior points are evenly spaced in (0, 1); Gaussian noise of ``noise_std`` is
    added to the interior measurements only.
    """
    rng = np.random.default_rng(seed)
    x_obs = np.linspace(0.0, 1.0, n_observations + 2)[1:-1].reshape(-1, 1)
    u_obs = exact_solution(x_obs, k_true) + noise_std * rng.standard_normal(x_obs.shape)
    x_data = np.vstack([[[0.0]], x_obs, [[1.0]]])
    u_data = np.vstack([[[0.0]], u_obs, [[0.0]]])
    return x_data, u_data


def inverse_loss_and_gradients(nn, k, x_data, u_data, x_collocation, lambda_physics=1.0,
                               h=1e-4):
    """Losses and gradients w.r.t. the weights *and* the unknown coefficient ``k``.

    Residual r = k u'' - f. Because r is linear in k, dr/dk = u'', so
    d(physics loss)/dk = mean(2 r u''). The network gradient is the forward
    problem's, with the stencil weights scaled by k.
    """
    n_d, n_c = len(x_data), len(x_collocation)
    X = np.vstack([x_data, x_collocation + h, x_collocation, x_collocation - h])
    out, activations = nn.forward_with_cache(X)
    u_d = out[:n_d]
    u_plus = out[n_d : n_d + n_c]
    u_center = out[n_d + n_c : n_d + 2 * n_c]
    u_minus = out[n_d + 2 * n_c :]

    err = u_d - u_data
    u_xx = (u_plus - 2.0 * u_center + u_minus) / h**2
    residual = k * u_xx - f(x_collocation)
    d_loss = float(np.mean(err**2))
    p_loss = float(np.mean(residual**2))

    g_res = lambda_physics * 2.0 * residual / n_c
    grad_k = float(np.sum(g_res * u_xx))
    g_out = g_res * k / h**2
    grad_out = np.vstack([2.0 * err / n_d, g_out, -2.0 * g_out, g_out])
    grad_w, grad_b = nn.backward(activations, grad_out)
    return d_loss, p_loss, grad_w, grad_b, grad_k


class Adam:
    """Adam optimizer for a list of parameter arrays (updated in place)."""

    def __init__(self, params, learning_rate=0.01, beta1=0.9, beta2=0.999, eps=1e-8):
        self.params = params
        self.learning_rate = learning_rate
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads):
        self.t += 1
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m *= self.beta1
            m += (1.0 - self.beta1) * g
            v *= self.beta2
            v += (1.0 - self.beta2) * g * g
            m_hat = m / (1.0 - self.beta1**self.t)
            v_hat = v / (1.0 - self.beta2**self.t)
            p -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.eps)


def solve_inverse(k_true=2.0, k_init=1.0, n_observations=8, noise_std=0.0, n_collocation=20,
                  epochs=3000, learning_rate=0.005, lambda_physics=0.01,
                  layer_sizes=(1, 10, 10, 1), seed=42):
    """Recover the coefficient k of k u'' = f from sparse measurements of u.

    The network weights and k are updated together by Adam on
    data loss + lambda_physics * physics loss.
    """
    if k_init <= 0:
        raise ValueError(f"k_init must be positive, got {k_init}")
    rng = np.random.default_rng(seed)
    x_data, u_data = make_observations(k_true, n_observations, noise_std, seed)
    x_collocation = rng.uniform(0.0, 1.0, (n_collocation, 1))
    nn = SimpleNN(layer_sizes, random_state=seed)

    k = np.array([float(k_init)])  # an array, so that Adam can update it in place
    adam = Adam(nn.weights + nn.biases + [k], learning_rate)
    history = {"data": [], "physics": [], "k": []}
    for _ in range(epochs):
        d, p, grad_w, grad_b, grad_k = inverse_loss_and_gradients(
            nn, k.item(), x_data, u_data, x_collocation, lambda_physics
        )
        adam.step(grad_w + grad_b + [np.array([grad_k])])
        history["data"].append(d)
        history["physics"].append(p)
        history["k"].append(k.item())

    x_test = np.linspace(0.0, 1.0, 100).reshape(-1, 1)
    error = nn.forward(x_test) - exact_solution(x_test, k_true)
    return {
        "nn": nn,
        "k": k.item(),
        "k_true": k_true,
        "relative_error": abs(k.item() - k_true) / k_true,
        "history": history,
        "mse": float(np.mean(error**2)),
    }


def main(epochs=3000, seed=42):
    print("Exercise 7 (extra): inverse problem, learn k in k u'' = -pi^2 sin(pi x)")
    print(f"true k = 2.0, {epochs} epochs of Adam, lr 0.005, lambda 0.01\n")
    settings = [
        ("8 exact measurements", {"n_observations": 8, "noise_std": 0.0}),
        ("8 measurements, noise 0.01", {"n_observations": 8, "noise_std": 0.01}),
        ("boundary values only", {"n_observations": 0, "noise_std": 0.0}),
    ]
    results = {}
    print(f"{'data':<28} {'first guess':>11} {'k estimate':>10} {'rel. err':>9} {'u MSE':>10}")
    for name, kwargs in settings:
        for k_init in (1.0, 3.0):
            r = solve_inverse(k_init=k_init, epochs=epochs, seed=seed, **kwargs)
            results[name, k_init] = r
            print(
                f"{name:<28} {k_init:>11} {r['k']:>10.4f} {100 * r['relative_error']:>8.2f}% "
                f"{r['mse']:>10.2e}"
            )
    print(
        "\nWith boundary values only, u = sin(pi x) / k fits the data and the equation for"
        "\nevery k, so the estimate depends on the first guess. The measurements inside the"
        "\ninterval are what determines k."
    )
    return results


if __name__ == "__main__":
    main()
