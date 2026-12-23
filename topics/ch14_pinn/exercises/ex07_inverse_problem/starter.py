"""
Exercise 7 (extra, not in the book): Inverse Problem (Chapter 14) -- starter.

Estimate the unknown coefficient k in k u''(x) = -pi^2 sin(pi x), u(0) = u(1) = 0, from a
few measurements of u, by training the network weights and k together. The network, the
derivative and the Adam optimizer are provided; fill in the TODOs.

Run: python scripts/run_exercise.py --chapter 14 --exercise 7 --variant starter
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
    # TODO 1: evaluate exact_solution at n_observations evenly spaced points strictly inside
    #         (0, 1), add the noise, and put (0, 0) first and (1, 0) last. Return x_data and
    #         u_data, both of shape (n_observations + 2, 1).
    raise NotImplementedError("TODO 1: make the measurements")



def inverse_loss_and_gradients(nn, k, x_data, u_data, x_collocation, lambda_physics=1.0,
                               h=1e-4):
    """Return ``(data loss, physics loss, grad_w, grad_b, grad_k)``.

    The residual is r = k u'' - f, with u'' = (u(x + h) - 2 u(x) + u(x - h)) / h^2.
    """
    # TODO 2: stack the data points and the three shifted copies of the collocation points,
    #         run ``nn.forward_with_cache`` once, and give dLoss/dOutput to ``nn.backward``.
    #         For grad_k use dr/dk = u''. Remember lambda_physics.
    raise NotImplementedError("TODO 2: compute the losses and their gradients")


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
    """Train the network and k together. Return a dict with at least 'nn', 'k' and 'history'."""
    # TODO 3: keep k in an array of shape (1,), so that Adam can update it in place together
    #         with nn.weights and nn.biases.
    raise NotImplementedError("TODO 3: train the network and k together")


def main():
    try:
        x_data, u_data = make_observations()
        print(f"{len(x_data)} data points, largest u {u_data.max():.3f}")
        nn = SimpleNN([1, 10, 10, 1], random_state=42)
        x_collocation = np.linspace(0.0, 1.0, 20).reshape(-1, 1)
        d, p, *_ = inverse_loss_and_gradients(nn, 1.0, x_data, u_data, x_collocation)
        print(f"Before training: data loss {d:.4f}, physics loss {p:.4f}")
        for k_init in (1.0, 3.0):
            print(f"First guess {k_init}: k = {solve_inverse(k_init=k_init)['k']:.4f} (true value 2)")
        # TODO 4: repeat with noise_std=0.01 and with n_observations=0. Which data are
        #         needed to determine k?
    except NotImplementedError as exc:
        print(f"Starter stops here: {exc}")


if __name__ == "__main__":
    main()
