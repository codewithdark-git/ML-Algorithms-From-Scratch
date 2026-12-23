"""
Exercise 5: Heat Equation (Chapter 14, Hard) -- starter.

Give the PINN a time input (x, t) and train it on u_t = alpha u_xx on [0, 1] x [0, 1]
with u(x, 0) = sin(pi x) and u(0, t) = u(1, t) = 0. The network, the data sampler
and an Adam optimizer are provided; fill in the TODOs.

Run: python scripts/run_exercise.py --chapter 14 --exercise 5 --variant starter
"""

from __future__ import annotations

import numpy as np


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


def heat_exact(x, t, alpha=0.1):
    """Exact solution exp(-alpha pi^2 t) sin(pi x)."""
    # TODO
    raise NotImplementedError("TODO: heat_exact")


def heat_residual(nn, xt, alpha=0.1, h=1e-3):
    """Residual u_t - alpha u_xx at points ``xt`` (columns x, t).

    Use a central difference in t and the second difference in x.
    """
    # TODO
    raise NotImplementedError("TODO: heat_residual")


def heat_loss_and_gradients(nn, xt_data, u_data, xt_collocation, alpha=0.1,
                            lambda_physics=1.0, h=1e-3):
    """Return (data_loss, physics_loss, grad_w, grad_b).

    Hint: the residual is a weighted sum of the network at five shifted copies of
    each collocation point ((x, t +- h) and (x +- h, t), (x, t)). Stack the data
    points and the five copies, run one forward pass, and give ``nn.backward`` the
    stencil weight times 2 * residual / n for each copy.
    """
    # TODO
    raise NotImplementedError("TODO: heat_loss_and_gradients")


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


def make_heat_data(n_initial=20, n_boundary=10, n_collocation=100, t_max=1.0, seed=42):
    """Initial-condition, boundary and collocation points on [0, 1] x [0, t_max].

    Data: u(x, 0) = sin(pi x) at ``n_initial`` points and u(0, t) = u(1, t) = 0 at
    ``n_boundary`` times on each side. Collocation points are uniform in space-time.
    """
    rng = np.random.default_rng(seed)
    x0 = np.linspace(0.0, 1.0, n_initial).reshape(-1, 1)
    initial = np.hstack([x0, np.zeros_like(x0)])
    tb = np.linspace(0.0, t_max, n_boundary).reshape(-1, 1)
    left = np.hstack([np.zeros_like(tb), tb])
    right = np.hstack([np.ones_like(tb), tb])
    xt_data = np.vstack([initial, left, right])
    u_data = np.vstack([np.sin(np.pi * x0), np.zeros((2 * n_boundary, 1))])
    xt_collocation = np.column_stack(
        [rng.uniform(0.0, 1.0, n_collocation), rng.uniform(0.0, t_max, n_collocation)]
    )
    return xt_data, u_data, xt_collocation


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


def solve_heat(alpha=0.1, epochs=2000, learning_rate=0.01, optimizer="adam",
               layer_sizes=(2, 16, 16, 1), n_collocation=100, t_max=1.0, seed=42):
    """Train the space-time PINN with "adam" or "gd" (else ValueError).

    Return a dict with 'nn', 'history', 'alpha', and 'mse', 'max_error',
    'physics_loss' on a 41 x 21 grid over [0, 1] x [0, t_max].
    """
    # TODO
    raise NotImplementedError("TODO: solve_heat")


def main():
    try:
        print("Exact u(0.5, 1):", heat_exact(0.5, 1.0))
        nn = SimpleNN([2, 16, 16, 1], random_state=42)
        residual = heat_residual(nn, np.array([[0.5, 0.5]]))
        print("Residual of the untrained network:", np.ravel(residual))
        r = solve_heat()
        print(f"MSE vs exact: {r['mse']:.2e}")
    except NotImplementedError as exc:
        print(f"Starter stops here: {exc}")


if __name__ == "__main__":
    main()
