"""
Exercise 5: Heat Equation (Chapter 14, Hard).

Give the PINN a time input, so it maps (x, t) to u, and train it on the heat
equation u_t = alpha u_xx on [0, 1] x [0, 1] with initial temperature
u(x, 0) = sin(pi x) and cold ends u(0, t) = u(1, t) = 0. The exact solution is
u = exp(-alpha pi^2 t) sin(pi x).

Derivatives are finite differences of the network output as in the chapter (central
in t, second difference in x); training backpropagates through that loss and uses
Adam, because plain gradient descent converges too slowly in two dimensions.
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
    """Exact solution u = exp(-alpha pi^2 t) sin(pi x) for u(x, 0) = sin(pi x)."""
    return np.exp(-alpha * np.pi**2 * t) * np.sin(np.pi * x)


def heat_residual(nn, xt, alpha=0.1, h=1e-3):
    """Residual u_t - alpha u_xx at points ``xt`` of shape (n, 2) = columns (x, t).

    u_t uses a central difference in t, u_xx the chapter's second difference in x.
    """
    dx = np.array([[h, 0.0]])
    dt = np.array([[0.0, h]])
    u_t = (nn.forward(xt + dt) - nn.forward(xt - dt)) / (2.0 * h)
    u_xx = (nn.forward(xt + dx) - 2.0 * nn.forward(xt) + nn.forward(xt - dx)) / h**2
    return u_t - alpha * u_xx


def heat_loss_and_gradients(nn, xt_data, u_data, xt_collocation, alpha=0.1,
                            lambda_physics=1.0, h=1e-3):
    """Data loss, physics loss and gradients for the heat equation.

    The residual is a weighted sum of the network at five shifted copies of each
    collocation point, so dResidual/dOutput is just the list of stencil weights.
    """
    dx = np.array([[h, 0.0]])
    dt = np.array([[0.0, h]])
    # (shift, weight of u(xt + shift) in the residual u_t - alpha u_xx)
    stencil = [
        (dt, 1.0 / (2.0 * h)),
        (-dt, -1.0 / (2.0 * h)),
        (dx, -alpha / h**2),
        (np.zeros((1, 2)), 2.0 * alpha / h**2),
        (-dx, -alpha / h**2),
    ]
    n_d, n_c = len(xt_data), len(xt_collocation)
    X = np.vstack([xt_data] + [xt_collocation + shift for shift, _ in stencil])
    out, activations = nn.forward_with_cache(X)
    err = out[:n_d] - u_data
    blocks = [out[n_d + j * n_c : n_d + (j + 1) * n_c] for j in range(len(stencil))]
    residual = sum(w * block for (_, w), block in zip(stencil, blocks))

    d_loss = float(np.mean(err**2))
    p_loss = float(np.mean(residual**2))
    g_res = lambda_physics * 2.0 * residual / n_c
    grad_out = np.vstack([2.0 * err / n_d] + [w * g_res for _, w in stencil])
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
    """Train a space-time PINN for u_t = alpha u_xx and compare with the exact solution.

    ``optimizer`` is "adam" (default) or "gd" (the chapter's plain gradient descent).
    With 2-D inputs and 40 data points the loss surface is harder than in the 1-D
    problem: plain gradient descent at lr 0.01 is still far off after 2000 epochs
    (MSE about 1e-2), while Adam reaches about 1e-5 in the same number of steps.
    """
    xt_data, u_data, xt_col = make_heat_data(n_collocation=n_collocation, t_max=t_max, seed=seed)
    nn = SimpleNN(layer_sizes, learning_rate=learning_rate, random_state=seed)
    if optimizer not in ("adam", "gd"):
        raise ValueError(f"optimizer must be 'adam' or 'gd', got {optimizer!r}")
    adam = Adam(nn.weights + nn.biases, learning_rate) if optimizer == "adam" else None
    history = {"data": [], "physics": []}
    for _ in range(epochs):
        d, p, grad_w, grad_b = heat_loss_and_gradients(nn, xt_data, u_data, xt_col, alpha)
        if adam is not None:
            adam.step(grad_w + grad_b)
        else:
            for i in range(len(nn.weights)):
                nn.weights[i] -= nn.learning_rate * grad_w[i]
                nn.biases[i] -= nn.learning_rate * grad_b[i]
        history["data"].append(d)
        history["physics"].append(p)

    xg, tg = np.meshgrid(np.linspace(0, 1, 41), np.linspace(0, t_max, 21))
    xt_test = np.column_stack([xg.ravel(), tg.ravel()])
    u_true = heat_exact(xt_test[:, :1], xt_test[:, 1:], alpha)
    error = nn.forward(xt_test) - u_true
    return {
        "nn": nn,
        "history": history,
        "alpha": alpha,
        "mse": float(np.mean(error**2)),
        "max_error": float(np.max(np.abs(error))),
        "physics_loss": float(np.mean(heat_residual(nn, xt_test, alpha) ** 2)),
    }


def main(alpha=0.1, epochs=2000, seed=42):
    print("Exercise 5: PINN for the heat equation u_t = alpha u_xx on [0, 1] x [0, 1]")
    print(f"alpha = {alpha}, u(x, 0) = sin(pi x), u(0, t) = u(1, t) = 0")
    print(f"Network [2, 16, 16, 1], 100 collocation points, {epochs} epochs, lr 0.01\n")
    results = {}
    for optimizer in ("adam", "gd"):
        r = solve_heat(alpha=alpha, epochs=epochs, optimizer=optimizer, seed=seed)
        results[optimizer] = r
        print(
            f"{optimizer:>4}: data {r['history']['data'][-1]:.2e}, "
            f"physics {r['history']['physics'][-1]:.2e}, MSE vs exact {r['mse']:.2e}, "
            f"max |err| {r['max_error']:.2e}"
        )
    points = np.array([[0.5, 0.0], [0.5, 0.5], [0.5, 1.0]])
    pred = results["adam"]["nn"].forward(points).ravel()
    true = heat_exact(points[:, :1], points[:, 1:], alpha).ravel()
    print("\nAdam-trained PINN at the rod's midpoint:")
    for (x, t), p, q in zip(points, pred, true):
        print(f"  u({x:.1f}, {t:.1f}): PINN {p:.4f}, exact {q:.4f}")
    return results


if __name__ == "__main__":
    main()
