"""Physics-informed neural networks in NumPy (Chapter 14).

A tanh network ``u(x)`` (or ``u(x, t)``) is trained on the sum

    total loss = data loss + lambda * physics loss

where the data loss is the mean squared error at a few known points and the
physics loss is the mean squared residual of a differential equation at
collocation points, where no solution values are needed.

As in the book, the derivatives of ``u`` with respect to its *inputs* are
central finite differences: the network is evaluated at ``x``, ``x + h`` and
``x - h``. The book also uses finite differences for the gradient with respect
to the *weights*, which costs two loss evaluations per weight. Here that
gradient comes from backpropagation through the shifted inputs, which gives the
same numbers far faster and allows larger networks.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np

from .._estimator import BaseEstimator
from ..ch03_gradient_descent.validation import check_array, check_is_fitted
from ..ch13_neural_networks.neural_networks import MLPRegressor
from ..metrics import r2_score

# Values of u and its derivatives at the collocation points, keyed by name:
# "u", "u_x", "u_xx" and, for equations in x and t, also "u_t" and "u_tt".
Derivatives = dict[str, np.ndarray]


class PINNBase(BaseEstimator):
    """
    Base class for physics-informed neural networks.

    Subclasses set ``n_inputs`` (1 for ``x``, 2 for ``x, t``) and implement
    :meth:`_residual`; everything else is shared.

    Parameters
    ----------
    hidden_layer_sizes : sequence of int, default=(20, 20, 20)
        Units in each hidden layer.
    activation : str, default='tanh'
        Hidden activation. It must be smooth, because the residual needs second
        derivatives; ReLU, whose second derivative is 0, does not work.
    learning_rate_init : float, default=0.002
        Step size. Large steps can stall the training: on the Chapter 14
        problem, plain gradient descent works with 0.005 but not with 0.05.
    max_iter : int, default=5000
        Number of training steps; each uses all data and collocation points.
    random_state : int, optional
        Seed for the initial weights.
    solver : {'adam', 'gd'}, default='adam'
        ``'gd'`` is the plain gradient descent used in the book.
    fd_step : float, default=1e-4
        Step ``h`` of the finite differences. A larger step has a larger
        truncation error, a smaller one loses digits to round-off.
    verbose : bool, default=False
        Print the losses every 500 steps.

    Attributes
    ----------
    net : MLPRegressor
        The trained network.
    loss_history_, data_loss_history_, physics_loss_history_ : list of float
        Total loss, data loss and (unweighted) physics loss at the start of
        every step.
    """

    n_inputs = 2

    def __init__(
        self,
        hidden_layer_sizes: Sequence[int] = (20, 20, 20),
        activation: str = "tanh",
        learning_rate_init: float = 0.002,
        max_iter: int = 5000,
        random_state: Optional[int] = None,
        solver: str = "adam",
        fd_step: float = 1e-4,
        verbose: bool = False,
    ):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.learning_rate_init = learning_rate_init
        self.max_iter = max_iter
        self.random_state = random_state
        self.solver = solver
        self.fd_step = fd_step
        self.verbose = verbose

        self.net: Optional[MLPRegressor] = None
        self.loss_history_: list[float] = []
        self.physics_loss_history_: list[float] = []
        self.data_loss_history_: list[float] = []
        self._flat_target = True

    # ----- the differential equation ----------------------------------------

    def _residual(self, X: np.ndarray, d: Derivatives) -> tuple[np.ndarray, Derivatives]:
        """
        Residual of the equation and its derivatives with respect to the entries of ``d``.

        For ``r = u_t - alpha * u_xx`` the second item is
        ``{"u_t": 1, "u_xx": -alpha}``, each as an array of length n_samples.
        """
        raise NotImplementedError(
            f"{type(self).__name__} defines no equation; use a subclass such as PoissonEquation1D"
        )

    # ----- finite differences -----------------------------------------------

    def _stencil(self) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """
        Input shifts, and the weight of every shifted output in each derivative.

        Row 0 of the shifts is the point itself; rows 2a + 1 and 2a + 2 move
        input ``a`` by ``+h`` and ``-h``.
        """
        h = self.fd_step
        shifts = np.zeros((1 + 2 * self.n_inputs, self.n_inputs))
        weights = {"u": np.eye(len(shifts))[0]}
        for axis, name in enumerate(("x", "t")[: self.n_inputs]):
            plus, minus = 2 * axis + 1, 2 * axis + 2
            shifts[plus, axis], shifts[minus, axis] = h, -h
            first, second = np.zeros(len(shifts)), np.zeros(len(shifts))
            first[[plus, minus]] = 1 / (2 * h), -1 / (2 * h)
            second[[plus, 0, minus]] = 1 / h**2, -2 / h**2, 1 / h**2
            weights[f"u_{name}"], weights[f"u_{name}{name}"] = first, second
        return shifts, weights

    def _physics_loss_and_gradients(self, X: np.ndarray) -> tuple[float, list[np.ndarray]]:
        """Mean squared residual and its gradient with respect to the network weights."""
        assert self.net is not None
        shifts, weights = self._stencil()
        n = X.shape[0]
        shifted = (X[None, :, :] + shifts[:, None, :]).reshape(-1, self.n_inputs)
        activations, pre_activations = self.net._forward_pass(shifted)
        outputs = activations[-1].reshape(len(shifts), n)

        residual, slopes = self._residual(X, {name: w @ outputs for name, w in weights.items()})
        # Chain rule: loss -> residual -> derivatives of u -> outputs at the shifted points.
        delta = np.zeros_like(outputs)
        for name, slope in slopes.items():
            delta += np.outer(weights[name], 2 * residual * slope / n)
        grads = self.net._backward_pass(delta.reshape(-1, 1), activations, pre_activations)
        return float(np.mean(residual**2)), grads

    def _data_loss_and_gradients(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[float, list[np.ndarray]]:
        """Mean squared error and its gradient with respect to the network weights."""
        assert self.net is not None
        activations, pre_activations = self.net._forward_pass(X)
        error = activations[-1] - y
        grads = self.net._backward_pass(2 * error / len(y), activations, pre_activations)
        return float(np.mean(error**2)), grads

    # ----- public interface -------------------------------------------------

    def _check_X(self, X: np.ndarray, name: str = "X") -> np.ndarray:
        X = check_array(X, ensure_2d=True)
        if X.shape[1] != self.n_inputs:
            columns = "x" if self.n_inputs == 1 else "x, t"
            raise ValueError(
                f"{name} must have {self.n_inputs} column(s) ({columns}), got {X.shape[1]}"
            )
        if X.shape[0] == 0:
            raise ValueError(f"{name} is empty")
        return X

    def _initialize_network(self) -> MLPRegressor:
        """Network with a linear output, random weights scaled by 1 / sqrt(inputs), zero biases."""
        if self.solver not in ("adam", "gd"):
            raise ValueError(f"solver must be 'adam' or 'gd', got {self.solver!r}")
        net = MLPRegressor(
            hidden_layer_sizes=self.hidden_layer_sizes,
            activation=self.activation,
            solver="adam" if self.solver == "adam" else "sgd",
            momentum=0.0,
            alpha=0.0,
            learning_rate_init=self.learning_rate_init,
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        net._check_settings()
        rng = np.random.default_rng(self.random_state)
        net._initialize_weights(self.n_inputs, 1, np.random.default_rng(0))
        assert net.coefs_ is not None
        net.coefs_ = [rng.standard_normal(W.shape) * np.sqrt(1.0 / len(W)) for W in net.coefs_]
        net._flat_target = True
        return net

    def fit(
        self,
        X_data: np.ndarray,
        y_data: np.ndarray,
        X_physics: np.ndarray,
        lambda_physics: float = 1.0,
    ) -> "PINNBase":
        """
        Minimize ``data loss + lambda_physics * physics loss``.

        Parameters
        ----------
        X_data : array-like, shape (n_data, n_inputs)
            Points where the solution is known: boundary values, initial values
            or measurements. The columns are ``x`` or ``x, t``.
        y_data : array-like, shape (n_data,) or (n_data, 1)
            Known values at those points.
        X_physics : array-like, shape (n_physics, n_inputs)
            Collocation points where the equation is enforced.
        lambda_physics : float, default=1.0
            Weight of the physics loss; 0 trains on the data alone.

        Returns
        -------
        self : PINNBase
        """
        X_data = self._check_X(X_data, "X_data")
        X_physics = self._check_X(X_physics, "X_physics")
        y = np.asarray(y_data, dtype=float)
        if y.size != len(X_data):
            raise ValueError(f"X_data has {len(X_data)} rows, but y_data has {y.size} values")
        if lambda_physics < 0:
            raise ValueError(f"lambda_physics must be >= 0, got {lambda_physics}")
        self._flat_target = y.ndim == 1
        y = y.reshape(-1, 1)

        self.net = self._initialize_network()
        self.loss_history_, self.data_loss_history_, self.physics_loss_history_ = [], [], []
        for step in range(self.max_iter):
            data_loss, data_grads = self._data_loss_and_gradients(X_data, y)
            physics_loss, physics_grads = self._physics_loss_and_gradients(X_physics)
            total = data_loss + lambda_physics * physics_loss
            if not np.isfinite(total):
                raise FloatingPointError(
                    f"The loss diverged at step {step}; use a smaller learning_rate_init "
                    "or lambda_physics."
                )
            self.data_loss_history_.append(data_loss)
            self.physics_loss_history_.append(physics_loss)
            self.loss_history_.append(total)
            if self.verbose and step % 500 == 0:
                print(
                    f"Step {step}: data = {data_loss:.6f}, physics = {physics_loss:.6f}, "
                    f"total = {total:.6f}"
                )
            self.net._update_parameters(
                [g + lambda_physics * p for g, p in zip(data_grads, physics_grads)],
                self.learning_rate_init,
            )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Network solution ``u`` at ``X``, in the shape used for ``y_data``."""
        check_is_fitted(self, ["net"])
        assert self.net is not None
        u = self.net.predict(self._check_X(X))
        return u if self._flat_target else u.reshape(-1, 1)

    def physics_residual(self, X: np.ndarray) -> np.ndarray:
        """Residual of the equation at every row of ``X``; 0 where it holds exactly."""
        check_is_fitted(self, ["net"])
        assert self.net is not None
        X = self._check_X(X)
        shifts, weights = self._stencil()
        outputs = np.array([self.net.predict(X + shift) for shift in shifts])
        return self._residual(X, {name: w @ outputs for name, w in weights.items()})[0]

    def physics_loss(self, X: np.ndarray) -> float:
        """Mean squared residual over the points ``X``."""
        return float(np.mean(self.physics_residual(X) ** 2))

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Coefficient of determination R^2 against known solution values."""
        return r2_score(y, self.predict(X))


def poisson_source(x: np.ndarray) -> np.ndarray:
    """Source of the book's test problem, whose solution is ``u(x) = sin(pi x)``."""
    return -(np.pi**2) * np.sin(np.pi * x)


class PoissonEquation1D(PINNBase):
    """
    PINN for the 1-D Poisson equation ``u''(x) = f(x)`` (Chapter 14).

    Parameters
    ----------
    source : callable, optional
        The function ``f``, applied to an array of positions. The default is
        ``f(x) = -pi^2 sin(pi x)``; with ``u(0) = u(1) = 0`` the solution is
        then ``sin(pi x)``.
    **kwargs
        Parameters of :class:`PINNBase`.
    """

    n_inputs = 1

    def __init__(
        self, source: Optional[Callable[[np.ndarray], np.ndarray]] = None, **kwargs
    ) -> None:
        super().__init__(**kwargs)
        self.source = source

    def _residual(self, X: np.ndarray, d: Derivatives) -> tuple[np.ndarray, Derivatives]:
        f = poisson_source if self.source is None else self.source
        r = d["u_xx"] - np.asarray(f(X[:, 0]), dtype=float)
        return r, {"u_xx": np.ones_like(r)}


class HeatEquation1D(PINNBase):
    """
    PINN for the 1-D heat equation ``u_t = alpha * u_xx``; inputs are ``x, t``.

    Parameters
    ----------
    alpha : float, default=1.0
        Thermal diffusivity.
    **kwargs
        Parameters of :class:`PINNBase`.
    """

    def __init__(self, alpha: float = 1.0, **kwargs) -> None:
        super().__init__(**kwargs)
        self.alpha = alpha

    def _residual(self, X: np.ndarray, d: Derivatives) -> tuple[np.ndarray, Derivatives]:
        r = d["u_t"] - self.alpha * d["u_xx"]
        return r, {"u_t": np.ones_like(r), "u_xx": np.full_like(r, -self.alpha)}


class WaveEquation1D(PINNBase):
    """
    PINN for the 1-D wave equation ``u_tt = c^2 * u_xx``; inputs are ``x, t``.

    The equation is second order in time, so the initial shape ``u(x, 0)`` alone
    does not fix the solution: also give values at some later times.

    Parameters
    ----------
    c : float, default=1.0
        Wave speed.
    **kwargs
        Parameters of :class:`PINNBase`.
    """

    def __init__(self, c: float = 1.0, **kwargs) -> None:
        super().__init__(**kwargs)
        self.c = c

    def _residual(self, X: np.ndarray, d: Derivatives) -> tuple[np.ndarray, Derivatives]:
        r = d["u_tt"] - self.c**2 * d["u_xx"]
        return r, {"u_tt": np.ones_like(r), "u_xx": np.full_like(r, -(self.c**2))}


class BurgersEquation1D(PINNBase):
    """
    PINN for the viscous Burgers equation ``u_t + u * u_x = nu * u_xx``; inputs are ``x, t``.

    Parameters
    ----------
    nu : float, default=0.01
        Viscosity. Small values give steep fronts, which need more collocation
        points and longer training.
    **kwargs
        Parameters of :class:`PINNBase`.
    """

    def __init__(self, nu: float = 0.01, **kwargs) -> None:
        super().__init__(**kwargs)
        self.nu = nu

    def _residual(self, X: np.ndarray, d: Derivatives) -> tuple[np.ndarray, Derivatives]:
        r = d["u_t"] + d["u"] * d["u_x"] - self.nu * d["u_xx"]
        return r, {
            "u": d["u_x"],
            "u_t": np.ones_like(r),
            "u_x": d["u"],
            "u_xx": np.full_like(r, -self.nu),
        }


def create_pinn_data(
    equation: str,
    n_data: int = 100,
    n_physics: int = 1000,
    random_state: Optional[int] = None,
    parameter: Optional[float] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Training data taken from an exact solution on ``0 <= x, t <= 1``.

    Parameters
    ----------
    equation : {'poisson', 'heat', 'wave', 'burgers'}
        Equation type. The exact solutions are

        * poisson: ``sin(pi x)`` for the default source;
        * heat: ``sin(pi x) * exp(-pi^2 alpha t)``;
        * wave: ``sin(pi x) * cos(pi c t)``;
        * burgers: ``0.5 - 0.2 * tanh(0.1 (x - 0.25 - 0.5 t) / nu)``, a front
          that moves to the right with speed 0.5.
    n_data : int, default=100
        Number of points with known values, drawn uniformly from the domain.
        For 'poisson' the data are the two boundary points instead.
    n_physics : int, default=1000
        Number of collocation points.
    random_state : int, optional
        Random seed.
    parameter : float, optional
        ``alpha``, ``c`` or ``nu``. The default is that of the matching class:
        1.0, 1.0 and 0.01.

    Returns
    -------
    X_data : ndarray, shape (n_data, 2)
        Columns ``x, t`` (for 'poisson' shape (2, 1), column ``x``).
    y_data : ndarray, shape (n_data, 1)
    X_physics : ndarray, shape (n_physics, 2) or (n_physics, 1)
    """
    if equation not in ("poisson", "heat", "wave", "burgers"):
        raise ValueError(
            f"equation must be 'poisson', 'heat', 'wave' or 'burgers', got {equation!r}"
        )
    rng = np.random.default_rng(random_state)
    if equation == "poisson":
        return np.array([[0.0], [1.0]]), np.zeros((2, 1)), rng.random((n_physics, 1))

    X_data = rng.random((n_data, 2))
    X_physics = rng.random((n_physics, 2))
    x, t = X_data[:, 0], X_data[:, 1]
    if equation == "heat":
        alpha = 1.0 if parameter is None else parameter
        u = np.sin(np.pi * x) * np.exp(-(np.pi**2) * alpha * t)
    elif equation == "wave":
        c = 1.0 if parameter is None else parameter
        u = np.sin(np.pi * x) * np.cos(np.pi * c * t)
    else:
        nu = 0.01 if parameter is None else parameter
        u = 0.5 - 0.2 * np.tanh(0.1 * (x - 0.25 - 0.5 * t) / nu)
    return X_data, u.reshape(-1, 1), X_physics
