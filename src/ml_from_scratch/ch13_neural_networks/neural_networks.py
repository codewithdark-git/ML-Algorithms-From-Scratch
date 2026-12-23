"""Neural networks (Chapter 13): multi-layer perceptrons trained by backpropagation.

The data losses and the optimizers follow ``sklearn.neural_network``. The L2
penalty follows the book, ``(alpha / 2) * ||W||^2``; scikit-learn also divides
it by the batch size.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np

from .._estimator import BaseEstimator
from ..ch03_gradient_descent.optimization import learning_rate_schedule
from ..ch03_gradient_descent.validation import check_features, check_is_fitted, check_targets
from ..metrics import accuracy_score, r2_score

# ----- activation functions and losses --------------------------------------


def relu(x: np.ndarray) -> np.ndarray:
    """Rectified linear unit, ``max(0, x)``."""
    return np.maximum(0, x)


def relu_grad(x: np.ndarray) -> np.ndarray:
    """Derivative of ReLU (0 is used at the kink ``x = 0``)."""
    return (x > 0).astype(float)


def tanh(x: np.ndarray) -> np.ndarray:
    """Hyperbolic tangent."""
    return np.tanh(x)


def tanh_grad(x: np.ndarray) -> np.ndarray:
    """Derivative of tanh, ``1 - tanh(x)^2``."""
    return 1 - np.tanh(x) ** 2


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Logistic function; the input is clipped to avoid overflow in ``exp``."""
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))


def sigmoid_grad(x: np.ndarray) -> np.ndarray:
    """Derivative of the sigmoid, ``s (1 - s)``."""
    s = sigmoid(x)
    return s * (1 - s)


def _identity(x: np.ndarray) -> np.ndarray:
    return x


def softmax(x: np.ndarray) -> np.ndarray:
    """Row-wise softmax; the row maximum is subtracted first so ``exp`` cannot overflow."""
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


def cross_entropy_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean cross-entropy between one-hot labels and predicted probabilities."""
    y_pred = np.clip(y_pred, 1e-15, 1.0)
    return float(-np.mean(np.sum(y_true * np.log(y_pred), axis=1)))


def mse_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean squared error."""
    return float(np.mean((y_true - y_pred) ** 2))


Activation = Callable[[np.ndarray], np.ndarray]

# name -> (function, derivative)
ACTIVATIONS: dict[str, tuple[Activation, Activation]] = {
    "relu": (relu, relu_grad),
    "tanh": (tanh, tanh_grad),
    "sigmoid": (sigmoid, sigmoid_grad),
    "identity": (_identity, np.ones_like),
}


# ----- networks -------------------------------------------------------------


class MLPBase(BaseEstimator):
    """
    Shared training code of :class:`MLPClassifier` and :class:`MLPRegressor`.

    Parameters
    ----------
    hidden_layer_sizes : sequence of int, default=(100,)
        Number of units in each hidden layer.
    activation : {'relu', 'tanh', 'sigmoid', 'identity'}, default='relu'
        Activation of the hidden layers. Weights start from He initialization
        for ReLU and from Glorot initialization otherwise.
    solver : {'adam', 'sgd'}, default='adam'
        Optimizer.
    alpha : float, default=0.0001
        L2 penalty: ``(alpha / 2) * ||W||^2``, summed over all weight matrices,
        is added to the mean loss of each batch. Biases are not penalized.
        scikit-learn divides its penalty by the batch size, so its ``alpha``
        equals ``batch_size`` times this one.
    batch_size : int or 'auto', default='auto'
        Mini-batch size; ``'auto'`` is ``min(200, n_samples)``.
    learning_rate : str, default='constant'
        Schedule, applied once per epoch: "constant", "step", "exponential",
        "inverse_time" or "cosine" (see ``learning_rate_schedule``).
    learning_rate_init : float, default=0.001
        Initial step size.
    max_iter : int, default=200
        Maximum number of epochs (passes over the data).
    shuffle : bool, default=True
        Reshuffle the rows before every epoch.
    random_state : int, optional
        Seed for the initial weights and the shuffling.
    tol : float, default=1e-4
        Training stops after more than 10 epochs in a row whose loss does not
        beat the best loss by ``tol``. ``tol=0`` can still stop early, when the
        loss rises for a while; ``tol=-np.inf`` always runs ``max_iter`` epochs.
    verbose : bool, default=False
        Print the loss every 10 epochs.
    momentum : float, default=0.9
        Momentum of the 'sgd' solver (not Nesterov).
    beta_1, beta_2, epsilon : float
        Constants of the 'adam' solver.

    Attributes
    ----------
    coefs_ : list of ndarray
        Weight matrix of each layer, shape (units in, units out).
    intercepts_ : list of ndarray
        Bias vector of each layer.
    loss_curve_ : list of float
        Mean penalized loss of every epoch.
    loss_ : float
        Loss of the last epoch.
    n_iter_ : int
        Number of epochs run.
    """

    def __init__(
        self,
        hidden_layer_sizes: Sequence[int] = (100,),
        activation: str = "relu",
        solver: str = "adam",
        alpha: float = 0.0001,
        batch_size: Union[int, str] = "auto",
        learning_rate: str = "constant",
        learning_rate_init: float = 0.001,
        max_iter: int = 200,
        shuffle: bool = True,
        random_state: Optional[int] = None,
        tol: float = 1e-4,
        verbose: bool = False,
        momentum: float = 0.9,
        beta_1: float = 0.9,
        beta_2: float = 0.999,
        epsilon: float = 1e-8,
    ):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.solver = solver
        self.alpha = alpha
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.learning_rate_init = learning_rate_init
        self.max_iter = max_iter
        self.shuffle = shuffle
        self.random_state = random_state
        self.tol = tol
        self.verbose = verbose
        self.momentum = momentum
        self.beta_1 = beta_1
        self.beta_2 = beta_2
        self.epsilon = epsilon

        self.coefs_: Optional[list[np.ndarray]] = None
        self.intercepts_: Optional[list[np.ndarray]] = None
        self.n_layers_ = 0
        self.n_outputs_ = 0
        self.loss_ = np.inf
        self.loss_curve_: list[float] = []
        self.n_iter_ = 0

    # ----- hooks for the output layer ---------------------------------------

    def _output_activation(self, z: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _data_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Mean loss of a batch. Its gradient w.r.t. the output's z must be (y_pred - y) / n."""
        raise NotImplementedError

    # ----- weights and optimizer --------------------------------------------

    def _parameters(self) -> list[np.ndarray]:
        """All weight matrices followed by all bias vectors."""
        assert self.coefs_ is not None and self.intercepts_ is not None
        return self.coefs_ + self.intercepts_

    def _initialize_weights(
        self, n_features: int, n_outputs: int, rng: np.random.Generator
    ) -> None:
        """Draw the initial weights, set the biases to 0 and reset the optimizer."""
        sizes = [n_features, *self.hidden_layer_sizes, n_outputs]
        self.n_layers_ = len(sizes)
        self.n_outputs_ = n_outputs
        self.coefs_, self.intercepts_ = [], []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            variance = 2.0 / n_in if self.activation == "relu" else 2.0 / (n_in + n_out)
            self.coefs_.append(rng.normal(0, np.sqrt(variance), (n_in, n_out)))
            self.intercepts_.append(np.zeros(n_out))
        self._reset_optimizer()

    def _reset_optimizer(self) -> None:
        self._first_moment = [np.zeros_like(p) for p in self._parameters()]  # SGD: the velocity
        self._second_moment = [np.zeros_like(p) for p in self._parameters()]
        self._t = 0

    def _update_parameters(self, grads: list[np.ndarray], lr: float) -> None:
        """One optimizer step; ``grads`` is ordered like :meth:`_parameters`."""
        self._t += 1
        for i, (param, grad) in enumerate(zip(self._parameters(), grads)):
            if self.solver == "sgd":
                self._first_moment[i] = self.momentum * self._first_moment[i] - lr * grad
                param += self._first_moment[i]
            else:  # adam
                m = self.beta_1 * self._first_moment[i] + (1 - self.beta_1) * grad
                v = self.beta_2 * self._second_moment[i] + (1 - self.beta_2) * grad**2
                self._first_moment[i], self._second_moment[i] = m, v
                m_hat = m / (1 - self.beta_1**self._t)
                v_hat = v / (1 - self.beta_2**self._t)
                param -= lr * m_hat / (np.sqrt(v_hat) + self.epsilon)

    # ----- forward and backward pass ----------------------------------------

    def _forward_pass(self, X: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Return the activations of every layer (input first) and the values ``z`` before them."""
        assert self.coefs_ is not None and self.intercepts_ is not None
        hidden, _ = ACTIVATIONS[self.activation]
        activations, pre_activations = [X], []
        last = len(self.coefs_) - 1
        for i, (W, b) in enumerate(zip(self.coefs_, self.intercepts_)):
            z = activations[-1] @ W + b
            pre_activations.append(z)
            activations.append(self._output_activation(z) if i == last else hidden(z))
        return activations, pre_activations

    def _backward_pass(
        self,
        delta: np.ndarray,
        activations: list[np.ndarray],
        pre_activations: list[np.ndarray],
    ) -> list[np.ndarray]:
        """
        Backpropagate ``delta``, the gradient of the loss w.r.t. the last ``z``.

        Returns the gradients in the order of :meth:`_parameters`, without the
        L2 penalty.
        """
        assert self.coefs_ is not None
        _, hidden_grad = ACTIVATIONS[self.activation]
        grads_w: list[np.ndarray] = []
        grads_b: list[np.ndarray] = []
        for i in reversed(range(len(self.coefs_))):
            grads_w.insert(0, activations[i].T @ delta)
            grads_b.insert(0, delta.sum(axis=0))
            if i > 0:
                delta = (delta @ self.coefs_[i].T) * hidden_grad(pre_activations[i - 1])
        return grads_w + grads_b

    def _loss_and_gradients(self, X: np.ndarray, Y: np.ndarray) -> tuple[float, list[np.ndarray]]:
        """Penalized loss of a batch and its gradients (ordered like :meth:`_parameters`)."""
        assert self.coefs_ is not None
        n = X.shape[0]
        activations, pre_activations = self._forward_pass(X)
        output = activations[-1]
        loss = self._data_loss(Y, output)
        loss += 0.5 * self.alpha * sum(float(np.sum(W**2)) for W in self.coefs_)
        # Softmax with cross-entropy and identity with half the squared error
        # share the same simple gradient, (prediction - target) / n.
        grads = self._backward_pass((output - Y) / n, activations, pre_activations)
        for i, W in enumerate(self.coefs_):
            grads[i] += self.alpha * W
        return loss, grads

    def _check_settings(self) -> None:
        if self.activation not in ACTIVATIONS:
            raise ValueError(
                f"activation must be one of {sorted(ACTIVATIONS)}, got {self.activation!r}"
            )
        if self.solver not in ("adam", "sgd"):
            raise ValueError(f"solver must be 'adam' or 'sgd', got {self.solver!r}")
        if self.max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {self.max_iter}")

    def _fit_network(self, X: np.ndarray, Y: np.ndarray) -> None:
        """Train on a 2-D target matrix ``Y``."""
        self._check_settings()
        n_samples = X.shape[0]
        if n_samples != Y.shape[0]:
            raise ValueError(
                f"X and y must have the same number of samples: {n_samples} vs {Y.shape[0]}"
            )
        batch_size = min(200, n_samples) if self.batch_size == "auto" else int(self.batch_size)
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        rng = np.random.default_rng(self.random_state)
        self._initialize_weights(X.shape[1], Y.shape[1], rng)
        self.loss_curve_ = []
        self.n_iter_ = 0
        best_loss = np.inf
        epochs_without_progress = 0

        for epoch in range(self.max_iter):
            schedule: Any = self.learning_rate
            lr = learning_rate_schedule(self.learning_rate_init, schedule, epoch, self.max_iter)
            order = rng.permutation(n_samples) if self.shuffle else np.arange(n_samples)

            total = 0.0
            for start in range(0, n_samples, batch_size):
                batch = order[start : start + batch_size]
                loss, grads = self._loss_and_gradients(X[batch], Y[batch])
                total += loss * len(batch)
                self._update_parameters(grads, lr)

            epoch_loss = total / n_samples
            self.loss_curve_.append(epoch_loss)
            self.n_iter_ = epoch + 1
            if not np.isfinite(epoch_loss):
                warnings.warn(
                    f"{type(self).__name__}: the loss diverged at epoch {epoch}; try a smaller "
                    "learning_rate_init or scale the features.",
                    RuntimeWarning,
                    stacklevel=3,
                )
                break
            if self.verbose and epoch % 10 == 0:
                print(f"Epoch {epoch}: loss = {epoch_loss:.6f}")

            epochs_without_progress += 1
            if epoch_loss < best_loss - self.tol:
                epochs_without_progress = 0
            best_loss = min(best_loss, epoch_loss)
            if epochs_without_progress > 10:
                if self.verbose:
                    print(f"Stopped at epoch {epoch}: the loss no longer improves")
                break

        self.loss_ = self.loss_curve_[-1]

    def _network_output(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, ["coefs_"])
        assert self.coefs_ is not None
        X = check_features(X, self.coefs_[0].shape[0])
        return self._forward_pass(X)[0][-1]


class MLPClassifier(MLPBase):
    """Multi-layer perceptron classifier.

    Hidden layers use ``activation``; the output layer is a softmax with one
    unit per class, trained with the cross-entropy loss. ``classes_`` holds the
    class labels in the column order of ``predict_proba``. The parameters and
    the other attributes are described in :class:`MLPBase`.
    """

    def __init__(
        self,
        hidden_layer_sizes: Sequence[int] = (100,),
        activation: str = "relu",
        solver: str = "adam",
        alpha: float = 0.0001,
        batch_size: Union[int, str] = "auto",
        learning_rate: str = "constant",
        learning_rate_init: float = 0.001,
        max_iter: int = 200,
        shuffle: bool = True,
        random_state: Optional[int] = None,
        tol: float = 1e-4,
        verbose: bool = False,
        momentum: float = 0.9,
        beta_1: float = 0.9,
        beta_2: float = 0.999,
        epsilon: float = 1e-8,
    ):
        super().__init__(
            hidden_layer_sizes, activation, solver, alpha, batch_size, learning_rate,
            learning_rate_init, max_iter, shuffle, random_state, tol, verbose, momentum,
            beta_1, beta_2, epsilon,
        )  # fmt: skip
        self.classes_: Optional[np.ndarray] = None

    def _output_activation(self, z: np.ndarray) -> np.ndarray:
        return softmax(z)

    def _data_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return cross_entropy_loss(y_true, y_pred)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MLPClassifier":
        """Train the network on class labels ``y`` (any two or more distinct values)."""
        X = check_features(X)
        self.classes_, codes = np.unique(np.asarray(y).ravel(), return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError("MLPClassifier needs at least two classes in y")
        self._fit_network(X, np.eye(len(self.classes_))[codes])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Class probabilities, shape (n_samples, n_classes), columns ordered as ``classes_``."""
        return self._network_output(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Most probable class for each sample."""
        proba = self.predict_proba(X)
        assert self.classes_ is not None
        return self.classes_[np.argmax(proba, axis=1)]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Mean accuracy on (X, y)."""
        return accuracy_score(y, self.predict(X))


class MLPRegressor(MLPBase):
    """Multi-layer perceptron regressor.

    Hidden layers use ``activation``; the output layer is linear. The training
    loss is half the mean squared error. ``y`` may have shape (n_samples,) or
    (n_samples, n_outputs), and ``predict`` returns the same shape. The
    parameters and attributes are described in :class:`MLPBase`.
    """

    _flat_target = True

    def _output_activation(self, z: np.ndarray) -> np.ndarray:
        return z

    def _data_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        # Summed over the outputs, so the gradient is (y_pred - y_true) / n for each of them.
        return 0.5 * mse_loss(y_true, y_pred) * y_true.shape[1]

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MLPRegressor":
        """Train the network on numeric targets ``y``."""
        X = check_features(X)
        y = check_targets(y)
        self._flat_target = y.ndim == 1
        self._fit_network(X, y.reshape(len(y), -1))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predicted targets, in the shape used for training."""
        output = self._network_output(X)
        return output[:, 0] if self._flat_target else output

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Coefficient of determination R^2 (all outputs pooled)."""
        return r2_score(y, self.predict(X))
