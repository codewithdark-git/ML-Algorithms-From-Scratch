"""The network and the data split of Chapter 13, shared by the exercises in this folder.

``NeuralNetwork`` is the class built in the chapter. The formulas that the exercises
change sit in small methods of their own, so a subclass replaces only one of them:

* ``hidden`` and ``hidden_derivative``: ReLU (Exercise 2 uses tanh);
* ``output_activation``, ``output_error`` and ``loss``: sigmoid with binary
  cross-entropy (Exercise 5 uses a linear output with mean squared error);
* ``backward``: the gradients (Exercise 3 adds an L2 penalty);
* ``fit``: full-batch gradient descent (Exercise 6 uses mini-batches).

``load_heart_split()`` returns the "unique rows" split of the chapter: 241 training
and 61 test patients.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.model_selection import train_test_split

from ml_from_scratch import load_heart_disease

Split = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


class NeuralNetwork:
    """Fully connected network trained with full-batch gradient descent."""

    def __init__(
        self,
        layer_sizes: Sequence[int],
        learning_rate: float = 0.1,
        epochs: int = 2000,
        random_state: int | None = None,
    ) -> None:
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []

        rng = np.random.default_rng(random_state)
        for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            w = rng.standard_normal((n_in, n_out))
            self.weights.append(w * np.sqrt(2.0 / n_in))
            self.biases.append(np.zeros((1, n_out)))

    def hidden(self, z: np.ndarray) -> np.ndarray:
        """Activation of the hidden layers: ReLU."""
        return np.maximum(0, z)

    def hidden_derivative(self, z: np.ndarray) -> np.ndarray:
        """Derivative of the hidden activation at ``z``."""
        return (z > 0).astype(float)

    def output_activation(self, z: np.ndarray) -> np.ndarray:
        """Activation of the output layer: sigmoid."""
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    def loss(self, y: np.ndarray, output: np.ndarray) -> float:
        """Binary cross-entropy."""
        eps = 1e-15
        return float(-np.mean(y * np.log(output + eps) + (1 - y) * np.log(1 - output + eps)))

    def output_error(self, y: np.ndarray, output: np.ndarray) -> np.ndarray:
        """Derivative of one row's loss with respect to the last ``z``."""
        return output - y

    def forward(self, X: np.ndarray) -> np.ndarray:
        """Output of the network, shape (n, 1). Keeps every layer for ``backward``."""
        self.activations = [X]
        self.z_values: list[np.ndarray] = []
        last = len(self.weights) - 1
        for i in range(len(self.weights)):
            z = self.activations[-1] @ self.weights[i] + self.biases[i]
            self.z_values.append(z)
            self.activations.append(self.output_activation(z) if i == last else self.hidden(z))
        return self.activations[-1]

    def backward(
        self, y: np.ndarray, output: np.ndarray
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Gradients of the loss, for the rows of the last ``forward`` call."""
        m = y.shape[0]
        dW: list[np.ndarray] = []
        db: list[np.ndarray] = []
        delta = self.output_error(y, output)
        for i in range(len(self.weights) - 1, -1, -1):
            dW.insert(0, self.activations[i].T @ delta / m)
            db.insert(0, delta.sum(axis=0, keepdims=True) / m)
            if i > 0:
                delta = (delta @ self.weights[i].T) * self.hidden_derivative(self.z_values[i - 1])
        return dW, db

    def step(self, X: np.ndarray, y: np.ndarray) -> float:
        """One gradient-descent update; ``y`` is a column. Returns the loss before it."""
        output = self.forward(X)
        loss = self.loss(y, output)
        dW, db = self.backward(y, output)
        for i in range(len(self.weights)):
            self.weights[i] -= self.learning_rate * dW[i]
            self.biases[i] -= self.learning_rate * db[i]
        return loss

    def fit(self, X: np.ndarray, y: np.ndarray) -> list[float]:
        """Train for ``epochs`` updates on all rows. Returns the loss of every epoch."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        return [self.step(X, y) for _ in range(self.epochs)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Probability of class 1, shape (n, 1)."""
        return self.forward(np.asarray(X, dtype=float))

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Class 0 or 1 for each row, shape (n, 1)."""
        return (self.predict_proba(X) >= threshold).astype(int)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Accuracy."""
        return float(np.mean(self.predict(X).ravel() == np.ravel(y)))


def largest_error(net: NeuralNetwork, X: np.ndarray, y: np.ndarray, eps: float = 1e-5) -> float:
    """The chapter's gradient check: the largest gap between ``backward`` and a central
    difference of ``loss``, over every weight and bias."""
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    dW, db = net.backward(y, net.forward(X))
    worst = 0.0
    for param, grad in zip(net.weights + net.biases, dW + db):
        for idx in np.ndindex(param.shape):
            original = param[idx]
            param[idx] = original + eps
            loss_plus = net.loss(y, net.forward(X))
            param[idx] = original - eps
            loss_minus = net.loss(y, net.forward(X))
            param[idx] = original
            slope = (loss_plus - loss_minus) / (2 * eps)
            worst = max(worst, abs(slope - grad[idx]))
    return float(worst)


def load_unique_rows() -> tuple[np.ndarray, np.ndarray]:
    """The 302 different patients of the heart data; ``y`` is 1 for disease.

    The file repeats most patients, so without this step copies of the test patients
    would be in the training set. The first copy of each row is kept, in file order,
    as ``DataFrame.drop_duplicates()`` does.
    """
    X, y = load_heart_disease()
    _, first = np.unique(np.column_stack([X, y]), axis=0, return_index=True)
    keep = np.sort(first)
    return X[keep], y[keep]


def load_heart_split(seed: int = 42, test_size: float = 0.2) -> Split:
    """Standardized ``X_train, X_test, y_train, y_test`` of the unique rows.

    Stratified, with the mean and standard deviation taken from the training rows only.
    ``seed=42`` gives the split used in the chapter.
    """
    X, y = load_unique_rows()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    mean, std = X_train.mean(axis=0), X_train.std(axis=0)
    return (X_train - mean) / std, (X_test - mean) / std, y_train, y_test
