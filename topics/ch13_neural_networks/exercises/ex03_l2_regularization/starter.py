"""Chapter 13, Exercise 3 (Medium): L2 Regularization -- starter.

Add the penalty ``(lam / 2) * sum(w^2)`` to the chapter's network, train on the unique rows
with several values of ``lam`` and watch the gap between training and test accuracy. The
network and the data split are provided by ``ch13_network.py``; fill in the TODOs.

Run: python scripts/run_exercise.py --chapter 13 --exercise 3 --variant starter
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch13_network import NeuralNetwork, largest_error, load_heart_split  # noqa: F401

SEED = 42
LAYER_SIZES = (13, 16, 8, 1)
LAMBDAS = (0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)


class L2Network(NeuralNetwork):
    """The chapter's network with an L2 penalty of strength ``lam`` on its weights."""

    def __init__(self, layer_sizes, lam: float = 0.0, **kwargs) -> None:
        if lam < 0:
            raise ValueError(f"lam must not be negative, got {lam}")
        super().__init__(layer_sizes, **kwargs)
        self.lam = lam

    def weight_sum_of_squares(self) -> float:
        """``sum(w^2)`` over all layers, biases excluded."""
        # TODO 1: self.weights is a list with one matrix per layer.
        raise NotImplementedError("TODO 1: sum the squared weights")

    def loss(self, y: np.ndarray, output: np.ndarray) -> float:
        # TODO 2: super().loss(y, output) is the cross-entropy; add the penalty to it.
        raise NotImplementedError("TODO 2: add the penalty to the loss")

    def backward(self, y: np.ndarray, output: np.ndarray):
        # TODO 3: super().backward(y, output) returns (dW, db); add lam * w to each dW[i].
        raise NotImplementedError("TODO 3: add the gradient of the penalty")


def train_with_lambda(lam: float, split, epochs: int = 2000, seed: int = SEED) -> dict:
    """Train one network. Returns ``train_acc``, ``test_acc``, ``gap`` and ``sum_sq``."""
    # TODO 4
    raise NotImplementedError("TODO 4: train one network with the penalty")


def sweep(lambdas=LAMBDAS, epochs: int = 2000, split_seed: int = SEED) -> dict[float, dict]:
    """Train one network per ``lam``, all from the same start and on the same split."""
    # TODO 5
    raise NotImplementedError("TODO 5: sweep lambda")


def main() -> None:
    rng = np.random.default_rng(0)
    X_check, y_check = rng.standard_normal((20, 13)), rng.integers(0, 2, 20)
    try:
        net = L2Network(LAYER_SIZES, 0.1, random_state=SEED)
        print(f"Sum of squared weights at the start: {net.weight_sum_of_squares():.3f}")
        # Below about 1e-7 the loss and its gradient agree.
        print(f"Gradient check, largest error: {largest_error(net, X_check, y_check):.1e}")
        for lam, r in sweep().items():
            print(f"lambda {lam}: train {r['train_acc']:.4f}, test {r['test_acc']:.4f}")
    except NotImplementedError as exc:
        print(f"Starter stops here: {exc}")


if __name__ == "__main__":
    main()
