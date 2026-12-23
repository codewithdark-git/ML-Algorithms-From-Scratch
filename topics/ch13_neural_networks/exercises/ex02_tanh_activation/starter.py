"""Chapter 13, Exercise 2 (Easy): Tanh Activation -- starter.

Replace ReLU with tanh in the hidden layers of the chapter's network, retrain and compare
convergence speed and final accuracy. The ReLU network and the data split are provided by
``ch13_network.py``; fill in the TODOs.

Run: python scripts/run_exercise.py --chapter 13 --exercise 2 --variant starter
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch13_network import NeuralNetwork, largest_error, load_heart_split  # noqa: F401

SEED = 42
LAYER_SIZES = (13, 16, 8, 1)


def tanh(z: np.ndarray) -> np.ndarray:
    """``(e^z - e^-z) / (e^z + e^-z)``, without overflow for large ``|z|``."""
    # TODO 1: divide the top and the bottom by e^|z| so that only e^(-2|z|) is left.
    raise NotImplementedError("TODO 1: implement tanh")


def tanh_derivative(z: np.ndarray) -> np.ndarray:
    """``1 - tanh(z)^2``."""
    # TODO 2
    raise NotImplementedError("TODO 2: implement the derivative of tanh")


class TanhNetwork(NeuralNetwork):
    """The chapter's network with tanh hidden layers. The output stays a sigmoid."""

    # ``forward`` calls ``hidden`` and ``backward`` calls ``hidden_derivative``.
    def hidden(self, z: np.ndarray) -> np.ndarray:
        return tanh(z)

    def hidden_derivative(self, z: np.ndarray) -> np.ndarray:
        return tanh_derivative(z)


def epochs_to_threshold(losses: list[float], threshold: float) -> int | None:
    """First epoch, counted from 1, whose loss is below ``threshold``; None if there is none."""
    # TODO 3
    raise NotImplementedError("TODO 3: find the first epoch below the threshold")


def compare_activations(
    epochs: int = 2000, seed: int = SEED, split_seed: int = SEED
) -> dict[str, dict]:
    """Train both networks. Returns ``{"relu": ..., "tanh": ...}``, each with ``losses``,
    ``train_acc`` and ``test_acc``."""
    # TODO 4: use the same split and the same random_state for both networks.
    raise NotImplementedError("TODO 4: train the ReLU and the tanh network")


def main() -> None:
    z = np.linspace(-3, 3, 7)
    try:
        print(f"Largest difference from np.tanh: {np.max(np.abs(tanh(z) - np.tanh(z))):.1e}")
        rng = np.random.default_rng(0)
        X_check, y_check = rng.standard_normal((20, 13)), rng.integers(0, 2, 20)
        net = TanhNetwork(LAYER_SIZES, random_state=SEED)
        print(f"Gradient check, largest error: {largest_error(net, X_check, y_check):.1e}")
        for name, r in compare_activations().items():
            speed = epochs_to_threshold(r["losses"], 0.3)
            print(f"{name}: test {r['test_acc']:.4f}, loss below 0.3 at epoch {speed}")
    except NotImplementedError as exc:
        print(f"Starter stops here: {exc}")


if __name__ == "__main__":
    main()
