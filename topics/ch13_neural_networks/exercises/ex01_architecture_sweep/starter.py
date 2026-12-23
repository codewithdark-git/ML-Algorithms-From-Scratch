"""Chapter 13, Exercise 1 (Easy): Architecture Sweep -- starter.

Train ``[13, 4, 1]``, ``[13, 16, 8, 1]`` and ``[13, 64, 32, 16, 1]`` on the unique rows of
the heart data and compare loss curves, training accuracy, test accuracy and their gap.
The chapter's network and split are provided by ``ch13_network.py``; fill in the TODOs.

Run: python scripts/run_exercise.py --chapter 13 --exercise 1 --variant starter
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch13_network import NeuralNetwork, Split, load_heart_split  # noqa: F401

SEED = 42
ARCHITECTURES: tuple[tuple[int, ...], ...] = ((13, 4, 1), (13, 16, 8, 1), (13, 64, 32, 16, 1))


def count_parameters(layer_sizes: tuple[int, ...]) -> int:
    """Number of weights plus biases."""
    # TODO 1: a layer with n_in inputs and n_out units has one weight per pair of input
    #         and unit, and one bias per unit.
    raise NotImplementedError("TODO 1: count the weights and biases")


def train_architecture(
    layer_sizes: tuple[int, ...], split: Split, epochs: int = 2000, seed: int = SEED
) -> dict:
    """Train one network. Returns ``train_acc``, ``test_acc``, ``gap`` and ``losses``."""
    # TODO 2: build NeuralNetwork(layer_sizes, learning_rate=0.1, epochs=..., random_state=...),
    #         fit it on the training rows, then score it on both parts.
    raise NotImplementedError("TODO 2: train one architecture")


def sweep(epochs: int = 2000, split_seed: int = SEED) -> dict[tuple[int, ...], dict]:
    """Train every architecture on the same split."""
    # TODO 3: call load_heart_split(split_seed) once and reuse it for every architecture.
    raise NotImplementedError("TODO 3: sweep the architectures")


def main() -> None:
    X_train, X_test, _, _ = load_heart_split(SEED)
    print(f"Data ready: {len(X_train)} training and {len(X_test)} test patients")
    try:
        for sizes in ARCHITECTURES:
            print(f"{list(sizes)}: {count_parameters(sizes)} parameters")
        for sizes, r in sweep().items():
            print(f"{list(sizes)}: train {r['train_acc']:.4f}, test {r['test_acc']:.4f}")
        # TODO 4: plot the loss curves, then repeat the sweep on other splits
        #         (split_seed=0, 1, ...) and average the gaps.
    except NotImplementedError as exc:
        print(f"Starter stops here: {exc}")


if __name__ == "__main__":
    main()
