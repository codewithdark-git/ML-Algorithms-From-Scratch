"""Chapter 13, Exercise 4 (Medium): Overfitting Point -- starter.

Hold out 20% of the training rows as a validation set, record loss and accuracy after every
epoch, find the epoch where validation accuracy peaks, and report the test accuracy once,
for that epoch. The network and the unique rows are provided by ``ch13_network.py``; fill in
the TODOs.

Run: python scripts/run_exercise.py --chapter 13 --exercise 4 --variant starter
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch13_network import NeuralNetwork, load_unique_rows

SEED = 42
LAYER_SIZES = (13, 16, 8, 1)

Rows = tuple[np.ndarray, np.ndarray]


def load_three_way_split(seed: int = SEED) -> dict[str, Rows]:
    """Standardized ``{"train": (X, y), "val": (X, y), "test": (X, y)}``."""
    X, y = load_unique_rows()
    print(f"{len(X)} different patients, {int(y.sum())} with disease")
    # TODO 1: split off 20% as the test set, then 20% of the rest as the validation set.
    #         Both splits are stratified and use random_state=seed. Standardize all three
    #         parts with the mean and standard deviation of the training part.
    raise NotImplementedError("TODO 1: split into training, validation and test rows")


def train_with_history(net: NeuralNetwork, train: Rows, val: Rows) -> dict[str, np.ndarray]:
    """Train ``net`` and leave it with the weights of its best validation epoch.

    Returns ``train_loss``, ``val_loss``, ``train_acc`` and ``val_acc``, one value per epoch.
    """
    # TODO 2: for each of net.epochs epochs, call net.step(X_train, y_column) for one update,
    #         then measure loss and accuracy on both parts. Copy the weights and biases
    #         whenever the validation accuracy beats the best value so far, and put the
    #         best copy back at the end.
    raise NotImplementedError("TODO 2: train and record the history")


def find_peak_epoch(val_acc: np.ndarray) -> int:
    """First epoch, counted from 1, with the highest validation accuracy."""
    # TODO 3
    raise NotImplementedError("TODO 3: find the peak")


def main() -> None:
    try:
        parts = load_three_way_split()
        net = NeuralNetwork(LAYER_SIZES, learning_rate=0.1, epochs=2000, random_state=SEED)
        history = train_with_history(net, parts["train"], parts["val"])
        print(f"Validation accuracy peaks at epoch {find_peak_epoch(history['val_acc'])}")
        # The only line that touches the test rows:
        print(f"Test accuracy at that epoch: {net.score(*parts['test']):.4f}")
        # TODO 4: plot both accuracies and both losses over the epochs.
    except NotImplementedError as exc:
        print(f"Starter stops here: {exc}")


if __name__ == "__main__":
    main()
