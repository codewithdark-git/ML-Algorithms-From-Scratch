"""Chapter 13, Exercise 6 (Hard): Mini-Batch Training -- starter.

Give the chapter's network a mini-batch ``fit`` and compare it with full-batch training on
the unique rows of the heart data. The full-batch network and the data split are provided by
``ch13_network.py``; fill in the TODOs.

Run: python scripts/run_exercise.py --chapter 13 --exercise 6 --variant starter
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch13_network import NeuralNetwork, load_heart_split

SEED = 42
LAYER_SIZES = (13, 16, 8, 1)
BATCH_SIZES: tuple[int | None, ...] = (None, 64, 32, 8)  # None is the full training set


def minibatches(
    n_samples: int, batch_size: int, rng: np.random.Generator
) -> Iterator[np.ndarray]:
    """Row indices of each batch of one epoch. The last batch may be smaller."""
    # TODO 1: shuffle the indices 0..n_samples-1 once with rng.permutation, then cut them
    #         into slices of batch_size. Raise ValueError if batch_size is below 1.
    raise NotImplementedError("TODO 1: cut one shuffled epoch into batches")


class MiniBatchNetwork(NeuralNetwork):
    """The chapter's network trained on ``batch_size`` random rows per update."""

    def __init__(self, layer_sizes, batch_size: int | None = 32, random_state=None, **kwargs):
        super().__init__(layer_sizes, random_state=random_state, **kwargs)
        self.batch_size = batch_size
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> list[float]:
        """Train for ``epochs`` passes over the rows; return the full training loss before
        the first epoch and after each one."""
        # TODO 2: in every epoch, call self.step(X[rows], y[rows]) for each batch of rows.
        #         ``y`` has to be a column of shape (m, 1). Count the updates in
        #         self.n_updates and time them with time.perf_counter.
        raise NotImplementedError("TODO 2: write the mini-batch training loop")


def main() -> None:
    X_train, X_test, y_train, y_test = load_heart_split(SEED)
    try:
        sizes = [len(b) for b in minibatches(len(X_train), 64, np.random.default_rng(SEED))]
        print(f"Batches of one epoch with batch size 64: {sizes}")
        for batch_size in BATCH_SIZES:
            net = MiniBatchNetwork(LAYER_SIZES, batch_size, random_state=SEED, epochs=300)
            losses = net.fit(X_train, y_train)
            print(f"batch {batch_size}: loss {losses[-1]:.4f}, test {net.score(X_test, y_test):.4f}")
        # TODO 3: for each batch size, report the updates, the seconds and the first epoch
        #         with a training loss below 0.1.
    except NotImplementedError as exc:
        print(f"Starter stops here: {exc}")


if __name__ == "__main__":
    main()
