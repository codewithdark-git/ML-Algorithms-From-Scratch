"""Chapter 13, Exercise 6 (Hard): Mini-Batch Training.

Give the chapter's network a mini-batch ``fit`` and compare it with full-batch training
on the unique rows of the heart data.

Every epoch shuffles the row indices once and cuts them into batches, so each row is
used exactly once per epoch and ``X`` and ``y`` stay paired. A batch of size ``b`` gives
``ceil(m / b)`` updates per epoch.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch13_network import NeuralNetwork, load_heart_split

SEED = 42
LAYER_SIZES = (13, 16, 8, 1)
BATCH_SIZES: tuple[int | None, ...] = (None, 64, 32, 8)  # None is the full training set
TARGET_LOSS = 0.1
FIGURE = "figures/generated/ch13_ex06_minibatch.png"


def minibatches(
    n_samples: int, batch_size: int, rng: np.random.Generator
) -> Iterator[np.ndarray]:
    """Row indices of each batch of one epoch. The last batch may be smaller."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    order = rng.permutation(n_samples)
    for start in range(0, n_samples, batch_size):
        yield order[start : start + batch_size]


class MiniBatchNetwork(NeuralNetwork):
    """The chapter's network trained on ``batch_size`` random rows per update."""

    def __init__(self, layer_sizes, batch_size: int | None = 32, random_state=None, **kwargs):
        super().__init__(layer_sizes, random_state=random_state, **kwargs)
        self.batch_size = batch_size
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> list[float]:
        """Train for ``epochs`` passes over the rows.

        Returns the loss on all training rows before the first epoch and after each one,
        so ``losses[e]`` belongs to epoch ``e``. ``seconds[e]`` is the training time up to
        that point, without the time for this extra loss.
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        m = len(X)
        batch_size = m if self.batch_size is None else min(self.batch_size, m)
        rng = np.random.default_rng(self.random_state)
        losses = [self.loss(y, self.forward(X))]
        self.seconds = [0.0]
        self.n_updates = 0
        for _ in range(self.epochs):
            start = time.perf_counter()
            for rows in minibatches(m, batch_size, rng):
                self.step(X[rows], y[rows])
                self.n_updates += 1
            self.seconds.append(self.seconds[-1] + time.perf_counter() - start)
            losses.append(self.loss(y, self.forward(X)))
        return losses


def train_with_batch_size(
    batch_size: int | None, split, epochs: int = 300, seed: int = SEED
) -> dict:
    """Train once and measure speed and final performance."""
    X_train, X_test, y_train, y_test = split
    net = MiniBatchNetwork(
        LAYER_SIZES, batch_size, random_state=seed, learning_rate=0.1, epochs=epochs
    )
    losses = np.array(net.fit(X_train, y_train))
    reached = np.flatnonzero(losses < TARGET_LOSS)
    return {
        "losses": losses,
        "n_updates": net.n_updates,
        "seconds": net.seconds[-1],
        "epochs_to_target": int(reached[0]) if reached.size else None,
        "seconds_to_target": net.seconds[reached[0]] if reached.size else None,
        "train_acc": net.score(X_train, y_train),
        "test_acc": net.score(X_test, y_test),
    }


def compare_batch_sizes(batch_sizes=BATCH_SIZES, epochs: int = 300) -> dict[str, dict]:
    """One run per batch size, all from the same initial weights and for the same epochs."""
    split = load_heart_split(SEED)
    return {
        "full" if size is None else str(size): train_with_batch_size(size, split, epochs)
        for size in batch_sizes
    }


def plot_losses(results: dict[str, dict], path: str = FIGURE) -> Path:
    """Save the training loss per epoch for every batch size."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    for name, result in results.items():
        ax.plot(result["losses"], label=f"batch {name}")
    ax.set(xlabel="Epoch", ylabel="Training loss", yscale="log", title="Mini-batch training")
    ax.legend()
    fig.tight_layout()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target


def main() -> dict[str, dict]:
    results = compare_batch_sizes()
    # Full batch once more with the chapter's 2000 epochs, enough to reach the target loss.
    long_run = train_with_batch_size(None, load_heart_split(SEED), epochs=2000)
    print("Chapter 13, Exercise 6: Mini-Batch Training (unique rows, [13, 16, 8, 1])")
    print(
        f"{'Batch':<6}{'Epochs':>7}{'Updates':>9}{'Seconds':>9}{'Loss':>9}{'Train':>8}{'Test':>8}"
        f"   loss < {TARGET_LOSS}: epoch, seconds"
    )
    for name, r in [*results.items(), ("full", long_run)]:
        reached = "not reached"
        if r["epochs_to_target"] is not None:
            reached = f"{r['epochs_to_target']}, {r['seconds_to_target']:.2f}"
        print(
            f"{name:<6}{len(r['losses']) - 1:>7}{r['n_updates']:>9}{r['seconds']:>9.2f}"
            f"{r['losses'][-1]:>9.4f}{r['train_acc']:>8.4f}{r['test_acc']:>8.4f}   {reached}"
        )
    print("Seconds depend on the machine; compare them only within one run.")
    print(f"Saved {plot_losses(results)}")
    return results


if __name__ == "__main__":
    main()
