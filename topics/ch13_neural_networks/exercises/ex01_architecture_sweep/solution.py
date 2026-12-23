"""Chapter 13, Exercise 1 (Easy): Architecture Sweep.

Train a tiny network ``[13, 4, 1]``, the chapter's ``[13, 16, 8, 1]`` and a much larger
``[13, 64, 32, 16, 1]`` on the unique rows of the heart disease data. Compare the loss
curves, the training accuracy, the test accuracy and the gap between the two.

With 61 test patients, one patient is worth 0.016 of accuracy, so a single split says
little. The sweep is therefore repeated on five splits and averaged.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch13_network import NeuralNetwork, Split, load_heart_split

SEED = 42
ARCHITECTURES: tuple[tuple[int, ...], ...] = ((13, 4, 1), (13, 16, 8, 1), (13, 64, 32, 16, 1))
FIGURE = "figures/generated/ch13_ex01_loss_curves.png"


def count_parameters(layer_sizes: tuple[int, ...]) -> int:
    """Number of weights plus biases."""
    return sum((n_in + 1) * n_out for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:]))


def train_architecture(
    layer_sizes: tuple[int, ...], split: Split, epochs: int = 2000, seed: int = SEED
) -> dict:
    """Train one network. Returns ``train_acc``, ``test_acc``, ``gap`` and ``losses``."""
    X_train, X_test, y_train, y_test = split
    net = NeuralNetwork(layer_sizes, learning_rate=0.1, epochs=epochs, random_state=seed)
    losses = net.fit(X_train, y_train)
    train_acc, test_acc = net.score(X_train, y_train), net.score(X_test, y_test)
    return {
        "train_acc": train_acc,
        "test_acc": test_acc,
        "gap": train_acc - test_acc,
        "losses": losses,
    }


def sweep(epochs: int = 2000, split_seed: int = SEED) -> dict[tuple[int, ...], dict]:
    """Train every architecture on the same split."""
    split = load_heart_split(split_seed)
    return {sizes: train_architecture(sizes, split, epochs) for sizes in ARCHITECTURES}


def mean_over_splits(runs: list[dict], key: str) -> dict[tuple[int, ...], float]:
    """Average ``key`` over several ``sweep`` results, for each architecture."""
    return {sizes: float(np.mean([run[sizes][key] for run in runs])) for sizes in ARCHITECTURES}


def plot_losses(results: dict[tuple[int, ...], dict], path: str = FIGURE) -> Path:
    """Save the training-loss curve of every architecture."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    for sizes, result in results.items():
        ax.plot(result["losses"], label=str(list(sizes)))
    ax.set(xlabel="Epoch", ylabel="Training loss", yscale="log", title="Loss by architecture")
    ax.legend()
    fig.tight_layout()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target


def main() -> dict:
    runs = [sweep(split_seed=seed) for seed in (SEED, 0, 1, 2, 3)]
    print("Chapter 13, Exercise 1: Architecture Sweep (unique rows, 2000 epochs)")
    print(f"{'Network':<20}{'Params':>7}{'Loss':>9}{'Train':>8}{'Test':>8}{'Gap':>8}  (split 42)")
    for sizes, r in runs[0].items():
        print(
            f"{str(list(sizes)):<20}{count_parameters(sizes):>7}{r['losses'][-1]:>9.4f}"
            f"{r['train_acc']:>8.4f}{r['test_acc']:>8.4f}{r['gap']:>8.4f}"
        )
    means = {key: mean_over_splits(runs, key) for key in ("train_acc", "test_acc", "gap")}
    print("Mean over 5 splits")
    for sizes in ARCHITECTURES:
        print(
            f"{str(list(sizes)):<36}{means['train_acc'][sizes]:>8.4f}"
            f"{means['test_acc'][sizes]:>8.4f}{means['gap'][sizes]:>8.4f}"
        )
    print(f"Saved {plot_losses(runs[0])}")
    return {"runs": runs, "means": means}


if __name__ == "__main__":
    main()
