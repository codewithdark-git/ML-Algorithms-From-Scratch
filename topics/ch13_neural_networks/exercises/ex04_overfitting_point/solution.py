"""Chapter 13, Exercise 4 (Medium): Overfitting Point.

Hold out 20% of the training rows of the unique-rows split as a validation set. Record
the loss and the accuracy on both parts after every epoch, find the epoch where the
validation accuracy peaks, and report the test accuracy once, for that epoch.

The test set takes no part in choosing the epoch. The network keeps a copy of its
weights from the best epoch so far, so nothing has to be retrained.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch13_network import NeuralNetwork, load_unique_rows

SEED = 42
LAYER_SIZES = (13, 16, 8, 1)
FIGURE = "figures/generated/ch13_ex04_overfitting_point.png"

Rows = tuple[np.ndarray, np.ndarray]


def load_three_way_split(seed: int = SEED) -> dict[str, Rows]:
    """Standardized ``{"train": (X, y), "val": (X, y), "test": (X, y)}``.

    The test rows are the chapter's 61. The other 241 are split again, 192 for training
    and 49 for validation. Mean and standard deviation come from the 192 rows.
    """
    X, y = load_unique_rows()
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=0.2, random_state=seed, stratify=y_rest
    )
    mean, std = X_train.mean(axis=0), X_train.std(axis=0)
    parts = {"train": (X_train, y_train), "val": (X_val, y_val), "test": (X_test, y_test)}
    return {name: ((X_part - mean) / std, y_part) for name, (X_part, y_part) in parts.items()}


def train_with_history(net: NeuralNetwork, train: Rows, val: Rows) -> dict[str, np.ndarray]:
    """Train ``net`` and leave it with the weights of its best validation epoch.

    Returns ``train_loss``, ``val_loss``, ``train_acc`` and ``val_acc``, each measured
    after the epoch's update.
    """
    y_column = np.asarray(train[1], dtype=float).reshape(-1, 1)
    history: dict[str, list[float]] = {
        name: [] for name in ("train_loss", "val_loss", "train_acc", "val_acc")
    }
    best_acc = -1.0
    best_weights, best_biases = net.weights, net.biases
    for _ in range(net.epochs):
        net.step(train[0], y_column)
        for name, (X, y) in (("train", train), ("val", val)):
            output = net.forward(X)
            history[f"{name}_loss"].append(net.loss(np.reshape(y, (-1, 1)), output))
            history[f"{name}_acc"].append(float(np.mean((output.ravel() >= 0.5) == y)))
        if history["val_acc"][-1] > best_acc:  # ">" keeps the first epoch of a tie
            best_acc = history["val_acc"][-1]
            best_weights = [W.copy() for W in net.weights]
            best_biases = [b.copy() for b in net.biases]
    net.weights, net.biases = best_weights, best_biases
    return {name: np.array(values) for name, values in history.items()}


def find_peak_epoch(val_acc: np.ndarray) -> int:
    """First epoch, counted from 1, with the highest validation accuracy."""
    return int(np.argmax(val_acc)) + 1


def plot_history(history: dict[str, np.ndarray], peak: int, path: str = FIGURE) -> Path:
    """Save accuracy and loss over the epochs, with the peak marked."""
    import matplotlib.pyplot as plt

    epochs = np.arange(1, len(history["val_acc"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, kind, label in zip(axes, ("acc", "loss"), ("Accuracy", "Loss")):
        ax.plot(epochs, history[f"train_{kind}"], label="training")
        ax.plot(epochs, history[f"val_{kind}"], label="validation")
        ax.axvline(peak, color="gray", linestyle="--", label=f"epoch {peak}")
        ax.set(xlabel="Epoch", ylabel=label)
        ax.legend()
    fig.tight_layout()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target


def run_experiment(epochs: int = 2000, seed: int = SEED) -> dict:
    """Train once, choose the epoch on the validation rows, then score the test rows once."""
    parts = load_three_way_split(seed)
    net = NeuralNetwork(LAYER_SIZES, learning_rate=0.1, epochs=epochs, random_state=seed)
    history = train_with_history(net, parts["train"], parts["val"])
    return {
        "history": history,
        "peak_epoch": find_peak_epoch(history["val_acc"]),
        "lowest_val_loss_epoch": int(np.argmin(history["val_loss"])) + 1,
        "test_acc": net.score(*parts["test"]),
        "net": net,
        "parts": parts,
    }


def main() -> dict:
    result = run_experiment()
    history, peak = result["history"], result["peak_epoch"]
    print("Chapter 13, Exercise 4: Overfitting Point (unique rows, [13, 16, 8, 1])")
    print(f"Rows: {', '.join(f'{name} {len(y)}' for name, (_, y) in result['parts'].items())}")
    print(f"{'Epoch':>6}{'Train loss':>12}{'Val loss':>10}{'Train acc':>11}{'Val acc':>9}")
    for epoch in sorted({1, peak, result["lowest_val_loss_epoch"], 500, 1000, 2000}):
        row = {name: values[epoch - 1] for name, values in history.items()}
        print(
            f"{epoch:>6}{row['train_loss']:>12.4f}{row['val_loss']:>10.4f}"
            f"{row['train_acc']:>11.4f}{row['val_acc']:>9.4f}"
        )
    print(f"Validation accuracy peaks at epoch {peak}")
    print(f"Validation loss is lowest at epoch {result['lowest_val_loss_epoch']}")
    print(f"Test accuracy at epoch {peak}: {result['test_acc']:.4f}")
    print(f"Saved {plot_history(history, peak)}")
    return result


if __name__ == "__main__":
    main()
