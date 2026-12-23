"""Chapter 13, Exercise 2 (Easy): Tanh Activation.

Replace ReLU with tanh in the hidden layers of the chapter's network, retrain on the
unique rows and compare convergence speed and final accuracy.

Both networks start from the same weights. "Convergence speed" is the first epoch
whose training loss is below a fixed threshold.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch13_network import NeuralNetwork, largest_error, load_heart_split

SEED = 42
LAYER_SIZES = (13, 16, 8, 1)
THRESHOLDS = (0.4, 0.3, 0.2, 0.1)
FIGURE = "figures/generated/ch13_ex02_relu_vs_tanh.png"


def tanh(z: np.ndarray) -> np.ndarray:
    """``(e^z - e^-z) / (e^z + e^-z)``, written so that it cannot overflow.

    ``e^z`` overflows for ``z`` above about 709. Dividing the top and the bottom by
    ``e^|z|`` leaves only ``e^(-2|z|)``, which is at most 1.
    """
    z = np.asarray(z, dtype=float)
    e = np.exp(-2.0 * np.abs(z))
    return np.sign(z) * (1.0 - e) / (1.0 + e)


def tanh_derivative(z: np.ndarray) -> np.ndarray:
    """``1 - tanh(z)^2``."""
    return 1.0 - tanh(z) ** 2


class TanhNetwork(NeuralNetwork):
    """The chapter's network with tanh hidden layers. The output stays a sigmoid."""

    def hidden(self, z: np.ndarray) -> np.ndarray:
        return tanh(z)

    def hidden_derivative(self, z: np.ndarray) -> np.ndarray:
        return tanh_derivative(z)


def epochs_to_threshold(losses: list[float], threshold: float) -> int | None:
    """First epoch, counted from 1, whose loss is below ``threshold``; None if there is none."""
    below = np.flatnonzero(np.asarray(losses) < threshold)
    return int(below[0]) + 1 if below.size else None


def compare_activations(
    epochs: int = 2000, seed: int = SEED, split_seed: int = SEED
) -> dict[str, dict]:
    """Train both networks from the same start on the same split."""
    X_train, X_test, y_train, y_test = load_heart_split(split_seed)
    results = {}
    for name, network in (("relu", NeuralNetwork), ("tanh", TanhNetwork)):
        net = network(LAYER_SIZES, learning_rate=0.1, epochs=epochs, random_state=seed)
        losses = net.fit(X_train, y_train)
        results[name] = {
            "losses": losses,
            "train_acc": net.score(X_train, y_train),
            "test_acc": net.score(X_test, y_test),
        }
    return results


def plot_losses(results: dict[str, dict], path: str = FIGURE) -> Path:
    """Save both training-loss curves."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    for name, result in results.items():
        ax.plot(result["losses"], label=name)
    ax.set(xlabel="Epoch", ylabel="Training loss", yscale="log", title="ReLU against tanh")
    ax.legend()
    fig.tight_layout()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target


def main() -> dict[str, dict]:
    print("Chapter 13, Exercise 2: Tanh Activation (unique rows, [13, 16, 8, 1], 2000 epochs)")
    rng = np.random.default_rng(0)
    X_check, y_check = rng.standard_normal((20, 13)), rng.integers(0, 2, 20)
    error = largest_error(TanhNetwork(LAYER_SIZES, random_state=SEED), X_check, y_check)
    print(f"Gradient check, largest error: {error:.1e}")

    results = compare_activations()
    print(f"{'Hidden':<8}{'Loss':>8}{'Train':>8}{'Test':>8}   first epoch with loss below")
    print(" " * 32 + "".join(f"{t:>8}" for t in THRESHOLDS))
    for name, r in results.items():
        speeds = "".join(f"{str(epochs_to_threshold(r['losses'], t)):>8}" for t in THRESHOLDS)
        print(f"{name:<8}{r['losses'][-1]:>8.4f}{r['train_acc']:>8.4f}{r['test_acc']:>8.4f}{speeds}")

    others = [compare_activations(split_seed=seed) for seed in (0, 1, 2, 3)]
    for name in results:
        mean = np.mean([run[name]["test_acc"] for run in [results, *others]])
        print(f"{name}: mean test accuracy over 5 splits {mean:.4f}")
    print(f"Saved {plot_losses(results)}")
    return results


if __name__ == "__main__":
    main()
