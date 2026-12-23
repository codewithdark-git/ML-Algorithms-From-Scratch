"""Chapter 13, Exercise 3 (Medium): L2 Regularization.

Add the penalty ``(lam / 2) * sum(w^2)`` to the loss of the chapter's network. It covers
the weights and not the biases, and its gradient with respect to a weight ``w`` is
``lam * w``. Train on the unique rows with several values of ``lam`` between 0.001 and 1
and compare the gap between training and test accuracy.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch13_network import NeuralNetwork, largest_error, load_heart_split

SEED = 42
LAYER_SIZES = (13, 16, 8, 1)
LAMBDAS = (0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
FIGURE = "figures/generated/ch13_ex03_l2_sweep.png"


class L2Network(NeuralNetwork):
    """The chapter's network with an L2 penalty of strength ``lam`` on its weights."""

    def __init__(self, layer_sizes, lam: float = 0.0, **kwargs) -> None:
        if lam < 0:
            raise ValueError(f"lam must not be negative, got {lam}")
        super().__init__(layer_sizes, **kwargs)
        self.lam = lam

    def weight_sum_of_squares(self) -> float:
        """``sum(w^2)`` over all layers, biases excluded."""
        return float(sum(np.sum(W**2) for W in self.weights))

    def loss(self, y: np.ndarray, output: np.ndarray) -> float:
        return super().loss(y, output) + 0.5 * self.lam * self.weight_sum_of_squares()

    def backward(self, y: np.ndarray, output: np.ndarray):
        dW, db = super().backward(y, output)
        return [grad + self.lam * W for grad, W in zip(dW, self.weights)], db


def train_with_lambda(lam: float, split, epochs: int = 2000, seed: int = SEED) -> dict:
    """Train one network. Returns the accuracies, their gap and ``sum(w^2)``."""
    X_train, X_test, y_train, y_test = split
    net = L2Network(LAYER_SIZES, lam, learning_rate=0.1, epochs=epochs, random_state=seed)
    net.fit(X_train, y_train)
    train_acc, test_acc = net.score(X_train, y_train), net.score(X_test, y_test)
    return {
        "train_acc": train_acc,
        "test_acc": test_acc,
        "gap": train_acc - test_acc,
        "sum_sq": net.weight_sum_of_squares(),
    }


def sweep(lambdas=LAMBDAS, epochs: int = 2000, split_seed: int = SEED) -> dict[float, dict]:
    """Train one network per ``lam``, all from the same start and on the same split."""
    split = load_heart_split(split_seed)
    return {lam: train_with_lambda(lam, split, epochs) for lam in lambdas}


def plot_sweep(results: dict[float, dict], path: str = FIGURE) -> Path:
    """Save training and test accuracy against ``lam``."""
    import matplotlib.pyplot as plt

    positions = np.arange(len(results))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(positions, [r["train_acc"] for r in results.values()], "o-", label="training")
    ax.plot(positions, [r["test_acc"] for r in results.values()], "s-", label="test")
    ax.set_xticks(positions, [str(lam) for lam in results])
    ax.set(xlabel="lambda", ylabel="Accuracy", title="L2 penalty on the unique rows")
    ax.legend()
    fig.tight_layout()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target


def main() -> dict[float, dict]:
    print("Chapter 13, Exercise 3: L2 Regularization (unique rows, [13, 16, 8, 1], 2000 epochs)")
    rng = np.random.default_rng(0)
    X_check, y_check = rng.standard_normal((20, 13)), rng.integers(0, 2, 20)
    error = largest_error(L2Network(LAYER_SIZES, 0.1, random_state=SEED), X_check, y_check)
    print(f"Gradient check with lambda = 0.1, largest error: {error:.1e}")

    results = sweep()
    others = [sweep(split_seed=seed) for seed in (0, 1)]
    print(f"{'lambda':>7}{'Train':>9}{'Test':>9}{'Gap':>9}{'sum w^2':>10}   mean test, 3 splits")
    for lam, r in results.items():
        mean = np.mean([run[lam]["test_acc"] for run in [results, *others]])
        print(
            f"{lam:>7}{r['train_acc']:>9.4f}{r['test_acc']:>9.4f}{r['gap']:>9.4f}"
            f"{r['sum_sq']:>10.3f}{mean:>12.4f}"
        )
    print(f"Saved {plot_sweep(results)}")
    return results


if __name__ == "__main__":
    main()
