"""
Solution for Exercise 4: Margin Width vs C
Chapter 9 - Support Vector Machines
Difficulty: Medium

Add a method that recovers w = sum_i alpha_i y_i x_i from the dual coefficients
and returns the margin width 2 / ||w||. Train a linear SVM for C in
{0.01, 0.1, 1, 10, 100}, plot the width against C, and cross-check the result
with ``LinearSVM``, which learns w directly.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np

from ml_from_scratch import KernelSVM, LinearSVM

FIGURE_PATH = "figures/generated/margin_width_vs_C.png"
C_VALUES = (0.01, 0.1, 1.0, 10.0, 100.0)


class MarginSVM(KernelSVM):
    """``KernelSVM`` that can report the margin of a linear kernel."""

    def weight_vector(self) -> np.ndarray:
        """w = sum_i alpha_i y_i x_i over the support vectors."""
        if self.kernel != "linear":
            raise ValueError("w lives in the input space only for kernel='linear'")
        if self.dual_coef_ is None or self.support_vectors_ is None:
            raise RuntimeError("fit the model first")
        return self.dual_coef_.ravel() @ self.support_vectors_  # dual_coef_ = alpha_i * y_i

    def margin_width(self) -> float:
        """Margin width 2 / ||w||."""
        return float(2.0 / np.linalg.norm(self.weight_vector()))


def make_overlapping_data(n_samples: int = 150, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Two Gaussian clusters that overlap, so every C has some slack to trade."""
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1], n_samples // 2)
    centers = np.array([[-1.5, -0.5], [1.5, 0.5]])
    return centers[y] + rng.normal(size=(len(y), 2)), y


def margin_sweep(X: np.ndarray, y: np.ndarray, C_values=C_VALUES) -> list[dict]:
    """Margin width from the dual solver and from the primal solver, per C."""
    results = []
    for C in C_values:
        dual = MarginSVM(C=C, kernel="linear", selection="max_violation").fit(X, y)
        primal = LinearSVM(C=C, random_state=0).fit(X, y)
        results.append({
            "C": C,
            "width": dual.margin_width(),
            "width_primal": float(2.0 / np.linalg.norm(primal.coef_)),
            "n_sv": len(dual.support_),
            "train_acc": dual.score(X, y),
        })
    return results


def plot_widths(results: list[dict], path: str = FIGURE_PATH) -> str:
    """Margin width against C on a log axis."""
    C = [r["C"] for r in results]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogx(C, [r["width"] for r in results], "o-", label="KernelSVM (dual)")
    ax.semilogx(C, [r["width_primal"] for r in results], "s--", label="LinearSVM (primal)")
    ax.set(xlabel="C", ylabel="margin width 2 / ||w||", title="Margin width vs C")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main() -> list[dict]:
    X, y = make_overlapping_data()
    results = margin_sweep(X, y)
    print(f"Linear SVM on {len(X)} overlapping points")
    print(f"{'C':>7} {'width':>7} {'primal':>7} {'SVs':>4} {'train acc':>9}")
    for r in results:
        print(f"{r['C']:>7g} {r['width']:>7.3f} {r['width_primal']:>7.3f} {r['n_sv']:>4} "
              f"{r['train_acc']:>9.3f}")
    widths = np.array([r["width"] for r in results])
    print(f"\nEvery step up in C narrows the margin: {bool(np.all(np.diff(widths) < 0))}")
    print("LinearSVM also shrinks the intercept a little and is stochastic, so its widths")
    print("are close to the dual ones but not equal. A large C slows its convergence.")
    print(f"Saved {plot_widths(results)}")
    return results


if __name__ == "__main__":
    main()
