"""
Starter for Exercise 4: Margin Width vs C
Chapter 9 - Support Vector Machines
Difficulty: Medium

Write a method that recovers w from the dual coefficients and returns the
margin width 2 / ||w||. Plot the width for C in {0.01, 0.1, 1, 10, 100} and
check that a larger C gives a narrower margin. Fill in the TODOs, then run this file.
"""

from __future__ import annotations

import numpy as np

from ml_from_scratch import KernelSVM

FIGURE_PATH = "figures/generated/margin_width_vs_C.png"
C_VALUES = (0.01, 0.1, 1.0, 10.0, 100.0)


class MarginSVM(KernelSVM):
    """``KernelSVM`` that can report the margin of a linear kernel."""

    def weight_vector(self) -> np.ndarray:
        """w = sum_i alpha_i y_i x_i over the support vectors."""
        # TODO: use self.dual_coef_ (alpha_i * y_i, shape (1, n_sv)) and
        # self.support_vectors_. Raise ValueError when self.kernel is not "linear".
        raise NotImplementedError("TODO: implement weight_vector")

    def margin_width(self) -> float:
        """Margin width 2 / ||w||."""
        # TODO
        raise NotImplementedError("TODO: implement margin_width")


def make_overlapping_data(n_samples: int = 150, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Two Gaussian clusters that overlap (provided)."""
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1], n_samples // 2)
    centers = np.array([[-1.5, -0.5], [1.5, 0.5]])
    return centers[y] + rng.normal(size=(len(y), 2)), y


def plot_widths(C_values, widths: list[float], path: str = FIGURE_PATH) -> str:
    """Plot margin width against C on a log axis; save to ``path`` and return it."""
    # TODO
    raise NotImplementedError("TODO: implement plot_widths")


def main() -> None:
    X, y = make_overlapping_data()
    print(f"Overlapping data: {len(X)} points")
    try:
        widths = []
        for C in C_VALUES:
            model = MarginSVM(C=C, kernel="linear", selection="max_violation").fit(X, y)
            print(f"C={C:g}: {len(model.support_)} support vectors")
            widths.append(model.margin_width())
        print("widths:", widths)
        print("Saved", plot_widths(C_VALUES, widths))
    except NotImplementedError as exc:
        print(f"Not done yet: {exc}")


if __name__ == "__main__":
    main()
