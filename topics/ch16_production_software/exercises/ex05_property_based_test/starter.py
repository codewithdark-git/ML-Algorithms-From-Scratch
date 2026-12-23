"""Starter for Chapter 16, Exercise 5: Property-Based Test.

Check that K-Means gives the same labels after every feature is multiplied by 10. Try many
random datasets, not one. Then try a factor of 1e-6 and explain the result: compare the
movement of the centroids with ``tol``. The random data are provided. Fill in the TODOs,
then run::

    python scripts/run_exercise.py --chapter 16 --exercise 5 --variant starter
"""

from __future__ import annotations

import numpy as np
from ml_from_scratch import KMeans  # noqa: F401 - used once the TODOs are filled in


def make_random_data(seed: int) -> tuple[np.ndarray, int]:
    """A random dataset: size, dimension, number of clusters and overlap all vary. Provided."""
    rng = np.random.default_rng(seed)
    n_clusters = int(rng.integers(2, 6))
    n_features = int(rng.integers(1, 5))
    centers = rng.uniform(-10, 10, size=(n_clusters, n_features))
    members = rng.integers(0, n_clusters, size=int(rng.integers(50, 200)))
    noise = rng.uniform(0.5, 3.0) * rng.standard_normal((len(members), n_features))
    return centers[members] + noise, n_clusters


def labels_survive_scaling(X: np.ndarray, n_clusters: int, factor: float) -> bool:
    """True if ``factor * X`` gets exactly the labels of ``X``."""
    # TODO 1: fit KMeans(n_clusters=..., n_init=1, random_state=42) on X and on factor * X
    # and compare the two labels_ arrays.
    raise NotImplementedError("TODO: implement labels_survive_scaling")


def find_counterexample(factor: float, n_datasets: int = 30) -> int | None:
    """Seed of the first random dataset that breaks the property, or None."""
    # TODO 2: loop over the seeds, stop at the first dataset whose labels change.
    raise NotImplementedError("TODO: implement find_counterexample")


def main() -> None:
    print("Chapter 16, Exercise 5 (starter): property-based test for K-Means")
    X, n_clusters = make_random_data(0)
    try:
        print(f"One dataset, factor 10: same labels? {labels_survive_scaling(X, n_clusters, 10)}")
        for factor in (0.1, 10, 100, 1e-6):
            print(f"factor {factor:g}: first counterexample {find_counterexample(factor)}")
        # TODO 3: for the dataset that breaks at 1e-6, print n_iter_ for both runs and compare
        # the first movement of the centroids with tol=1e-4. What happens if you scale tol too?
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
