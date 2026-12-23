"""Solution for Chapter 16, Exercise 5: Property-Based Test.

Property: multiplying every feature by the same factor multiplies every distance by that
factor, so the nearest centroid stays the nearest and K-Means must return the same labels.
``labels_survive_scaling`` checks this for one dataset and one factor, and the search in
``find_counterexample`` tries it on many random datasets. A property-based test looks for
one input that breaks the rule, so more inputs make it a stronger test.

At a factor of 1e-6 the property fails, and the reason is not the mathematics but the
stopping rule. K-Means stops when the centroids move by at most ``tol`` (1e-4), and ``tol``
is an absolute length. After the scaling, even the first big step of the centroids is
shorter than that, so the algorithm stops after one iteration with unfinished clusters.
Multiplying ``tol`` by the same factor repairs it.

Run from the repository root::

    python topics/ch16_production_software/exercises/ex05_property_based_test/solution.py
"""

from __future__ import annotations

import numpy as np
from ml_from_scratch import KMeans

TOL = 1e-4  # the default of KMeans
FACTORS = (0.1, 0.5, 2.0, 10.0, 100.0)


def make_random_data(seed: int) -> tuple[np.ndarray, int]:
    """A random dataset: size, dimension, number of clusters and overlap all vary."""
    rng = np.random.default_rng(seed)
    n_clusters = int(rng.integers(2, 6))
    n_features = int(rng.integers(1, 5))
    centers = rng.uniform(-10, 10, size=(n_clusters, n_features))
    members = rng.integers(0, n_clusters, size=int(rng.integers(50, 200)))
    noise = rng.uniform(0.5, 3.0) * rng.standard_normal((len(members), n_features))
    return centers[members] + noise, n_clusters


def fit_kmeans(X: np.ndarray, n_clusters: int, tol: float = TOL) -> KMeans:
    """K-Means with the same ``random_state`` every time, so only X (and tol) can differ."""
    return KMeans(n_clusters=n_clusters, n_init=1, tol=tol, random_state=42).fit(X)


def labels_survive_scaling(
    X: np.ndarray, n_clusters: int, factor: float, scale_tol: bool = False
) -> bool:
    """True if ``factor * X`` gets exactly the labels of ``X``."""
    if factor <= 0:
        raise ValueError(f"factor must be positive, got {factor}")
    before = fit_kmeans(X, n_clusters)
    after = fit_kmeans(factor * X, n_clusters, tol=TOL * factor if scale_tol else TOL)
    return bool(np.array_equal(before.labels_, after.labels_))


def find_counterexample(factor: float, n_datasets: int = 30, scale_tol: bool = False) -> int | None:
    """Seed of the first random dataset that breaks the property, or None."""
    for seed in range(n_datasets):
        X, n_clusters = make_random_data(seed)
        if not labels_survive_scaling(X, n_clusters, factor, scale_tol):
            return seed
    return None


def first_centroid_movement(X: np.ndarray, n_clusters: int) -> float:
    """How far the centroids move in the first iteration (what ``tol`` is compared with)."""
    kmeans = KMeans(n_clusters=n_clusters, n_init=1, random_state=42)
    start = kmeans._initialize_centroids(X, np.random.default_rng(42))
    one_step = KMeans(n_clusters=n_clusters, init=start, max_iter=1).fit(X)
    return float(np.linalg.norm(one_step.cluster_centers_ - start))


def main() -> None:
    print("Chapter 16, Exercise 5: property-based test for K-Means")
    print("\nSame labels after multiplying every feature by a factor (30 random datasets)?")
    for factor in FACTORS:
        seed = find_counterexample(factor)
        print(f"  factor {factor:<6g} {'holds' if seed is None else f'BROKEN by seed {seed}'}")

    tiny = 1e-6
    seed = find_counterexample(tiny)
    print(f"  factor {tiny:<6g} {'holds' if seed is None else f'BROKEN by seed {seed}'}")
    assert seed is not None
    X, n_clusters = make_random_data(seed)
    before, after = fit_kmeans(X, n_clusters), fit_kmeans(tiny * X, n_clusters)
    changed = int(np.sum(before.labels_ != after.labels_))
    print(f"\nWhy: dataset {seed}, tol = {TOL:g}")
    print("                    first centroid movement   iterations")
    print(f"  original data     {first_centroid_movement(X, n_clusters):<25.2e} {before.n_iter_}")
    print(
        f"  data times {tiny:g}  {first_centroid_movement(tiny * X, n_clusters):<25.2e} "
        f"{after.n_iter_}"
    )
    print(f"  {changed} of {len(X)} points end in another cluster.")
    print(
        "The movement is far below tol in the first step, so the algorithm believes it has\n"
        "converged and stops too early."
    )
    fixed = find_counterexample(tiny, scale_tol=True)
    print(f"With tol multiplied by the same factor: {'holds' if fixed is None else 'broken'}.")


if __name__ == "__main__":
    main()
