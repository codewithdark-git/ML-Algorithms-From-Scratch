"""Tests for Chapter 11, Exercise 4: Silhouette Score."""

from pathlib import Path

import numpy as np
import pytest


def test_matches_sklearn_and_maintained_metric(solution) -> None:
    from sklearn.metrics import silhouette_samples as sk_samples
    from sklearn.metrics import silhouette_score as sk_score

    from ml_from_scratch import silhouette_score as mfs_score

    rng = np.random.default_rng(0)
    X = rng.standard_normal((60, 3))
    labels = rng.integers(0, 4, size=60)
    np.testing.assert_allclose(solution.silhouette_samples(X, labels), sk_samples(X, labels),
                               atol=1e-10)
    assert solution.silhouette_score(X, labels) == pytest.approx(sk_score(X, labels), abs=1e-10)
    assert solution.silhouette_score(X, labels) == pytest.approx(mfs_score(X, labels), abs=1e-10)


def test_hand_computed_example(solution) -> None:
    # 1-D points: cluster A = {0, 1}, cluster B = {5}.
    X = np.array([[0.0], [1.0], [5.0]])
    labels = np.array([0, 0, 1])
    s = solution.silhouette_samples(X, labels)
    # Point 0: a = 1, b = 5 -> 0.8. Point 1: a = 1, b = 4 -> 0.75. Point 2 is alone -> 0.
    np.testing.assert_allclose(s, [0.8, 0.75, 0.0])


def test_invalid_cluster_counts_raise(solution) -> None:
    X = np.arange(8.0).reshape(4, 2)
    with pytest.raises(ValueError):
        solution.silhouette_samples(X, np.zeros(4))
    with pytest.raises(ValueError):
        solution.silhouette_samples(X, np.arange(4))


def test_values_in_range_and_label_permutation_invariant(solution) -> None:
    X, y = solution.make_four_blobs(n_per_blob=30, random_state=1)
    s = solution.silhouette_samples(X, y)
    assert np.all((s >= -1.0) & (s <= 1.0))
    perm = np.array([2, 0, 3, 1])
    assert solution.silhouette_score(X, perm[y]) == pytest.approx(solution.silhouette_score(X, y))


def test_best_k_on_blobs_and_iris(solution) -> None:
    X, _ = solution.make_four_blobs(n_per_blob=40, random_state=0)
    scores, _ = solution.silhouette_vs_k(X, k_values=range(2, 7), n_init=3, random_state=0)
    assert solution.best_k(scores) == 4
    assert scores[4] > 0.6

    X_iris, _ = solution.load_iris_data()
    scores, _ = solution.silhouette_vs_k(X_iris, k_values=range(2, 6), n_init=5, random_state=0)
    # On raw Iris the silhouette prefers K=2 (setosa vs the rest), about 0.68.
    assert solution.best_k(scores) == 2
    assert scores[2] == pytest.approx(0.68, abs=0.03)


def test_plot_is_written(solution) -> None:
    X, _ = solution.make_four_blobs(n_per_blob=20, random_state=0)
    res = solution.analyze(X, k_values=(2, 3, 4), n_init=2, random_state=0)
    assert Path(solution.plot_silhouette_analysis({"blobs": res})).exists()


def test_starter_is_importable(starter) -> None:
    assert starter.__doc__


@pytest.mark.slow
def test_main_runs_end_to_end(solution) -> None:
    results = solution.main()
    assert results["Four blobs (control)"]["best_k"] == 4
    assert Path("figures/generated/silhouette_score_analysis.png").exists()
