"""Tests for Chapter 11, Exercise 5: Non-Spherical Failure."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def datasets(solution):
    return solution.load_datasets(random_state=0)


@pytest.fixture(scope="module")
def results(solution, datasets):
    return solution.compare_models(datasets, random_state=0)


def test_kmeans_cannot_separate_the_moons(results) -> None:
    moons = results["moons"]
    # Better than a coin flip, but about a quarter of the points are on the wrong side.
    assert 0.6 < moons["kmeans_accuracy"] < 0.85
    # The true crescents have the higher inertia, so this is not a bad start.
    assert moons["true_inertia"] > 1.2 * moons["kmeans_inertia"]


def test_boundary_is_the_perpendicular_bisector(solution, datasets, results) -> None:
    X, _ = datasets["moons"]
    model = results["moons"]["kmeans"]
    np.testing.assert_array_equal(
        solution.bisector_labels(X, model.cluster_centers_), model.labels_
    )


def test_partition_inertia_matches_the_model(solution, datasets, results) -> None:
    X, _ = datasets["moons"]
    model = results["moons"]["kmeans"]
    assert solution.partition_inertia(X, model.labels_) == pytest.approx(model.inertia_, rel=1e-6)
    # Three groups with means 1, 10 and 20: 1 + 1, 0 and 4 + 4.
    line = np.array([[0.0], [2.0], [10.0], [18.0], [22.0]])
    assert solution.partition_inertia(line, np.array([0, 0, 1, 2, 2])) == pytest.approx(10.0)


def test_mixture_follows_stretched_blobs_but_not_curves(results) -> None:
    stretched = results["stretched blobs"]
    assert stretched["gmm_accuracy"] > 0.98
    assert stretched["kmeans_accuracy"] < 0.95
    assert results["moons"]["gmm_accuracy"] < 0.95
    assert results["circles"]["gmm_accuracy"] < 0.7
    assert results["circles"]["kmeans_accuracy"] < 0.7


def test_accuracy_ignores_cluster_names(solution) -> None:
    y = np.array([0, 0, 1, 1, 2, 2])
    assert solution.clustering_accuracy(y, np.array([2, 2, 0, 0, 1, 1])) == 1.0
    assert solution.clustering_accuracy(y, np.array([2, 2, 0, 0, 1, 0])) == pytest.approx(5 / 6)
    # Edge case: a cluster that received no points.
    assert solution.clustering_accuracy(y, np.zeros(6, dtype=int)) == pytest.approx(1 / 3)


def test_plot_is_written(solution, datasets, results) -> None:
    moons = {"moons": datasets["moons"]}
    assert Path(solution.plot_comparison(moons, results)).exists()


def test_starter_is_importable(starter) -> None:
    assert starter.__doc__
