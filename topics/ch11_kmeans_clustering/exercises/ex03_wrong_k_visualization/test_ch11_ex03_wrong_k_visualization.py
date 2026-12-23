"""Tests for Chapter 11, Exercise 3: Wrong K Visualization."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def blobs(solution):
    return solution.make_four_blobs()


def test_k2_merges_three_blobs(solution, blobs) -> None:
    X, y = blobs
    model = solution.fit_kmeans(X, 2, random_state=0)
    # Blob 3 stands apart; the chapter's figure shows the other three merged.
    assert solution.merged_blobs(y, model.labels_) == [(0, 1, 2), (3,)]
    assert model.inertia_ == pytest.approx(1190.78, abs=0.01)


def test_k4_recovers_the_blobs(solution, blobs) -> None:
    X, y = blobs
    model = solution.fit_kmeans(X, 4, random_state=0)
    assert solution.merged_blobs(y, model.labels_) == [(0,), (1,), (2,), (3,)]
    assert solution.cluster_purity(y, model.labels_).min() == 1.0


def test_k8_splits_every_blob_in_two(solution, blobs) -> None:
    X, y = blobs
    model = solution.fit_kmeans(X, 8, random_state=0)
    assert solution.split_counts(y, model.labels_) == {0: 2, 1: 2, 2: 2, 3: 2}
    # The pieces do not mix blobs, apart from a border point or two.
    assert solution.cluster_purity(y, model.labels_).min() > 0.95


def test_contingency_counts_every_point(solution, blobs) -> None:
    X, y = blobs
    labels = solution.fit_kmeans(X, 3, n_init=3, random_state=0).labels_
    counts = solution.contingency(y, labels)
    assert counts.shape == (4, 3)
    assert counts.sum() == len(y)
    np.testing.assert_array_equal(counts.sum(axis=1), np.bincount(y))


def test_inertia_decreases_with_k(solution, blobs) -> None:
    X, _ = blobs
    inertias = solution.inertia_by_k(X, [2, 4, 8], n_init=5, random_state=0)
    assert inertias[8] < inertias[4] < inertias[2]
    # The true K gives a big drop; going from 4 to 8 gains comparatively little.
    assert (inertias[2] - inertias[4]) > 5 * (inertias[4] - inertias[8])


def test_plot_is_written(solution, blobs) -> None:
    X, _ = blobs
    models = {k: solution.fit_kmeans(X, k, n_init=2, random_state=0) for k in (2, 8)}
    assert Path(solution.plot_wrong_k(X, models)).exists()


def test_starter_is_importable(starter) -> None:
    assert starter.__doc__


@pytest.mark.slow
def test_main_runs_end_to_end(solution) -> None:
    out = solution.main()
    assert out["inertias"][8] < out["inertias"][4]
    assert Path("figures/generated/wrong_k_visualization.png").exists()
