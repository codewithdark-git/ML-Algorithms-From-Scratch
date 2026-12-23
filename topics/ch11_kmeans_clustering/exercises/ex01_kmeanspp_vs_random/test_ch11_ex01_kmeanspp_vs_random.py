"""Tests for Chapter 11, Exercise 1: K-Means++ vs Random."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def blobs(solution):
    return solution.make_four_blobs()


def test_inertia_matches_definition_and_sklearn(solution, blobs) -> None:
    from sklearn.cluster import KMeans as SkKMeans

    from ml_from_scratch import KMeans

    X, _ = blobs
    model = KMeans(n_clusters=4, init="k-means++", n_init=5, random_state=0).fit(X)
    sq = ((X[:, None, :] - model.cluster_centers_[None]) ** 2).sum(axis=2)
    assert model.inertia_ == pytest.approx(sq.min(axis=1).sum(), rel=1e-10)
    sk = SkKMeans(n_clusters=4, n_init=5, random_state=0).fit(X)
    assert model.inertia_ == pytest.approx(sk.inertia_, rel=1e-3)


def test_kmeanspp_is_more_consistent_than_random(solution, blobs) -> None:
    X, _ = blobs
    inertias, summaries = solution.compare_inits(X, n_runs=100, seed=0)
    assert set(inertias) == {"random", "kmeans++"}
    assert all(len(v) == 100 for v in inertias.values())
    pp, rnd = summaries["kmeans++"], summaries["random"]
    assert pp["std"] < rnd["std"]
    assert pp["mean"] < rnd["mean"]
    # Both reach the best solution, which the chapter reports as 212.01.
    assert pp["min"] == pytest.approx(212.01, abs=0.01)
    assert rnd["min"] == pytest.approx(212.01, abs=0.01)
    # About 1 run in 10 (K-Means++) and 1 in 5 (random) stops in a local minimum.
    assert pp["frac_near_best"] > rnd["frac_near_best"]
    # A bad run is more than twice as high, so the histogram has two separate groups.
    assert rnd["max"] > 2 * rnd["min"]


def test_runs_are_reproducible_and_bounded_below(solution, blobs) -> None:
    X, _ = blobs
    a = solution.run_inertias(X, "random", n_runs=5, seed=3)
    b = solution.run_inertias(X, "random", n_runs=5, seed=3)
    np.testing.assert_array_equal(a, b)
    _, summaries = solution.compare_inits(X, n_runs=5, seed=3)
    for s in summaries.values():
        assert 0.0 <= s["frac_near_best"] <= 1.0
        assert s["min"] <= s["mean"] <= s["max"]


def test_histogram_is_written(solution, blobs) -> None:
    X, _ = blobs
    inertias, _ = solution.compare_inits(X, n_runs=3, seed=0)
    path = solution.plot_inertia_histograms(inertias)
    assert Path(path).exists()


def test_score_is_negative_inertia(blobs) -> None:
    from ml_from_scratch import KMeans

    X, _ = blobs
    model = KMeans(n_clusters=4, n_init=2, random_state=0).fit(X)
    assert model.score(X) == pytest.approx(-model.inertia_, rel=1e-8)


def test_starter_is_importable(starter) -> None:
    assert starter.__doc__


@pytest.mark.slow
def test_main_runs_end_to_end(solution) -> None:
    summaries = solution.main()
    assert summaries["kmeans++"]["std"] < summaries["random"]["std"]
    assert Path("figures/generated/kmeanspp_vs_random.png").exists()
