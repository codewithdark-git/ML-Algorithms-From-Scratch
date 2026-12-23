"""Tests for Chapter 12, Exercise 5: Iris Comparison."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def iris():
    from sklearn.datasets import load_iris

    return load_iris(return_X_y=True)


@pytest.fixture(scope="module")
def raw(solution, iris):
    return solution.compare(*iris)


def test_kmeans_matches_chapter_11(solution, iris, raw) -> None:
    assert raw["kmeans_ari"] == pytest.approx(0.730, abs=0.001)
    counts = solution.contingency(iris[1], raw["kmeans_labels"])
    assert sorted(counts.sum(axis=0)) == [38, 50, 62]


def test_mixture_agrees_more_with_the_species(solution, iris, raw) -> None:
    assert raw["gmm_ari"] == pytest.approx(0.904, abs=0.005)
    counts = solution.contingency(iris[1], raw["gmm_labels"])
    np.testing.assert_array_equal(counts.sum(axis=1), [50, 50, 50])
    assert 150 - counts.max(axis=1).sum() == 5  # five flowers in the wrong cluster


def test_mixture_agrees_with_sklearn(iris, raw) -> None:
    from sklearn.metrics import adjusted_rand_score
    from sklearn.mixture import GaussianMixture

    X, _ = iris
    sk = GaussianMixture(n_components=3, tol=1e-6, max_iter=500, random_state=0).fit(X)
    assert adjusted_rand_score(sk.predict(X), raw["gmm_labels"]) == pytest.approx(1.0)
    assert raw["gmm"].score(X) == pytest.approx(sk.score(X), abs=1e-3)


def test_scaling_changes_kmeans_but_not_the_mixture(solution, iris, raw) -> None:
    X, y = iris
    scaled = solution.compare((X - X.mean(axis=0)) / X.std(axis=0), y)
    assert scaled["gmm_ari"] == pytest.approx(raw["gmm_ari"], abs=1e-9)
    assert scaled["kmeans_ari"] < raw["kmeans_ari"] - 0.05


def test_species_are_elongated_and_a_round_cloud_is_not(solution, iris) -> None:
    assert min(solution.elongation(*iris).values()) > 3
    cross = np.array([[1.0, 0], [-1, 0], [0, 1], [0, -1]])  # equal spread in both directions
    assert solution.elongation(cross, np.zeros(4, dtype=int))["setosa"] == pytest.approx(1.0)


def test_main_runs_and_saves_the_plot(solution) -> None:
    out = solution.main()
    assert out["random_start"]["gmm"].lower_bound_ < out["raw"]["gmm"].lower_bound_
    assert Path("figures/generated/iris_comparison.png").exists()


def test_starter_is_importable(starter) -> None:
    assert starter.__doc__
