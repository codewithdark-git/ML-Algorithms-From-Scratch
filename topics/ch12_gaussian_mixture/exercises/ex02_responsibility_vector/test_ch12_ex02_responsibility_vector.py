"""Tests for Chapter 12, Exercise 2: Responsibility Vector."""

import numpy as np
import pytest


def test_density_matches_scipy(solution) -> None:
    from scipy.stats import multivariate_normal

    mean, cov = np.array([1.0, -2.0]), np.array([[1.5, -0.3], [-0.3, 0.5]])
    x = np.array([0.4, -1.1])
    expected = multivariate_normal.pdf(x, mean, cov)
    assert solution.gaussian_density(x, mean, cov) == pytest.approx(expected, rel=1e-12)


def test_responsibilities_on_a_worked_example(solution) -> None:
    weights = np.array([0.75, 0.25])
    means = np.array([[0.0, 0.0], [2.0, 0.0]])
    covs = np.array([np.eye(2), np.eye(2)])
    # Halfway between the means the densities are equal, so only the weights matter.
    midpoint = np.array([1.0, 0.0])
    r = solution.responsibilities_by_hand(midpoint, weights, means, covs)
    np.testing.assert_allclose(r, [0.75, 0.25])
    # At the first mean the second density is exp(-2) times the first.
    r = solution.responsibilities_by_hand(means[0], weights, means, covs)
    assert r[1] / r[0] == pytest.approx(np.exp(-2) / 3)


def test_single_component_takes_everything(solution) -> None:
    r = solution.responsibilities_by_hand(
        np.array([5.0, 5.0]), np.array([1.0]), np.zeros((1, 2)), np.eye(2)[None]
    )
    np.testing.assert_allclose(r, [1.0])


def test_main_agrees_with_predict_proba_and_the_chapter(solution) -> None:
    out = solution.main()
    soft = out["proba"][out["index"]]
    np.testing.assert_allclose(out["by_hand"], soft, atol=1e-10)
    assert out["by_hand"].sum() == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(out["proba"].sum(axis=1), 1.0)
    assert soft.max() < 0.6  # the chosen point really lies in the overlap
    # The chapter reports 31 points with a largest responsibility below 0.75.
    assert np.sum(out["proba"].max(axis=1) < 0.75) == 31
    # K-Means: exactly one 1, the rest 0.
    assert sorted(out["hard"]) == [0.0, 0.0, 1.0]


def test_starter_is_importable(starter) -> None:
    assert starter.__doc__
