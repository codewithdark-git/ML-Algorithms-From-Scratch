"""Tests for Chapter 12, Exercise 1: BIC vs AIC."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def heart(solution):
    return solution.load_standardized_heart()


@pytest.fixture(scope="module")
def curves(solution, heart):
    return {s: solution.criteria_curves(heart, n_init=1, random_state=s) for s in (0, 1)}


def test_uses_the_standardized_heart_data(heart) -> None:
    assert heart.shape == (1025, 13)
    np.testing.assert_allclose(heart.mean(axis=0), 0, atol=1e-10)
    np.testing.assert_allclose(heart.std(axis=0), 1, atol=1e-10)


def test_criteria_follow_the_formulas(solution, heart, curves) -> None:
    # The chapter: one more component costs 1 + 13 + 13 * 14 / 2 = 105 parameters.
    assert solution.n_free_parameters(3, 13) - solution.n_free_parameters(2, 13) == 105
    for k, ll, bic, aic in zip(
        solution.K_VALUES, curves[0]["log_likelihood"], curves[0]["bic"], curves[0]["aic"]
    ):
        p = solution.n_free_parameters(k, heart.shape[1])
        assert solution.information_criteria(ll, p, len(heart)) == pytest.approx((bic, aic))


def test_matches_sklearn_for_one_component(solution, heart) -> None:
    from sklearn.mixture import GaussianMixture as SkGMM

    ours = solution.criteria_curves(heart, k_values=(1,), n_init=1)
    sk = SkGMM(n_components=1).fit(heart)
    assert ours["bic"][0] == pytest.approx(sk.bic(heart), rel=1e-6)
    assert ours["aic"][0] == pytest.approx(sk.aic(heart), rel=1e-6)


def test_bic_charges_more_than_aic(curves) -> None:
    for c in curves.values():
        # BIC charges log(1025) = 6.9 per parameter and AIC charges 2.
        assert np.all(c["bic"] > c["aic"])


def test_plot_is_written(solution, curves) -> None:
    assert Path(solution.plot_criteria(curves)).exists()


@pytest.mark.slow
def test_main_picks_the_edge_and_the_seed_moves_bic_by_thousands(solution) -> None:
    curves = solution.main()  # five starts per fit; a single start can miss K = 6
    for c in curves.values():
        assert c["best_bic"] == c["best_aic"] == 6
        # The chapter's class reaches the same log-likelihood at K = 2.
        assert c["log_likelihood"][0] == pytest.approx(-10766.2, abs=0.1)
    assert np.abs(curves[0]["bic"] - curves[1]["bic"]).max() > 1000


def test_starter_is_importable(starter) -> None:
    assert starter.__doc__
