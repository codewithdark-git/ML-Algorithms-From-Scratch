"""Tests for Chapter 12, Exercise 3: Diagonal Covariance."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def data(solution):
    return solution.make_overlap_data()


@pytest.fixture(scope="module")
def models(solution, data):
    return solution.fit_both(data, random_state=0)


def test_off_diagonal_elements_are_zero(models) -> None:
    covs = models["diagonal"].covariances_
    assert covs.shape == (3, 2, 2)
    assert np.all(covs[:, 0, 1] == 0) and np.all(covs[:, 1, 0] == 0)
    assert np.all(np.diagonal(covs, axis1=1, axis2=2) > 0)
    assert np.abs(models["full"].covariances_[:, 0, 1]).max() > 0.2


def test_matches_the_maintained_diag_option(solution, data) -> None:
    from ml_from_scratch import GaussianMixture

    # The first E-step differs (the subclass starts from the full covariance), so both
    # models run to a small tolerance before they are compared.
    settings = dict(tol=1e-9, max_iter=2000, random_state=0)
    diag = GaussianMixture(3, covariance_type="diag", **settings).fit(data)
    ours = solution.GaussianMixtureDiagonal(3, **settings).fit(data)
    assert ours.lower_bound_ == pytest.approx(diag.lower_bound_, abs=1e-6)
    assert ours.bic(data) == pytest.approx(diag.bic(data), abs=1e-6)
    np.testing.assert_allclose(
        np.diagonal(ours.covariances_, axis1=1, axis2=2), diag.covariances_, atol=1e-4
    )


def test_diagonal_model_fits_worse_and_em_still_climbs(data, models) -> None:
    full, diagonal = models["full"], models["diagonal"]
    # The chapter reports -1644.27 for the full-covariance fit.
    assert full.lower_bound_ == pytest.approx(-1644.27, abs=0.01)
    assert diagonal.lower_bound_ < full.lower_bound_ - 10
    assert full.bic(data) < diagonal.bic(data)
    assert np.all(np.diff(diagonal.log_likelihood_history_) > -1e-6)


def test_one_feature_makes_the_two_models_identical(solution, data) -> None:
    # Edge case: with a single feature there is nothing off the diagonal.
    pair = solution.fit_both(data[:, :1], n_components=2)
    assert pair["full"].lower_bound_ == pytest.approx(pair["diagonal"].lower_bound_)


def test_ellipse_axes(solution) -> None:
    width, height, angle = solution.ellipse_axes(np.diag([4.0, 1.0]))
    assert (width, height, angle) == pytest.approx((4.0, 2.0, 0.0))
    assert solution.ellipse_axes(np.diag([9.0, 4.0]))[:2] == pytest.approx((6.0, 4.0))
    assert solution.ellipse_axes(np.array([[1, 0.5], [0.5, 1]]))[2] == pytest.approx(45.0)


def test_fraction_reassigned_ignores_component_order(solution) -> None:
    class Fixed:
        def __init__(self, means, labels):
            self.means_, self.labels = np.array(means), np.array(labels)

        def predict(self, X):
            return self.labels

    full = Fixed([[0.0, 0.0], [5.0, 5.0]], [0, 0, 1, 1])
    diagonal = Fixed([[5.1, 5.0], [0.1, 0.0]], [1, 1, 0, 1])  # same groups, but one point moved
    models = {"full": full, "diagonal": diagonal}
    assert solution.fraction_reassigned(models, np.zeros((4, 2))) == 0.25


def test_main_runs_and_saves_the_plot(solution) -> None:
    assert set(solution.main()) == {"full", "diagonal"}
    assert Path("figures/generated/diagonal_vs_full_covariance.png").exists()


def test_starter_is_importable(starter) -> None:
    assert starter.__doc__
