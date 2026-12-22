"""Changes to the data that must not change (or must predictably change) a result."""

import numpy as np
import pytest

from ml_from_scratch import (
    DecisionTreeClassifier,
    GaussianMixture,
    GaussianNB,
    KMeans,
    LinearRegression,
    adjusted_rand_score,
    roc_auc_score,
)

pytestmark = pytest.mark.invariant


def test_least_squares_predictions_ignore_feature_units(linear_data) -> None:
    X, y = linear_data
    original = LinearRegression().fit_normal_equation(X, y).predict(X)
    rescaled = X * [1000.0, 0.01, 1.0] + [5.0, 0.0, -3.0]
    np.testing.assert_allclose(
        LinearRegression().fit_normal_equation(rescaled, y).predict(rescaled), original, atol=1e-6
    )


def test_least_squares_residuals_are_orthogonal_to_features(linear_data) -> None:
    X, y = linear_data
    residuals = y - LinearRegression().fit_normal_equation(X, y).predict(X)
    np.testing.assert_allclose(X.T @ residuals, 0.0, atol=1e-8)
    assert residuals.sum() == pytest.approx(0.0, abs=1e-8)


@pytest.mark.parametrize("model_class", [KMeans, GaussianMixture])
def test_clusters_do_not_depend_on_the_origin(model_class, three_blobs) -> None:
    X, _ = three_blobs
    moved = X + [100.0, -50.0]
    before = model_class(3, random_state=0).fit(X).predict(X)
    after = model_class(3, random_state=0).fit(moved).predict(moved)
    assert adjusted_rand_score(before, after) == pytest.approx(1.0)


def test_kmeans_inertia_falls_as_k_grows(three_blobs) -> None:
    X, _ = three_blobs
    inertias = [KMeans(k, random_state=0).fit(X).inertia_ for k in range(1, 6)]
    assert np.all(np.diff(inertias) < 0)


def test_em_never_lowers_the_likelihood(three_blobs) -> None:
    X, _ = three_blobs
    # AIC is -2 log L plus a constant here, so it must never rise with more EM steps.
    aics = [
        GaussianMixture(2, max_iter=n, tol=0.0, random_state=0).fit(X).aic(X)
        for n in (1, 2, 4, 8, 16)
    ]
    assert np.all(np.diff(aics) <= 1e-6)


def test_trees_ignore_monotone_feature_transforms(binary_data) -> None:
    X, y = binary_data
    plain = DecisionTreeClassifier(max_depth=3).fit(X, y).predict(X)
    warped = DecisionTreeClassifier(max_depth=3).fit(np.exp(X), y).predict(np.exp(X))
    np.testing.assert_array_equal(plain, warped)


def test_naive_bayes_ignores_row_order(binary_data) -> None:
    X, y = binary_data
    order = np.random.default_rng(0).permutation(len(y))
    np.testing.assert_allclose(
        GaussianNB().fit(X[order], y[order]).predict_proba(X),
        GaussianNB().fit(X, y).predict_proba(X),
    )


def test_roc_auc_depends_only_on_the_ranking() -> None:
    y = np.repeat([0, 1], 25)
    scores = np.random.default_rng(0).normal(size=50) + y
    auc = roc_auc_score(y, scores)
    assert roc_auc_score(y, np.exp(scores)) == pytest.approx(auc)
    assert roc_auc_score(y, -scores) == pytest.approx(1 - auc)
