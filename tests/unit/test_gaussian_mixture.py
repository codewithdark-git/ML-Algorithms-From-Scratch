import numpy as np
import pytest

from ml_from_scratch import GaussianMixture, adjusted_rand_score


def test_recovers_blobs_and_their_weights(three_blobs) -> None:
    X, y = three_blobs
    model = GaussianMixture(3, random_state=0).fit(X)
    assert adjusted_rand_score(y, model.predict(X)) == pytest.approx(1.0)
    np.testing.assert_allclose(model.weights_, 1 / 3, atol=1e-3)
    order = np.argsort(model.means_ @ [1.0, 2.0])
    expected = np.array([X[y == k].mean(axis=0) for k in range(3)])
    np.testing.assert_allclose(model.means_[order], expected, atol=0.05)


def test_one_component_is_the_sample_mean_and_covariance(three_blobs) -> None:
    X, _ = three_blobs
    model = GaussianMixture(1, reg_covar=0.0, random_state=0).fit(X)
    np.testing.assert_allclose(model.means_[0], X.mean(axis=0))
    np.testing.assert_allclose(model.covariances_[0], np.cov(X.T, bias=True), atol=1e-8)


def test_far_away_points_do_not_underflow() -> None:
    X = np.random.default_rng(0).normal(size=(40, 2))
    X[20:] += 5.0
    model = GaussianMixture(2, random_state=0).fit(X)
    proba = model.predict_proba(np.array([[1e4, 1e4], [-1e4, 1e4]]))
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


def test_bic_charges_more_per_parameter_than_aic(three_blobs) -> None:
    X, _ = three_blobs
    model = GaussianMixture(3, random_state=0).fit(X)
    n_parameters = 2 + 3 * 2 + 3 * 3  # weights, means, symmetric 2x2 covariances
    assert model.bic(X) - model.aic(X) == pytest.approx(n_parameters * (np.log(len(X)) - 2))


@pytest.mark.parametrize("init_params", ["kmeans", "random"])
@pytest.mark.parametrize("covariance_type", ["full", "tied", "diag", "spherical"])
def test_start_is_that_of_chapter_12(three_blobs, init_params, covariance_type) -> None:
    X, _ = three_blobs
    model = GaussianMixture(3, covariance_type, init_params=init_params, reg_covar=0.1)
    model._initialize_parameters(X, np.random.default_rng(0))
    np.testing.assert_allclose(model.weights_, 1 / 3)
    sample_cov = np.cov(X.T) + 0.1 * np.eye(2)
    variances = np.diag(sample_cov)
    expected = {
        "full": np.stack([sample_cov] * 3),
        "tied": sample_cov,
        "diag": np.stack([variances] * 3),
        "spherical": np.full(3, variances.mean()),
    }[covariance_type]
    np.testing.assert_allclose(model.covariances_, expected)
    means = X[np.random.default_rng(0).choice(len(X), 3, replace=False)]
    if init_params == "kmeans":
        labels = ((X[:, None] - model.means_) ** 2).sum(axis=2).argmin(axis=1)
        means = np.array([X[labels == k].mean(axis=0) for k in range(3)])
    np.testing.assert_allclose(model.means_, means)


def test_reproduces_the_chapter_12_heart_log_likelihood() -> None:
    from ml_from_scratch import StandardScaler, load_heart_disease

    X, disease = load_heart_disease()
    model = GaussianMixture(2, tol=1e-4, random_state=0)
    labels = model.fit_predict(StandardScaler().fit_transform(X))
    assert model.lower_bound_ == pytest.approx(-10766.2, abs=0.05)
    # The chapter prints 680 rows with 33.1% disease and 345 rows with 79.4%.
    assert sorted(np.bincount(labels)) == [345, 680]
    rates = sorted(disease[labels == k].mean() for k in range(2))
    assert rates == pytest.approx([0.331, 0.794], abs=0.001)


def test_single_sample_and_single_feature_are_finite() -> None:
    one = GaussianMixture(1).fit(np.array([[1.0, 2.0]]))
    assert np.isfinite(one.score(np.array([[1.0, 2.0]])))
    column = GaussianMixture(2, random_state=0).fit(np.array([[0.0], [0.1], [5.0], [5.2]]))
    assert column.predict_proba(np.array([[0.0]])).max() > 0.99
