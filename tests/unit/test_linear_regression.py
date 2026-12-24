import numpy as np
import pytest

from ml_from_scratch import (
    ElasticNetRegression,
    LassoRegression,
    LinearRegression,
    RidgeRegression,
)


def test_normal_equation_and_gradient_descent_agree_on_exact_line() -> None:
    X = np.arange(10, dtype=float).reshape(-1, 1)
    y = 2.0 * X[:, 0] + 1.0
    normal = LinearRegression().fit_normal_equation(X, y)
    gradient = LinearRegression(learning_rate=0.03, n_iters=10_000).fit(X, y)
    assert normal.intercept_ == pytest.approx(1.0)
    np.testing.assert_allclose(normal.coef_, [2.0])
    np.testing.assert_allclose(gradient.predict(X), y, atol=1e-6)
    assert normal.score(X, y) == pytest.approx(1.0)


def test_mini_batches_are_seeded(linear_data) -> None:
    X, y = linear_data
    models = [
        LinearRegression(n_iters=20, batch_size=16, random_state=seed).fit(X, y)
        for seed in (0, 0, 1)
    ]
    np.testing.assert_array_equal(models[0].coef_, models[1].coef_)
    assert not np.array_equal(models[0].coef_, models[2].coef_)


def test_tolerance_stops_early(linear_data) -> None:
    X, y = linear_data
    model = LinearRegression(learning_rate=0.1, n_iters=5000, tol=1e-10).fit(X, y)
    assert model.n_iter_ < 5000
    assert len(model.cost_history_) == model.n_iter_


def test_n_iterations_is_an_alias_of_n_iters(linear_data) -> None:
    X, y = linear_data
    assert len(LinearRegression(n_iterations=7).fit(X, y).cost_history_) == 7


def test_ridge_gradient_descent_matches_its_closed_form(linear_data) -> None:
    X, y = linear_data
    closed = RidgeRegression(alpha=20.0).fit_normal_equation(X, y)
    gradient = RidgeRegression(alpha=20.0, learning_rate=0.1, n_iters=2000).fit(X, y)
    np.testing.assert_allclose(gradient.coef_, closed.coef_, atol=1e-8)
    assert gradient.intercept_ == pytest.approx(closed.intercept_)


def test_ridge_does_not_penalize_the_intercept(linear_data) -> None:
    X, y = linear_data
    model = RidgeRegression(alpha=1e8).fit_normal_equation(X, y)
    np.testing.assert_allclose(model.coef_, 0.0, atol=1e-4)
    assert model.intercept_ == pytest.approx(y.mean())


def test_lasso_drops_irrelevant_features_exactly(linear_data) -> None:
    X, y = linear_data
    noise = np.random.default_rng(3).normal(size=(len(y), 2))
    model = LassoRegression(alpha=0.1).fit(np.hstack([X, noise]), y)
    np.testing.assert_array_equal(model.coef_[3:], 0.0)
    assert np.all(np.abs(model.coef_[:3]) > 0.1)


def test_elastic_net_with_l1_ratio_one_is_lasso(linear_data) -> None:
    X, y = linear_data
    lasso = LassoRegression(alpha=0.2).fit(X, y)
    elastic = ElasticNetRegression(alpha=0.2, l1_ratio=1.0).fit(X, y)
    np.testing.assert_allclose(elastic.coef_, lasso.coef_)


def test_predict_before_fit_is_rejected() -> None:
    with pytest.raises(ValueError, match="not fitted"):
        LinearRegression().predict([[1.0]])


@pytest.mark.parametrize("fit_intercept", [True, False])
def test_assigned_coefficients_are_used_by_predict(fit_intercept, linear_data) -> None:
    X, y = linear_data
    model = LinearRegression(fit_intercept=fit_intercept)
    assert model.coef_ is None and model.intercept_ is None
    with pytest.raises(ValueError, match="not fitted"):
        model.coef_ = np.zeros(3)
    model.fit_normal_equation(X, y)
    model.coef_ = [1.0, 0.0, -2.0]
    if fit_intercept:
        model.intercept_ = 4.0
    np.testing.assert_allclose(model.predict(X), X[:, 0] - 2 * X[:, 2] + 4.0 * fit_intercept)
    with pytest.raises(ValueError, match="shape"):
        model.coef_ = [1.0]


@pytest.mark.parametrize(
    "model",
    [
        RidgeRegression(alpha=-1.0),
        LassoRegression(alpha=-1.0),
        LassoRegression(max_iter=0),
        ElasticNetRegression(l1_ratio=2.0),
    ],
    ids=["ridge alpha", "lasso alpha", "max_iter", "l1_ratio"],
)
def test_impossible_settings_are_rejected(model, linear_data) -> None:
    with pytest.raises(ValueError, match="must be"):
        model.fit(*linear_data)


def test_changing_fit_intercept_requires_a_new_fit() -> None:
    X = np.array([[1.0], [2.0], [3.0]])
    model = LinearRegression().fit_normal_equation(X, 2 * X[:, 0] + 1)
    model.set_params(learning_rate=0.5)  # does not touch the fitted weights
    np.testing.assert_allclose(model.predict(X), [3.0, 5.0, 7.0])
    model.set_params(fit_intercept=False)
    assert model.coef_ is None
    with pytest.raises(ValueError, match="fit"):
        model.predict(X)
    model.fit_normal_equation(X, 2 * X[:, 0])
    np.testing.assert_allclose(model.coef_, [2.0])
