import numpy as np
import pytest

from ml_from_scratch import MLPClassifier, MLPRegressor


def test_mlp_classifier_learns_xor() -> None:
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([0, 1, 1, 0])
    model = MLPClassifier(
        (8,), activation="tanh", learning_rate_init=0.05, max_iter=500, tol=0.0, random_state=1
    ).fit(X, y)
    assert model.predict(X).tolist() == y.tolist()


def test_mlp_classifier_is_seeded(binary_data) -> None:
    X, y = binary_data
    first, second = (
        MLPClassifier((4,), max_iter=5, random_state=3).fit(X, y).predict_proba(X)
        for _ in range(2)
    )
    np.testing.assert_array_equal(first, second)


def test_mlp_regressor_fits_a_line_given_a_one_dimensional_target() -> None:
    X = np.linspace(-1, 1, 40).reshape(-1, 1)
    y = 2.0 * X[:, 0]
    # tol=-inf switches early stopping off. With tol=0 the loss overshoots once and
    # training ends after 35 epochs (scikit-learn stops there too, with R^2 = 0.98).
    model = MLPRegressor(
        (16,),
        activation="tanh",
        learning_rate_init=0.01,
        max_iter=500,
        tol=-np.inf,
        random_state=0,
    ).fit(X, y)
    assert model.n_iter_ == 500
    assert model.predict(X).shape == (40,)
    assert model.score(X, y) > 0.99


@pytest.mark.parametrize("activation", ["tanh", "sigmoid", "identity"])
def test_regressor_gradients_match_finite_differences(activation) -> None:
    rng = np.random.default_rng(0)
    X, Y = rng.standard_normal((12, 3)), rng.standard_normal((12, 2))
    model = MLPRegressor((5, 4), activation=activation, alpha=0.1, max_iter=2, random_state=0)
    model.fit(X, Y)
    _, grads = model._loss_and_gradients(X, Y)
    step = 1e-6
    for param, grad in zip(model._parameters(), grads):
        for index in np.ndindex(param.shape):
            original = param[index]
            param[index] = original + step
            up, _ = model._loss_and_gradients(X, Y)
            param[index] = original - step
            down, _ = model._loss_and_gradients(X, Y)
            param[index] = original
            assert grad[index] == pytest.approx((up - down) / (2 * step), abs=1e-7)
