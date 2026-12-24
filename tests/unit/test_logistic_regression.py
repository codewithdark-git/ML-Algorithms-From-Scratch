import numpy as np
import pytest

from ml_from_scratch import LogisticRegression
from ml_from_scratch.ch07_logistic_regression.logistic_regression import log_loss, sigmoid


def test_sigmoid_known_values_and_no_overflow() -> None:
    with np.errstate(over="raise"):
        values = sigmoid(np.array([-1000.0, 0.0, np.log(3.0), 1000.0]))
    np.testing.assert_allclose(values, [0.0, 0.5, 0.75, 1.0], atol=1e-12)


def test_log_loss_of_even_odds_is_log_two() -> None:
    assert log_loss(np.array([0, 1]), np.array([0.5, 0.5])) == pytest.approx(np.log(2))


def test_learns_separable_labels_and_keeps_their_names() -> None:
    X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array(["healthy", "healthy", "sick", "sick"])
    model = LogisticRegression(learning_rate=0.2, n_iters=2000).fit(X, y)
    assert model.predict(X).tolist() == y.tolist()
    assert model.score(X, y) == 1.0
    assert model.predict_proba(X)[-1, 1] > 0.5  # column 1 is classes_[1] == "sick"


def test_gradient_vanishes_at_the_solution(binary_data) -> None:
    X, y = binary_data
    model = LogisticRegression(penalty=None, learning_rate=0.5, n_iters=5000).fit(X, y)
    residual = model.predict_proba(X)[:, 1] - y
    np.testing.assert_allclose(residual.mean(), 0.0, atol=1e-6)
    np.testing.assert_allclose(X.T @ residual / len(y), 0.0, atol=1e-6)


def test_smaller_c_means_smaller_weights(binary_data) -> None:
    X, y = binary_data
    norms = [
        np.linalg.norm(LogisticRegression(C=c, learning_rate=0.1).fit(X, y).coef_)
        for c in (0.01, 1.0, 100.0)
    ]
    assert norms[0] < norms[1] < norms[2]


def test_more_than_two_classes_are_rejected() -> None:
    with pytest.raises(ValueError, match="binary"):
        LogisticRegression().fit([[0.0], [1.0], [2.0]], [0, 1, 2])


def test_assigned_coefficients_change_the_prediction(binary_data) -> None:
    X, y = binary_data
    model = LogisticRegression(learning_rate=0.1).fit(X, y)
    before = model.predict_proba(X)
    model.coef_, model.intercept_ = -model.coef_, -model.intercept_
    np.testing.assert_allclose(model.predict_proba(X), before[:, ::-1])


def test_nan_labels_are_rejected() -> None:
    with pytest.raises(ValueError, match="NaN"):
        LogisticRegression().fit([[0.0], [1.0], [2.0]], [0.0, np.nan, np.nan])
