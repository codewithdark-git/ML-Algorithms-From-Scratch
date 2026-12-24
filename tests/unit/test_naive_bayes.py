import numpy as np
import pytest

from ml_from_scratch import BernoulliNB, GaussianNB, MultinomialNB


def test_gaussian_nb_matches_hand_computed_posterior() -> None:
    # Class means 0 and 4, both variances 1, equal priors: P(1 | x) = sigmoid(4x - 8).
    X = np.array([[-1.0], [1.0], [3.0], [5.0]])
    model = GaussianNB(var_smoothing=0.0).fit(X, np.array([0, 0, 1, 1]))
    x = np.array([[1.5], [2.0], [2.5]])
    np.testing.assert_allclose(model.predict_proba(x)[:, 1], 1 / (1 + np.exp(8 - 4 * x[:, 0])))


def test_gaussian_nb_survives_a_constant_feature() -> None:
    X = np.array([[0.0, 7.0], [0.2, 7.0], [3.0, 7.0], [3.2, 7.0]])
    model = GaussianNB().fit(X, np.array([0, 0, 1, 1]))
    assert model.predict(X).tolist() == [0, 0, 1, 1]
    assert np.all(np.isfinite(model.predict_proba(X)))


def test_gaussian_nb_does_not_underflow_with_many_features() -> None:
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 20)
    X = rng.normal(size=(40, 2000)) + 5.0 * y[:, None]
    proba = GaussianNB().fit(X, y).predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    np.testing.assert_array_equal(proba.argmax(axis=1), y)


def test_multinomial_nb_uses_laplace_smoothing() -> None:
    # Smoothed probabilities of word 1: (3+1)/5 in class 0 and (0+1)/3 in class 1.
    model = MultinomialNB(alpha=1.0).fit(np.array([[3, 0], [0, 1]]), np.array([0, 1]))
    ratio = (4 / 5) / (1 / 3)
    assert model.predict_proba(np.array([[1, 0]]))[0, 0] == pytest.approx(ratio / (1 + ratio))


def test_bernoulli_nb_binarizes_once_at_its_threshold() -> None:
    counts = np.array([[5, 0], [4, 1], [0, 6], [1, 5]])  # after "> 2": 10, 10, 01, 01
    y = np.array([0, 0, 1, 1])
    raw = BernoulliNB(binarize=2.0).fit(counts, y)
    prepared = BernoulliNB(binarize=None).fit((counts > 2).astype(float), y)
    np.testing.assert_allclose(
        raw.predict_proba(counts), prepared.predict_proba((counts > 2).astype(float))
    )
    # P(x1=1 | 0) = 3/4 and P(x2=0 | 0) = 3/4; both are 1/4 for class 1.
    assert raw.predict_proba(np.array([[9, 0]]))[0, 0] == pytest.approx(9 / 10)


def test_nan_labels_and_misshapen_weights_are_rejected() -> None:
    X = np.array([[0.0], [1.0], [2.0]])
    with pytest.raises(ValueError, match="NaN"):
        GaussianNB().fit(X, [0.0, 1.0, np.nan])
    with pytest.raises(ValueError, match="sample_weight"):
        GaussianNB().fit(X, [0, 1, 1], sample_weight=[2.0])


def test_gaussian_nb_rejects_settings_that_would_give_nan_probabilities() -> None:
    X = np.array([[0.0], [1.0], [2.0], [4.0]])
    y = [0, 0, 1, 1]
    with pytest.raises(ValueError, match="class 1"):
        GaussianNB().fit(X, y, sample_weight=[1.0, 1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="sample_weight"):
        GaussianNB().fit(X, y, sample_weight=[1.0, 1.0, -1.0, 2.0])
    with pytest.raises(ValueError, match="var_smoothing"):
        GaussianNB(var_smoothing=-1.0).fit(X, y)
