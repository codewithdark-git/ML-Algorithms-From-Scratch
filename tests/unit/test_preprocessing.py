import numpy as np
import pytest

from ml_from_scratch import PolynomialFeatures, SimpleImputer, StandardScaler, train_test_split


def test_scaler_standardizes_and_inverts() -> None:
    X = np.random.default_rng(0).normal(5.0, 3.0, size=(50, 2))
    scaler = StandardScaler()
    scaled = scaler.fit_transform(X)
    np.testing.assert_allclose(scaled.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(scaled.std(axis=0), 1.0)
    np.testing.assert_allclose(scaler.inverse_transform(scaled), X)


def test_scaler_uses_training_statistics_on_new_rows() -> None:
    scaler = StandardScaler().fit(np.array([[0.0], [2.0]]))  # mean 1, std 1
    np.testing.assert_allclose(scaler.transform(np.array([[4.0]])), [[3.0]])


def test_scaler_keeps_constant_feature_finite() -> None:
    transformed = StandardScaler().fit_transform(np.array([[1.0, 5.0], [3.0, 5.0]]))
    np.testing.assert_allclose(transformed, [[-1.0, 0.0], [1.0, 0.0]])


@pytest.mark.parametrize(
    ("strategy", "expected"), [("mean", 3.0), ("median", 2.0), ("most_frequent", 1.0)]
)
def test_imputer_fills_with_the_chosen_statistic(strategy, expected) -> None:
    X = np.array([[1.0], [1.0], [3.0], [7.0], [np.nan]])
    assert SimpleImputer(strategy).fit_transform(X)[-1, 0] == expected


def test_polynomial_features_of_one_and_two_variables() -> None:
    one = PolynomialFeatures(degree=3, include_bias=False).fit_transform(np.array([[2.0]]))
    np.testing.assert_allclose(one, [[2.0, 4.0, 8.0]])
    two = PolynomialFeatures(degree=2).fit_transform(np.array([[2.0, 3.0]]))
    np.testing.assert_allclose(np.sort(two[0]), [1.0, 2.0, 3.0, 4.0, 6.0, 9.0])


def test_split_keeps_pairs_together_and_loses_no_row() -> None:
    X = np.arange(50).reshape(-1, 1)
    y = 10 * np.arange(50)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=3)
    assert (len(y_train), len(y_test)) == (40, 10)
    np.testing.assert_array_equal(np.sort(np.concatenate([y_train, y_test])), y)
    np.testing.assert_array_equal(10 * X_train[:, 0], y_train)
    np.testing.assert_array_equal(10 * X_test[:, 0], y_test)


def test_stratified_split_keeps_class_shares() -> None:
    y = np.repeat([0, 1], [80, 20])
    _, _, y_train, y_test = train_test_split(
        np.arange(100).reshape(-1, 1), y, test_size=0.25, random_state=0, stratify=y
    )
    assert y_train.mean() == pytest.approx(0.2)
    assert y_test.mean() == pytest.approx(0.2)


def test_scaler_ignores_missing_values_and_keeps_them() -> None:
    X = np.array([[0.0, 1.0], [2.0, np.nan], [np.nan, 3.0]])
    np.testing.assert_allclose(
        StandardScaler().fit_transform(X), [[-1.0, -1.0], [1.0, np.nan], [np.nan, 1.0]]
    )


def test_inverse_transform_checks_the_number_of_columns() -> None:
    scaler = StandardScaler().fit(np.arange(6.0).reshape(3, 2))
    with pytest.raises(ValueError, match="1 features"):
        scaler.inverse_transform(np.zeros((3, 1)))


def test_polynomial_degree_must_be_positive() -> None:
    with pytest.raises(ValueError, match="degree"):
        PolynomialFeatures(degree=0).fit(np.zeros((2, 1)))
