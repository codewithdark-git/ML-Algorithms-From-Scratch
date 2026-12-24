import numpy as np
import pytest

from ml_from_scratch import DecisionTreeClassifier, DecisionTreeRegressor


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
def test_tree_learns_simple_threshold(criterion) -> None:
    model = DecisionTreeClassifier(criterion=criterion).fit(
        [[0.0], [1.0], [2.0], [3.0]], [0, 0, 1, 1]
    )
    assert model.predict([[0.5], [2.5]]).tolist() == [0, 1]
    assert model.tree_.threshold == pytest.approx(1.5)


def test_root_impurity_uses_log_base_two() -> None:
    X, y = [[0.0], [1.0]], [0, 1]
    assert DecisionTreeClassifier("entropy").fit(X, y).tree_.impurity == pytest.approx(1.0)
    assert DecisionTreeClassifier("gini").fit(X, y).tree_.impurity == pytest.approx(0.5)


def test_leaf_probabilities_are_class_shares() -> None:
    model = DecisionTreeClassifier(max_depth=1).fit(
        [[0.0], [0.0], [0.0], [0.0], [5.0], [5.0]], [0, 0, 0, 1, 1, 1]
    )
    np.testing.assert_allclose(model.predict_proba([[0.0], [5.0]]), [[0.75, 0.25], [0.0, 1.0]])


def test_only_the_informative_feature_is_important() -> None:
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(40), rng.normal(size=40)])
    model = DecisionTreeClassifier().fit(X, (X[:, 1] > 0).astype(int))
    np.testing.assert_allclose(model.feature_importances_, [0.0, 1.0])


def test_identical_rows_give_a_majority_leaf() -> None:
    model = DecisionTreeClassifier().fit([[1.0], [1.0], [1.0]], [0, 1, 1])
    assert model.predict([[1.0]]).tolist() == [1]


def test_regression_tree_predicts_leaf_means() -> None:
    model = DecisionTreeRegressor(max_depth=1).fit(
        [[0.0], [1.0], [10.0], [11.0]], [1.0, 3.0, 20.0, 22.0]
    )
    np.testing.assert_allclose(model.predict([[0.5], [10.5]]), [2.0, 21.0])
