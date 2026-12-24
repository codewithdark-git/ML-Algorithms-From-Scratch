import numpy as np
import pytest

from ml_from_scratch import (
    FeatureUnion,
    KFold,
    LinearRegression,
    LogisticRegression,
    Pipeline,
    PolynomialFeatures,
    StandardScaler,
    StratifiedKFold,
    clone,
    cross_val_score,
)


def make_pipeline() -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(learning_rate=0.2))])


def test_pipeline_equals_doing_the_steps_by_hand(binary_data) -> None:
    X, y = binary_data
    pipe = make_pipeline().fit(X[::2], y[::2])
    scaler = StandardScaler().fit(X[::2])
    model = LogisticRegression(learning_rate=0.2).fit(scaler.transform(X[::2]), y[::2])
    new = X[1::2]
    np.testing.assert_allclose(pipe.predict_proba(new), model.predict_proba(scaler.transform(new)))
    assert pipe.score(new, y[1::2]) == model.score(scaler.transform(new), y[1::2])


def test_pipeline_parameters_reach_the_steps() -> None:
    pipe = make_pipeline().set_params(model__C=0.5)
    assert pipe.named_steps["model"].C == 0.5
    assert pipe.get_params()["model__C"] == 0.5


def test_duplicate_step_names_are_rejected(binary_data) -> None:
    X, y = binary_data
    with pytest.raises(ValueError, match="unique"):
        Pipeline([("a", StandardScaler()), ("a", LogisticRegression())]).fit(X, y)


def test_clone_copies_parameters_but_not_the_fit(binary_data) -> None:
    X, y = binary_data
    fitted = make_pipeline().set_params(model__C=0.5).fit(X, y)
    copy = clone(fitted)
    assert copy.named_steps["model"] is not fitted.named_steps["model"]
    assert copy.named_steps["model"].C == 0.5
    with pytest.raises(ValueError):
        copy.named_steps["model"].predict(X)


def test_cross_validation_accepts_a_pipeline_and_leaves_it_unfitted(binary_data) -> None:
    X, y = binary_data
    pipe = make_pipeline()
    scores = cross_val_score(pipe, X, y, cv=4, random_state=0)
    assert scores.shape == (4,)
    assert 0.75 < scores.mean() <= 1.0
    with pytest.raises(ValueError):
        pipe.named_steps["model"].predict(X)


def test_cross_validation_scores_an_exact_line_perfectly() -> None:
    X = np.linspace(-1, 1, 30).reshape(-1, 1)
    scores = cross_val_score(
        LinearRegression(learning_rate=0.5), X, 3 * X[:, 0], cv=3, scoring="r2", random_state=0
    )
    np.testing.assert_allclose(scores, 1.0, atol=1e-6)


def test_feature_union_places_columns_side_by_side() -> None:
    X = np.array([[1.0], [2.0], [3.0]])
    union = FeatureUnion([("scale", StandardScaler()), ("poly", PolynomialFeatures(2))])
    out = union.fit_transform(X)
    np.testing.assert_allclose(out[:, 1:], [[1, 1, 1], [1, 2, 4], [1, 3, 9]])


@pytest.mark.parametrize("splitter", [KFold, StratifiedKFold])
def test_every_row_is_tested_exactly_once(splitter) -> None:
    y = np.repeat([0, 1], [16, 7])
    seen: list[int] = []
    for train, test in splitter(n_splits=3, shuffle=True, random_state=2).split(
        np.zeros((23, 1)), y
    ):
        assert set(train).isdisjoint(test)
        assert len(train) + len(test) == 23
        seen.extend(test)
    assert sorted(seen) == list(range(23))


def test_stratified_folds_keep_class_shares() -> None:
    y = np.repeat([0, 1], [30, 15])
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for _, test in folds.split(np.zeros((45, 1)), y):
        assert np.bincount(y[test]).tolist() == [6, 3]
