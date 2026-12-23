"""Tests for Chapter 15, Exercise 1: Mode Imputation."""

import numpy as np
import pytest


def test_most_frequent_matches_sklearn(solution) -> None:
    sklearn_impute = pytest.importorskip("sklearn.impute")
    _, X_missing, _ = solution.make_mixed_data(n_samples=300, random_state=0)
    ours = solution.SimpleImputer("most_frequent").fit_transform(X_missing)
    ref = sklearn_impute.SimpleImputer(strategy="most_frequent").fit_transform(X_missing)
    np.testing.assert_allclose(ours, ref)


def test_mode_of_known_column_and_tie_break(solution) -> None:
    X = np.array(
        [
            [1.0, 5.0],
            [2.0, 7.0],
            [2.0, np.nan],
            [np.nan, 5.0],
            [3.0, 7.0],
        ]
    )
    imputer = solution.SimpleImputer("most_frequent").fit(X)
    # Column 0: mode 2. Column 1: 5 and 7 tie, smallest wins.
    np.testing.assert_array_equal(imputer.fill_values, [2.0, 5.0])
    filled = imputer.transform(X)
    assert filled[3, 0] == 2.0 and filled[2, 1] == 5.0
    assert not np.isnan(filled).any()


def test_mode_keeps_categories_valid_mean_does_not(solution) -> None:
    X_complete, X_missing, _ = solution.make_mixed_data(n_samples=400, random_state=1)
    report = solution.imputation_report(X_complete, X_missing)
    assert report["most_frequent"]["valid_category_rate"] == 1.0
    assert report["mean"]["valid_category_rate"] < 0.5
    # The mode is the single best constant guess for a categorical cell.
    assert report["most_frequent"]["exact_match_rate"] >= report["mean"]["exact_match_rate"]


def test_transform_uses_training_values_and_does_not_mutate(solution) -> None:
    X_train = np.array([[0.0], [0.0], [1.0]])
    X_test = np.array([[np.nan], [1.0], [np.nan]])
    before = X_test.copy()
    out = solution.SimpleImputer("most_frequent").fit(X_train).transform(X_test)
    np.testing.assert_array_equal(out[:, 0], [0.0, 1.0, 0.0])
    np.testing.assert_array_equal(np.isnan(X_test), np.isnan(before))


def test_all_missing_column_and_bad_strategy(solution) -> None:
    X = np.array([[np.nan, 1.0], [np.nan, 1.0]])
    assert solution.SimpleImputer("most_frequent").fit(X).fill_values[0] == 0.0
    with pytest.raises(ValueError):
        solution.SimpleImputer("mode").fit(X)
    with pytest.raises(ValueError):
        solution.SimpleImputer("most_frequent").transform(X)


def test_pipeline_accuracies_are_reasonable(solution) -> None:
    _, X_missing, y = solution.make_mixed_data(n_samples=300, random_state=2)
    scores = solution.pipeline_accuracies(X_missing, y, n_iters=200)
    assert set(scores) == {*solution.STRATEGIES, "mixed"}
    assert all(0.5 < s <= 1.0 for s in scores.values())
    assert scores["mixed"] > 0.75


def test_columnwise_imputer_uses_mean_and_mode(solution) -> None:
    X = np.array([[1.0, 0.0], [3.0, 0.0], [np.nan, 1.0], [5.0, np.nan]])
    imp = solution.ColumnwiseImputer(categorical_cols=(1,)).fit(X)
    np.testing.assert_allclose(imp.fill_values, [3.0, 0.0])


def test_starter_is_importable(starter) -> None:
    assert starter.__doc__
    assert hasattr(starter, "SimpleImputer")


@pytest.mark.slow
def test_main_runs_end_to_end(solution) -> None:
    solution.main()
