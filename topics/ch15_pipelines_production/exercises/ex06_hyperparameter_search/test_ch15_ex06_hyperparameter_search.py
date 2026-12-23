"""Tests for Chapter 15, Exercise 6: Hyperparameter Search."""

import numpy as np
import pytest
from ml_from_scratch import train_test_split

GRID = {"learning_rate": [0.001, 0.1], "C": [0.001, 1.0]}


@pytest.fixture(scope="module")
def split(solution):
    X, y = solution.load_heart_unique()
    return train_test_split(X, y, test_size=0.2, random_state=42)


@pytest.fixture(scope="module")
def result(solution, split):
    X_train, _, y_train, _ = split
    return solution.grid_search(solution.make_pipeline, GRID, X_train, y_train, k=3)


def test_folds_never_train_on_their_test_rows(solution) -> None:
    tested = []

    class Rows:
        def fit(self, X, y):
            self.train = set(X.ravel())
            return self

        def score(self, X, y):
            tested.extend(X.ravel())
            return len(self.train & set(X.ravel())) + (len(self.train) + len(X) != 23)

    X = np.arange(23.0).reshape(-1, 1)
    assert solution.k_fold_cross_validation(Rows, X, np.zeros(23), k=5).tolist() == [0] * 5
    assert sorted(tested) == list(range(23))


def test_every_combination_is_scored_once(result) -> None:
    tried = [tuple(row["params"].values()) for row in result.table]
    assert sorted(tried) == [(0.001, 0.001), (0.001, 1.0), (0.1, 0.001), (0.1, 1.0)]


def test_best_is_the_maximum_and_matches_a_manual_run(solution, split, result) -> None:
    X_train, _, y_train, _ = split
    assert result.best_cv_score == max(row["mean"] for row in result.table)
    manual = solution.k_fold_cross_validation(
        lambda: solution.make_pipeline(**result.best_params), X_train, y_train, k=3
    )
    assert result.best_cv_score == pytest.approx(manual.mean())


def test_best_model_is_refitted_on_all_training_rows(split, result) -> None:
    X_train, X_test, _, y_test = split
    scaler = result.best_model.named_steps["scaler"]
    np.testing.assert_allclose(scaler.mean_, X_train.mean(axis=0))
    assert result.best_model.score(X_test, y_test) > 0.75


def test_search_finds_a_known_optimum_and_sees_only_its_rows(solution) -> None:
    seen: set[float] = set()

    class Recorder:
        """Notes every row it meets; its score is highest at shift = 2."""

        def __init__(self, shift):
            self.shift = shift

        def fit(self, X, y):
            seen.update(X.ravel())
            return self

        def score(self, X, y):
            seen.update(X.ravel())
            return -abs(self.shift - 2)

    X = np.arange(40.0).reshape(-1, 1)
    y = np.tile([0, 1], 20)
    result = solution.grid_search(Recorder, {"shift": [0, 2, 5]}, X[:30], y[:30])
    assert result.best_params == {"shift": 2}
    assert seen == set(range(30))


def test_ties_go_to_the_first_and_empty_grids_are_rejected(solution, split) -> None:
    class Constant:
        def __init__(self, a):
            pass

        def fit(self, X, y):
            return self

        def score(self, X, y):
            return 0.5

    X_train, _, y_train, _ = split
    tie = solution.grid_search(Constant, {"a": [3, 1, 2]}, X_train, y_train)
    assert tie.best_params == {"a": 3}
    for grid in ({}, {"a": []}):
        with pytest.raises(ValueError, match="param_grid"):
            solution.grid_search(Constant, grid, X_train, y_train)


def test_starter_is_importable(starter, split) -> None:
    X_train, _, y_train, _ = split
    with pytest.raises(NotImplementedError, match="TODO"):
        starter.grid_search(starter.make_pipeline, starter.PARAM_GRID, X_train, y_train)


@pytest.mark.slow
def test_main_runs_end_to_end(solution, capsys) -> None:
    solution.main()
    assert "final test accuracy" in capsys.readouterr().out
