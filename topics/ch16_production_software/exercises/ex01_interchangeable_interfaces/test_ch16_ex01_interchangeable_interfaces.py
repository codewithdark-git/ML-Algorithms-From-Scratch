"""Tests for Chapter 16, Exercise 1: Interchangeable Interfaces."""

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier as SklearnTree

from ml_from_scratch import DecisionTreeClassifier, train_test_split


@pytest.fixture(scope="module")
def split(solution):
    X, y = solution.load_heart_unique()
    return train_test_split(X, y, test_size=0.2, random_state=42)


def test_backend_selects_the_implementation(solution) -> None:
    assert isinstance(solution.SwitchableTree("from_scratch").model, DecisionTreeClassifier)
    assert isinstance(solution.SwitchableTree("sklearn").model, SklearnTree)


@pytest.mark.parametrize("backend", ["from_scratch", "sklearn"])
def test_wrapper_gives_the_result_of_the_model_inside(solution, split, backend) -> None:
    X_train, X_test, y_train, y_test = split
    wrapper = solution.SwitchableTree(backend)
    assert wrapper.fit(X_train, y_train) is wrapper
    direct = solution.BACKENDS[backend](max_depth=4, min_samples_split=10, random_state=42)
    expected = direct.fit(X_train, y_train).predict(X_test)
    np.testing.assert_array_equal(wrapper.predict(X_test), expected)
    assert wrapper.score(X_test, y_test) == pytest.approx(np.mean(expected == y_test))


def test_backends_agree_on_most_patients(solution, split) -> None:
    X_train, X_test, y_train, y_test = split
    ours, library = (
        solution.train_from_config({"backend": b}, X_train, y_train) for b in solution.BACKENDS
    )
    assert np.mean(ours.predict(X_test) == library.predict(X_test)) >= 0.9
    assert ours.score(X_train, y_train) == pytest.approx(library.score(X_train, y_train), abs=0.02)


@pytest.mark.parametrize("backend", ["from_scratch", "sklearn"])
def test_one_threshold_problem_and_column_labels(solution, backend) -> None:
    X = np.arange(20.0).reshape(-1, 1)
    y = (X[:, 0] >= 10).astype(int)
    tree = solution.SwitchableTree(backend, max_depth=1, min_samples_split=2).fit(X, y)
    assert tree.predict(X).shape == (20,)
    # A column of labels must not silently become a 20 x 20 comparison table.
    assert tree.score(X, y.reshape(-1, 1)) == 1.0


def test_unknown_backend_is_rejected(solution) -> None:
    with pytest.raises(ValueError, match="unknown backend 'pytorch'"):
        solution.SwitchableTree("pytorch")


def test_starter_is_importable(starter) -> None:
    with pytest.raises(NotImplementedError, match="TODO"):
        starter.SwitchableTree().fit(np.zeros((2, 1)), np.array([0, 1]))


def test_main_runs_end_to_end(solution, capsys) -> None:
    solution.main()
    out = capsys.readouterr().out
    assert "backend=from_scratch" in out and "backend=sklearn" in out
