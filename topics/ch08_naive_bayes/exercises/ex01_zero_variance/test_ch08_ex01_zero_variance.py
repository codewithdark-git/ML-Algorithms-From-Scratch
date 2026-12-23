"""Tests for Chapter 8, Exercise 1: Zero Variance."""

import numpy as np
import pytest


@pytest.mark.parametrize("constant_class", [0, 1])
def test_data_has_one_constant_feature(solution, constant_class) -> None:
    X, y = solution.make_zero_variance_data(constant_class)
    assert np.ptp(X[y == constant_class, 0]) == 0
    assert np.ptp(X[y != constant_class, 0]) > 1


@pytest.mark.parametrize("constant_class", [0, 1])
def test_without_epsilon_the_constant_class_always_wins(solution, constant_class) -> None:
    X, y = solution.make_zero_variance_data(constant_class)
    r = solution.fit_and_predict(X, y, var_smoothing=0.0)
    assert r["model"].var_[constant_class, 0] == 0
    assert np.all(r["predictions"] == constant_class)
    assert np.all(np.isnan(r["proba"]))
    assert r["accuracy"] == 0.5
    assert any("divide by zero" in message for message in r["warnings"])


@pytest.mark.parametrize("constant_class", [0, 1])
def test_epsilon_repairs_both_outputs(solution, constant_class) -> None:
    X, y = solution.make_zero_variance_data(constant_class)
    r = solution.fit_and_predict(X, y, var_smoothing=1e-9)
    assert r["warnings"] == []
    assert np.all(np.isfinite(r["proba"]))
    np.testing.assert_allclose(r["proba"].sum(axis=1), 1)
    assert r["accuracy"] > 0.95


def test_without_a_constant_feature_epsilon_changes_nothing(solution) -> None:
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 30)
    X = rng.standard_normal((60, 2)) + y[:, None]
    plain = solution.fit_and_predict(X, y, 0.0)
    smoothed = solution.fit_and_predict(X, y, 1e-9)
    np.testing.assert_allclose(plain["proba"], smoothed["proba"], atol=1e-6)


def test_main_runs_end_to_end(solution, capsys) -> None:
    assert len(solution.main()) == 4
    assert "NaN probabilities: 200 of 200" in capsys.readouterr().out


def test_starter_runs_to_its_first_todo(starter, capsys) -> None:
    starter.main()
    assert "TODO" in capsys.readouterr().out
