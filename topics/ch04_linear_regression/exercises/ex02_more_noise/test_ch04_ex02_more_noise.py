"""Tests for Chapter 4, Exercise 2: More Noise."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def results(solution):
    return {noise: solution.run(noise) for noise in (30_000.0, 100_000.0)}


def test_low_noise_run_reproduces_the_book(results) -> None:
    r = results[30_000.0]
    assert r["slope"] == pytest.approx(195.40, abs=0.005)
    assert r["intercept"] == pytest.approx(58_751.75, abs=0.05)
    assert r["r2"] == pytest.approx(0.9765, abs=5e-5)


def test_more_noise_lowers_r2_to_the_expected_level(solution, results) -> None:
    assert results[100_000.0]["r2"] < results[30_000.0]["r2"] - 0.15
    for noise, r in results.items():
        assert r["r2"] == pytest.approx(solution.expected_r2(noise), abs=0.03)
    assert solution.expected_r2(100_000.0) == pytest.approx(0.75)


def test_model_is_not_broken(results) -> None:
    # Least squares scores at least as well as the true line on its own training data.
    for r in results.values():
        assert r["r2_true_line"] <= r["r2"] < r["r2_true_line"] + 0.02


def test_parameter_error_grows_with_the_noise(solution, results) -> None:
    # Same draws, scaled by 10/3, and least squares is linear in y.
    for name, truth in (("slope", solution.TRUE_SLOPE), ("intercept", solution.TRUE_INTERCEPT)):
        errors = [results[noise][name] - truth for noise in (30_000.0, 100_000.0)]
        assert errors[1] / errors[0] == pytest.approx(10 / 3, rel=1e-6)


def test_without_noise_the_line_is_exact(solution) -> None:
    r = solution.run(0.0)
    assert r["slope"] == pytest.approx(200.0)
    assert r["intercept"] == pytest.approx(50_000.0)
    assert r["r2"] == pytest.approx(1.0)


def test_starter_runs_to_its_first_todo(starter, capsys) -> None:
    starter.main()
    assert "TODO" in capsys.readouterr().out


@pytest.mark.slow
def test_main_runs_end_to_end(solution, capsys) -> None:
    solution.main()
    assert "not broken" in capsys.readouterr().out
    assert Path(solution.FIGURE_PATH).is_file()


def test_data_noise_has_the_requested_size(solution) -> None:
    X, y = solution.make_house_data(20_000, noise=100_000.0)
    residual = y - (50_000 + 200 * X.ravel())
    assert np.std(residual) == pytest.approx(100_000.0, rel=0.02)
