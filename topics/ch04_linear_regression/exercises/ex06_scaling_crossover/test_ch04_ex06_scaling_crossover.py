"""Tests for Chapter 4, Exercise 6: Scaling Crossover.

Whether and where a crossover appears depends on the machine, so the tests check the two
algorithms, the iteration counts and the crossover rule, not the measured times.
"""

from pathlib import Path

import numpy as np
import pytest

from ml_from_scratch import LinearRegression, r2_score


@pytest.fixture(scope="module")
def data(solution):
    return solution.make_data(1_000)


def test_both_methods_match_the_maintained_class(solution, data) -> None:
    A, _, y, _ = data
    exact = LinearRegression().fit_normal_equation(A[:, 1:], y)
    np.testing.assert_allclose(solution.normal_equation(A, y), exact.weights_, atol=1e-10)
    gd = LinearRegression(learning_rate=0.1, n_iters=30).fit(A[:, 1:], y)
    np.testing.assert_allclose(solution.gradient_descent(A, y, 30), gd.weights_, atol=1e-10)


def test_iteration_count_is_the_first_to_reach_the_target(solution, data) -> None:
    A, A_test, y, y_test = data
    k = solution.iterations_needed(A, y, A_test, y_test)
    r2 = [r2_score(y_test, A_test @ solution.gradient_descent(A, y, n)) for n in (k - 1, k)]
    assert r2[0] < solution.TARGET_R2 <= r2[1]


def test_iteration_count_does_not_grow_with_the_rows(solution) -> None:
    counts = []
    for n in (1_000, 20_000):
        A, A_test, y, y_test = solution.make_data(n)
        counts.append(solution.iterations_needed(A, y, A_test, y_test))
    assert abs(counts[1] - counts[0]) <= 3


def test_unreachable_target_returns_none(solution, data) -> None:
    A, A_test, y, y_test = data
    assert solution.iterations_needed(A, y, A_test, y_test, target=0.9999, max_iters=100) is None


def test_measure_reports_both_methods_above_the_target(solution) -> None:
    r = solution.measure(200, repeats=1)
    assert r["ne_r2"] >= solution.TARGET_R2
    assert r["gd_r2"] >= solution.TARGET_R2
    assert r["ne_seconds"] > 0
    assert r["gd_seconds"] > 0


@pytest.mark.parametrize(
    ("gd_seconds", "expected"),
    [
        ([2.0, 2.0, 2.0], None),
        ([2.0, 0.5, 0.5], 100),
        ([0.5, 0.5, 0.5], 10),
        ([0.5, 2.0, 0.5], 1000),  # an early win that does not last is not the crossover
        ([0.5, 0.5, 2.0], None),
    ],
)
def test_first_crossover(solution, gd_seconds, expected) -> None:
    results = [{"gd_seconds": s, "ne_seconds": 1.0} for s in gd_seconds]
    assert solution.first_crossover((10, 100, 1000), results) == expected


def test_median_seconds_measures_the_task(solution, monkeypatch) -> None:
    clock = iter([10.0, 10.5, 20.0, 23.0, 30.0, 31.0])  # three runs of 0.5, 3 and 1 seconds
    monkeypatch.setattr(solution.time, "perf_counter", lambda: next(clock))
    assert solution.median_seconds(lambda: None, repeats=3) == pytest.approx(1.0)


def test_figure_is_written(solution) -> None:
    results = [{"ne_seconds": 1e-4, "gd_seconds": 1e-3}, {"ne_seconds": 1e-3, "gd_seconds": 2e-3}]
    assert Path(solution.plot_results({"examples": ((100, 1000), results)})).is_file()


def test_starter_runs_to_its_first_todo(starter, capsys) -> None:
    starter.main()
    assert "TODO" in capsys.readouterr().out


@pytest.mark.slow
def test_main_runs_end_to_end(solution, capsys) -> None:
    solution.main()
    assert "growing number of features" in capsys.readouterr().out
    assert Path(solution.FIGURE_PATH).is_file()
