"""Tests for Chapter 3, Exercise 4: Scaling Experiment.

The assertions are about update counts, which are reproducible. Wall times depend on the
machine and its load, so they are only checked for being positive.
"""

from pathlib import Path

import numpy as np
import pytest

from ml_from_scratch import batch_gradient_descent


def test_batch_updates_match_the_maintained_cost_history(solution) -> None:
    X, y = solution.make_data(300, seed=1)
    target = solution.optimal_cost(X, y) + 0.1
    seconds, updates = solution.time_to_cost(X, y, target, batch_size=None)
    # history[k] is the cost after k updates.
    _, history = batch_gradient_descent(X, y, learning_rate=0.01, n_iters=updates + 1)
    assert history[updates] <= target
    # The cost is checked every 5%, so the true crossing is at most that much earlier.
    assert history[int(updates / 1.06) - 1] > target
    assert seconds > 0


def test_update_count_barely_depends_on_the_data_size(solution) -> None:
    counts = {}
    for n in (1_000, 20_000):
        X, y = solution.make_data(n)
        target = solution.optimal_cost(X, y) + 0.1
        for name, batch_size in solution.BATCH_SIZES.items():
            counts[name, n] = solution.time_to_cost(X, y, target, batch_size, random_state=0)[1]
    for name in solution.BATCH_SIZES:
        assert 0.7 < counts[name, 20_000] / counts[name, 1_000] < 1.4
    # So SGD needs far less than one pass over the larger data set.
    assert counts["SGD", 20_000] < 1_000


def test_tight_threshold_stops_sgd_but_not_the_others(solution) -> None:
    X, y = solution.make_data(2_000)
    target = solution.optimal_cost(X, y) + solution.THRESHOLDS["tight"]
    reached = {
        name: np.isfinite(
            solution.time_to_cost(X, y, target, size, max_updates=3_000, random_state=0)[0]
        )
        for name, size in solution.BATCH_SIZES.items()
    }
    assert reached == {"batch": True, "SGD": False, "mini-batch (32)": True}


def test_target_met_at_the_start_needs_no_updates(solution) -> None:
    X, y = solution.make_data(50)
    assert solution.time_to_cost(X, y, target=1e9) == (0.0, 0)


def test_impossible_target_returns_nan(solution) -> None:
    X, y = solution.make_data(50)
    seconds, updates = solution.time_to_cost(X, y, target=0.0, max_updates=30)
    assert np.isnan(seconds)
    assert updates == 30


def test_scaling_exponent_recovers_a_power_law(solution) -> None:
    sizes = (10, 100, 1000)
    assert solution.scaling_exponent(sizes, [1e-3, 1e-2, 1e-1]) == pytest.approx(1.0)
    assert solution.scaling_exponent(sizes, [2.0, 2.0, 2.0]) == pytest.approx(0.0)
    # Sizes that never reached the threshold are left out.
    assert solution.scaling_exponent(sizes, [1.0, float("nan"), 100.0]) == pytest.approx(1.0)
    assert np.isnan(solution.scaling_exponent(sizes, [1.0, float("nan"), float("nan")]))


def test_experiment_and_figure_on_small_sizes(solution) -> None:
    sizes = (50, 100)
    results = solution.run_experiment(sizes, repeats=1, max_updates=500)
    assert set(results) == {(t, m) for t in solution.THRESHOLDS for m in solution.BATCH_SIZES}
    assert all(len(runs) == 2 for runs in results.values())
    assert Path(solution.plot_results(sizes, results)).is_file()


def test_starter_runs_to_its_first_todo(starter, capsys) -> None:
    starter.main()
    assert "TODO" in capsys.readouterr().out


@pytest.mark.slow
def test_main_runs_end_to_end(solution, capsys) -> None:
    solution.main()
    assert "tight threshold" in capsys.readouterr().out
    assert Path(solution.FIGURE_PATH).is_file()
