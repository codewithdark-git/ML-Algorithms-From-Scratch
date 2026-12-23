"""Tests for Chapter 14, Exercise 2: Number of Collocation Points."""

import numpy as np
import pytest


@pytest.fixture(scope="module")
def runs(solution):
    return solution.compare_collocation_counts()


def test_chapter_run_with_20_points_reproduces_the_book(solution) -> None:
    # Experiment 1 in Chapter 14 prints an MSE of 0.000071.
    assert solution.solve_with_n_collocation(20)["mse"] == pytest.approx(7.1e-5, rel=0.05)


def test_more_collocation_points_fit_better(runs) -> None:
    # Observed means over 5 seeds: MSE 2.8e-4 vs 1.2e-4, dense physics loss 0.26 vs 0.05.
    assert runs[50]["mse"] < runs[5]["mse"] < 1e-3
    assert runs[5]["physics_loss_dense"] > 3 * runs[50]["physics_loss_dense"]


def test_few_points_satisfy_physics_only_where_enforced(runs) -> None:
    five, fifty = runs[5], runs[50]
    # With 5 points the residual is small at the points but large in between.
    assert five["physics_loss_dense"] > 10 * five["physics_loss_train"]
    # With 50 points the equation holds about equally well everywhere.
    assert fifty["physics_loss_dense"] < 3 * fifty["physics_loss_train"]


def test_collocation_points_are_seeded_and_in_domain(solution) -> None:
    a = solution.solve_with_n_collocation(5, epochs=1, seed=3)["x_collocation"]
    b = solution.solve_with_n_collocation(5, epochs=1, seed=3)["x_collocation"]
    np.testing.assert_array_equal(a, b)
    assert a.shape == (5, 1)
    assert np.all((a >= 0) & (a <= 1))


def test_starter_is_importable(starter) -> None:
    assert starter.__doc__


@pytest.mark.slow
def test_main_runs_end_to_end(solution) -> None:
    summary = solution.main()
    assert summary[50]["physics_loss_dense"] < summary[5]["physics_loss_dense"]
