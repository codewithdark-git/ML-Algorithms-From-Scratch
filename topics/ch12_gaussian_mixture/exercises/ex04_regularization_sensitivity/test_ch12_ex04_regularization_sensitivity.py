"""Tests for Chapter 12, Exercise 4: Regularization Sensitivity."""

from pathlib import Path

import numpy as np
import pytest

BOOK_VALUES = (1e-8, 1e-6, 1e-4, 1e-2)


@pytest.fixture(scope="module")
def small_rows(solution):
    return solution.sweep(solution.make_small_data(), reg_values=BOOK_VALUES)


def test_book_values_are_included(solution) -> None:
    assert set(BOOK_VALUES) <= set(solution.REG_VALUES)


def test_covariance_health_by_hand(solution) -> None:
    covs = np.array([np.diag([4.0, 1.0]), np.diag([0.5, 5.0])])
    assert solution.covariance_health(covs) == pytest.approx((0.5, 10.0))


def test_large_clusters_do_not_care(solution) -> None:
    rows = solution.sweep(solution.make_overlap_data(), reg_values=(1e-8, 1e-2), n_init=1)
    assert not any(r["collapsed"] for r in rows)
    assert abs(rows[0]["log_likelihood"] - rows[1]["log_likelihood"]) < 0.5


def test_small_clusters_collapse_onto_reg_covar(small_rows) -> None:
    for row in small_rows[:3]:  # 1e-8, 1e-6 and 1e-4
        assert row["collapsed"]
        assert row["min_eigenvalue"] == pytest.approx(row["reg_covar"], rel=0.01)
        assert row["smallest_component"] == pytest.approx(2.0, abs=0.1)
    assert not small_rows[3]["collapsed"]
    # Smaller reg_covar: higher likelihood and worse conditioning.
    likelihood = [r["log_likelihood"] for r in small_rows]
    condition = [r["condition_number"] for r in small_rows]
    assert likelihood == sorted(likelihood, reverse=True)
    assert condition == sorted(condition, reverse=True)
    # Two points gain log(100) / 2 each when the collapsed variance shrinks 100-fold.
    assert likelihood[0] - likelihood[1] == pytest.approx(np.log(100), abs=0.05)


def test_zero_regularization_fails_on_degenerate_data(solution) -> None:
    message = solution.fails_without_regularization()
    assert message is not None and "positive definite" in message


def test_main_runs_and_saves_the_plot(solution) -> None:
    assert len(solution.main()) == 2
    assert Path("figures/generated/reg_covar_sensitivity.png").exists()


def test_starter_is_importable(starter) -> None:
    assert starter.__doc__
