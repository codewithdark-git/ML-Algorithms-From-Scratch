"""Tests for Chapter 16, Exercise 5: Property-Based Test."""

import numpy as np
import pytest


@pytest.mark.parametrize("factor", [0.1, 0.5, 2.0, 10.0, 100.0])
def test_scaling_keeps_the_labels(solution, factor) -> None:
    assert solution.find_counterexample(factor, n_datasets=20) is None


def test_tiny_factor_breaks_the_property_and_scaled_tol_repairs_it(solution) -> None:
    assert solution.find_counterexample(1e-6) is not None
    assert solution.find_counterexample(1e-6, scale_tol=True) is None


def test_the_reason_is_the_absolute_tolerance(solution) -> None:
    X, k = solution.make_random_data(solution.find_counterexample(1e-6))
    movement = solution.first_centroid_movement(X, k)
    tiny_movement = solution.first_centroid_movement(1e-6 * X, k)
    assert movement > solution.TOL > tiny_movement
    assert tiny_movement == pytest.approx(1e-6 * movement, rel=1e-6)
    assert solution.fit_kmeans(X, k).n_iter_ > 1
    assert solution.fit_kmeans(1e-6 * X, k).n_iter_ == 1


def test_first_movement_by_hand(solution, monkeypatch) -> None:
    X = np.array([[0.0], [2.0], [10.0], [12.0]])
    start = np.array([[0.0], [10.0]])  # the group means are 1 and 11, so both move by 1
    monkeypatch.setattr(solution.KMeans, "_initialize_centroids", lambda *args: start)
    assert solution.first_centroid_movement(X, 2) == pytest.approx(np.sqrt(2))


def test_the_check_can_fail(solution, monkeypatch) -> None:
    """A clustering that depends on the units must be caught."""

    class UnitDependent:
        def __init__(self, X):
            self.labels_ = (X[:, 0] > 1.0).astype(int)

    monkeypatch.setattr(solution, "fit_kmeans", lambda X, k, tol=0: UnitDependent(X))
    assert not solution.labels_survive_scaling(np.array([[0.5], [3.0]]), 2, 10.0)


def test_random_data_are_reproducible_and_varied(solution) -> None:
    first, k = solution.make_random_data(3)
    again, _ = solution.make_random_data(3)
    np.testing.assert_array_equal(first, again)
    assert first.shape[0] >= k
    assert len({solution.make_random_data(seed)[0].shape for seed in range(10)}) > 5
    with pytest.raises(ValueError, match="positive"):
        solution.labels_survive_scaling(first, k, 0.0)


def test_starter_is_importable(starter) -> None:
    X, k = starter.make_random_data(0)
    with pytest.raises(NotImplementedError, match="TODO"):
        starter.labels_survive_scaling(X, k, 10)


def test_main_runs_end_to_end(solution, capsys) -> None:
    solution.main()
    assert "converged and stops too early" in capsys.readouterr().out
