"""Tests for Chapter 11, Exercise 2: Elbow Method on Real Data."""

from pathlib import Path

import numpy as np
import pytest


def test_k1_inertia_is_total_sum_of_squares(solution) -> None:
    X = solution.load_iris_data()[0]
    inertias, _ = solution.inertia_curve(X, k_values=(1, 2, 3), n_init=3, random_state=0)
    assert inertias[0] == pytest.approx(((X - X.mean(axis=0)) ** 2).sum(), rel=1e-10)
    # Standardized columns have unit variance, so on the heart data it equals n * d.
    X = solution.load_heart_data()
    inertias, _ = solution.inertia_curve(X, k_values=(1,), n_init=1)
    assert inertias[0] == pytest.approx(1025 * 13, rel=1e-10)


def test_inertia_curve_is_non_increasing(solution) -> None:
    X = solution.load_iris_data()[0]
    inertias, _ = solution.inertia_curve(X, k_values=tuple(range(1, 7)), n_init=5, random_state=0)
    assert np.all(np.diff(inertias) <= 1e-6 * inertias[0])


def test_find_elbow_on_known_curves(solution) -> None:
    assert solution.find_elbow([100.0, 50.0, 10.0, 8.0, 6.0, 5.0], k_values=range(1, 7)) == 3
    assert solution.find_elbow([90.0, 20.0, 15.0, 11.0], k_values=range(1, 5)) == 2
    # Second differences 40 and -30: the large last drop must not look like a bend.
    assert solution.find_elbow([100.0, 50.0, 40.0, 0.0], k_values=range(1, 5)) == 2
    with pytest.raises(ValueError):
        solution.find_elbow([3.0, 2.0], k_values=range(1, 3))


def test_iris_elbow_and_silhouette(solution) -> None:
    X, y = solution.load_iris_data()
    assert X.shape == (150, 4) and len(np.unique(y)) == 3
    res = solution.analyze_dataset(X, k_values=tuple(range(1, 8)), n_init=5, random_state=0)
    # Setosa splits off first and removes most of the inertia, so both criteria
    # pick K = 2 although there are three species.
    assert res["elbow_k"] == 2
    assert res["silhouette_k"] == 2
    assert res["inertias"][1] < 0.25 * res["inertias"][0]


def test_heart_has_no_sharp_elbow(solution) -> None:
    X = solution.load_heart_data()
    np.testing.assert_allclose(X.mean(axis=0), 0, atol=1e-10)
    np.testing.assert_allclose(X.std(axis=0), 1, atol=1e-10)
    res = solution.analyze_dataset(X, k_values=(1, 2, 3, 4), n_init=3, random_state=0)
    # The first split removes less than a fifth of the inertia (Iris: over three
    # quarters), and the clusters it finds are weak.
    assert res["inertias"][1] > 0.8 * res["inertias"][0]
    assert max(res["silhouette"].values()) < 0.25


def test_plot_is_written(solution) -> None:
    X = solution.load_iris_data()[0]
    ks = (1, 2, 3, 4)
    res = solution.analyze_dataset(X, k_values=ks, n_init=2, random_state=0)
    path = solution.plot_elbow_curves({"Iris": res}, k_values=ks)
    assert Path(path).exists()


def test_starter_is_importable(starter) -> None:
    assert starter.__doc__


@pytest.mark.slow
def test_main_runs_end_to_end(solution) -> None:
    results = solution.main()
    assert len(results) == 2
    assert Path("figures/generated/elbow_method_real_data.png").exists()
