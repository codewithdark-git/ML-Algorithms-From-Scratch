"""Tests for Chapter 12, Exercise 6: K-Means Initialization."""

from pathlib import Path

import numpy as np
import pytest


def test_synthetic_data_every_start_reaches_the_same_fit(solution) -> None:
    runs = solution.run_starts(solution.make_overlap_data(), 3, seeds=range(4))
    for models in runs.values():
        for model in models:  # the chapter reports -1644.27
            assert model.lower_bound_ == pytest.approx(-1644.27, abs=0.05)
    iterations = {m: np.mean([g.n_iter_ for g in models]) for m, models in runs.items()}
    assert iterations["kmeans"] < iterations["random"]
    # The chapter's class converged in 32 iterations with random_state=0.
    assert runs["kmeans"][0].n_iter_ == 32


def test_heart_data_random_starts_disagree(solution) -> None:
    X, _ = solution.load_heart()
    assert X.shape == (1025, 13)
    runs = solution.run_starts(X, 2, seeds=range(6))
    values = {
        m: solution.distinct_values([g.lower_bound_ for g in models]) for m, models in runs.items()
    }
    assert len(values["random"]) > 1
    assert len(values["kmeans"]) == 1
    # The chapter reports -10766.2 for its K-Means start.
    assert values["kmeans"][0] == pytest.approx(-10766.2, abs=0.1)
    assert max(values["random"]) > values["kmeans"][0] + 100


def test_oldpeak_zero_collapses(solution) -> None:
    from ml_from_scratch import load_heart_disease

    X, scaler = solution.load_heart(solution.CONTINUOUS)
    model = solution.make_model("kmeans", 2, seed=0).fit(X)
    collapsed = solution.collapsed_variances(model, solution.CONTINUOUS, scaler)
    assert len(collapsed) == 1
    _, column, value, weight = collapsed[0]
    assert column == "oldpeak"
    assert value == pytest.approx(0.0, abs=1e-6)
    # The component holds the rows with oldpeak == 0, about a third of the data.
    share_zero = np.mean(load_heart_disease()[0][:, 9] == 0)
    assert weight == pytest.approx(share_zero, abs=0.005)


def test_no_collapse_is_reported_for_healthy_data(solution) -> None:
    from ml_from_scratch import StandardScaler

    scaler = StandardScaler()
    X = scaler.fit_transform(solution.make_overlap_data())
    model = solution.make_model("kmeans", 3, seed=0).fit(X)
    assert solution.collapsed_variances(model, ("a", "b"), scaler) == []


def test_distinct_values_merges_near_duplicates(solution) -> None:
    assert solution.distinct_values([-10.0, -5.0, -10.1, -5.0]) == [-5.0, -10.0]
    assert solution.distinct_values([]) == []


def test_plot_is_written(solution) -> None:
    runs = {"synthetic": solution.run_starts(solution.make_overlap_data(), 3, seeds=(0,))}
    assert Path(solution.plot_starts(runs)).exists()


@pytest.mark.slow
def test_main_runs_end_to_end(solution) -> None:
    out = solution.main()
    assert [c[1] for c in out["collapsed"]] == ["oldpeak"]


def test_starter_is_importable(starter) -> None:
    assert starter.__doc__
