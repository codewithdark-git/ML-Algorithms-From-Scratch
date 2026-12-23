"""Tests for Chapter 16, Exercise 3: Monitoring Design."""

import numpy as np
import pytest


@pytest.fixture(scope="module")
def deployed(solution):
    return solution.deploy()


def run_windows(solution, deployed, situation, n_windows=2, seed=0):
    """Fresh accuracy counter, then the names of the alarms of each window."""
    pipeline, monitor, X_new, y_new = deployed
    monitor.accuracy_alarms_in_a_row = 0
    rng = np.random.default_rng(seed)
    names = []
    for _ in range(n_windows):
        X, y, response_ms = solution.make_window(situation, X_new, y_new, rng)
        alarms = monitor.check(X, pipeline.predict(X), response_ms, y_true=y)
        names.append({alarm.signal for alarm in alarms})
    return names, monitor.should_retrain


def test_design_covers_every_kind_of_signal(solution) -> None:
    assert set(solution.LIMITS) == {
        "input_drift", "missing_values", "prediction_drift", "accuracy_drop", "response_time",
    }  # fmt: skip
    for signal in solution.DESIGN:
        assert signal.limit > 0 and signal.measure and signal.action and signal.available
    assert "Retrain" in solution.RETRAINING_RULE


def test_normal_traffic_raises_no_alarm(solution, deployed) -> None:
    names, retrain = run_windows(solution, deployed, "normal", n_windows=10)
    assert names == [set()] * 10
    assert not retrain


def test_changed_cholesterol_test_is_seen_in_the_inputs(solution, deployed) -> None:
    pipeline, monitor, X_new, y_new = deployed
    X, y, ms = solution.make_window(
        "cholesterol test changed", X_new, y_new, np.random.default_rng(0)
    )
    drift = [a for a in monitor.check(X, pipeline.predict(X), ms) if a.signal == "input_drift"]
    assert len(drift) == 1 and drift[0].detail == "chol"


def test_changed_disease_pattern_is_seen_only_in_the_accuracy(solution, deployed) -> None:
    names, retrain = run_windows(solution, deployed, "disease pattern changed")
    assert names == [{"accuracy_drop"}] * 2
    assert retrain
    _, after_one_window = run_windows(solution, deployed, "disease pattern changed", n_windows=1)
    assert not after_one_window


def test_slow_server_does_not_ask_for_retraining(solution, deployed) -> None:
    names, retrain = run_windows(solution, deployed, "slow server")
    assert names == [{"response_time"}] * 2
    assert not retrain


def test_missing_labels_and_missing_column(solution, deployed) -> None:
    pipeline, monitor, X_new, y_new = deployed
    X, _, ms = solution.make_window("normal", X_new, y_new, np.random.default_rng(1))
    assert monitor.check(X, pipeline.predict(X), ms) == []  # no diagnoses yet: no accuracy
    X[:, solution.HEART_FEATURES.index("ca")] = np.nan
    alarms = monitor.check(X, pipeline.predict(X), ms)
    assert ("missing_values", 1.0, "ca") in {(a.signal, a.value, a.detail) for a in alarms}


def test_invalid_requests(solution, deployed) -> None:
    _, monitor, X_new, y_new = deployed
    with pytest.raises(ValueError, match="at least one patient"):
        monitor.check(X_new[:0], y_new[:0], np.array([]))
    with pytest.raises(ValueError, match="unknown situation"):
        solution.make_window("flood", X_new, y_new, np.random.default_rng(0))


def test_starter_review_lists_the_gaps(starter) -> None:
    assert len(starter.review(starter.DESIGN, starter.RETRAINING_RULE)) == 5
    full = [starter.Signal(t, t, "m", 0.1, "now", "act") for t in
            ("inputs", "outputs", "accuracy", "response time")]  # fmt: skip
    assert starter.review(full, "Retrain when accuracy stays low for two whole weeks.") == []


@pytest.mark.slow
def test_main_runs_end_to_end(solution, capsys) -> None:
    solution.main()
    assert "retrain: yes" in capsys.readouterr().out
