"""Tests for Chapter 7, Exercise 3: Two-Feature Decision Boundary."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture(scope="module")
def two_feature_fit(solution):
    X_train, X_test, y_train, y_test = solution.load_heart_split()
    cols = [solution.HEART_FEATURES.index(name) for name in solution.PAIR]
    scaler, model = solution.fit_scaled(X_train[:, cols], y_train)
    return scaler, model, X_test[:, cols]


def test_points_on_the_line_have_probability_one_half(solution, two_feature_fit) -> None:
    scaler, model, _ = two_feature_fit
    x1 = np.linspace(80, 200, 7)
    line = solution.boundary_line(scaler, model, x1)
    proba = model.predict_proba(scaler.transform(np.column_stack([x1, line])))[:, 1]
    np.testing.assert_allclose(proba, 0.5, atol=1e-10)
    np.testing.assert_allclose(np.diff(line, n=2), 0, atol=1e-10)  # a straight line


def test_sides_of_the_line_match_the_predictions(solution, two_feature_fit) -> None:
    scaler, model, X_test = two_feature_fit
    above = X_test[:, 1] > solution.boundary_line(scaler, model, X_test[:, 0])
    assert model.coef_[1] > 0  # more ST depression, higher predicted risk
    np.testing.assert_array_equal(model.predict(scaler.transform(X_test)) == 1, above)


def test_higher_peak_heart_rate_lowers_the_predicted_risk(two_feature_fit) -> None:
    _, model, _ = two_feature_fit
    assert model.coef_[0] < 0


def test_vertical_boundary_is_reported(solution, two_feature_fit) -> None:
    scaler, *_ = two_feature_fit
    vertical = SimpleNamespace(coef_=np.array([1.0, 0.0]), intercept_=0.0)
    with pytest.raises(ValueError, match="vertical"):
        solution.boundary_line(scaler, vertical, np.array([150.0]))


def test_main_compares_with_the_full_model(solution) -> None:
    res = solution.main()
    assert res["two"]["test_accuracy"] == pytest.approx(0.737, abs=0.02)
    assert res["all"]["test_accuracy"] == pytest.approx(0.824, abs=0.015)
    assert res["two"]["train_loss"] > res["all"]["train_loss"] + 0.1
    assert Path(solution.FIGURE_PATH).stat().st_size > 1000


def test_starter_runs_to_its_first_todo(starter, capsys) -> None:
    starter.main()
    assert "TODO" in capsys.readouterr().out
