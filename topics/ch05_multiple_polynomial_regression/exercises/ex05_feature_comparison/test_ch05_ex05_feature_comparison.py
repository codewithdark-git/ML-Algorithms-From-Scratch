"""Tests for Chapter 5, Exercise 5: Feature Comparison on Heart Data."""

import numpy as np
import pytest


def test_uses_the_real_heart_data(solution) -> None:
    table, patients = solution.load_table(), solution.unique_patients()
    assert table.shape == (1025, 13)
    assert patients.shape == (302, 13)
    assert solution.select(table, ("age",)).mean() == pytest.approx(54.43, abs=0.01)
    assert solution.select(table, ("chol",)).mean() == pytest.approx(246.0, abs=0.01)


def test_main_matches_the_chapter_and_answers_the_question(solution) -> None:
    rows = solution.main()
    train = [row["train_r2"] for row in rows]
    held_out = [row["cv_r2"] for row in rows]
    np.testing.assert_allclose(train, [0.0483, 0.0534, 0.0575], atol=1e-3)
    # The chapter prints 11.8, 3.5 and 3.6 for the full model.
    np.testing.assert_allclose(rows[-1]["coef"], [11.8, 3.5, 3.6], atol=0.06)
    assert train == sorted(train)  # training R^2 cannot fall
    np.testing.assert_allclose(held_out, [0.0279, 0.0244, 0.0241], atol=1e-3)
    assert held_out[2] < held_out[0]  # held-out R^2 can


def test_training_fit_matches_least_squares(solution) -> None:
    patients = solution.unique_patients()
    X = solution.select(patients, ("age", "trestbps", "thalach"))
    y = solution.select(patients, ("chol",)).ravel()
    r2, _ = solution.training_fit(X, y)
    X_bias = np.column_stack((np.ones(len(y)), X))
    errors = y - X_bias @ np.linalg.lstsq(X_bias, y, rcond=None)[0]
    assert r2 == pytest.approx(1 - errors @ errors / np.sum((y - y.mean()) ** 2), abs=1e-8)


def test_one_fold_per_row_equals_leave_one_out(solution) -> None:
    """Leave-one-out errors of least squares are the residuals divided by 1 - leverage."""
    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(12, 1)), rng.normal(size=12)
    A = np.column_stack((np.ones(12), X))
    hat = A @ np.linalg.inv(A.T @ A) @ A.T
    errors = (y - hat @ y) / (1 - np.diag(hat))
    expected = 1 - errors @ errors / np.sum((y - y.mean()) ** 2)
    assert solution.cross_validated_r2(X, y, n_folds=12, n_repeats=1) == pytest.approx(expected)


def test_random_features_raise_training_r2_and_lower_held_out_r2_on_average(solution) -> None:
    """One dataset can be lucky, so the held-out effect is averaged over twenty."""
    rng = np.random.default_rng(0)
    held_out_change = []
    for _ in range(20):
        x = rng.normal(size=(60, 1))
        y = x[:, 0] + rng.normal(size=60)
        with_noise = np.column_stack((x, rng.normal(size=(60, 10))))
        assert solution.training_fit(with_noise, y)[0] >= solution.training_fit(x, y)[0]
        before, after = (
            solution.cross_validated_r2(X, y, n_repeats=2) for X in (x, with_noise)
        )
        held_out_change.append(after - before)
    assert np.mean(held_out_change) < -0.05


def test_starter_shows_the_first_todo(starter) -> None:
    with pytest.raises(NotImplementedError, match="TODO 1"):
        starter.main()
