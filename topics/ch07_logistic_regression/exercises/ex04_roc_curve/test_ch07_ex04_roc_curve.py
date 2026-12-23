"""Tests for Chapter 7, Exercise 4: ROC Curve."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.metrics import roc_curve as sk_roc_curve


def _area(solution, y, s) -> float:
    return solution.auc(*solution.roc_curve(y, s)[:2])


def test_hand_worked_example(solution) -> None:
    fpr, tpr, thresholds = solution.roc_curve([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
    np.testing.assert_allclose(fpr, [0, 0, 0.5, 0.5, 1])
    np.testing.assert_allclose(tpr, [0, 0.5, 0.5, 1, 1])
    np.testing.assert_allclose(thresholds, [np.inf, 0.8, 0.4, 0.35, 0.1])
    assert solution.auc(fpr, tpr) == pytest.approx(0.75)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_sklearn_even_with_ties(solution, seed) -> None:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, 200)
    scores = np.round(0.3 * y + rng.random(200), 1)  # rounding creates many ties
    fpr, tpr, thresholds = solution.roc_curve(y, scores)
    sk_fpr, sk_tpr, sk_thresholds = sk_roc_curve(y, scores, drop_intermediate=False)
    np.testing.assert_allclose(fpr, sk_fpr)
    np.testing.assert_allclose(tpr, sk_tpr)
    np.testing.assert_allclose(thresholds, sk_thresholds)
    assert solution.auc(fpr, tpr) == pytest.approx(roc_auc_score(y, scores))


def test_perfect_reversed_and_constant_scores(solution) -> None:
    y = np.array([0, 0, 1, 1, 1])
    assert _area(solution, y, y) == 1.0
    assert _area(solution, y, -y) == 0.0
    assert _area(solution, y, np.full(5, 0.3)) == 0.5


def test_one_class_only_is_an_error(solution) -> None:
    with pytest.raises(ValueError, match="one positive and one negative"):
        solution.roc_curve([1, 1, 1], [0.1, 0.2, 0.3])


def test_unique_rows_leave_61_test_patients(solution) -> None:
    y_test, scores = solution.heart_test_scores(unique_rows=True, n_iters=50)
    assert len(y_test) == len(scores) == 61  # 20% of 302, rounded up


def test_main_reports_the_heart_auc(solution) -> None:
    result = solution.main()
    assert result["auc"] == pytest.approx(0.914, abs=0.01)
    assert np.mean(result["auc_unique_rows"]) == pytest.approx(0.88, abs=0.02)
    assert np.mean(result["auc_unique_rows"]) < result["auc"]
    assert Path(solution.FIGURE_PATH).stat().st_size > 1000


def test_starter_runs_to_its_first_todo(starter, capsys) -> None:
    starter.main()
    assert "TODO" in capsys.readouterr().out
