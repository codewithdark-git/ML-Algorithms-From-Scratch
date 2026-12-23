"""Tests for Chapter 11, Exercise 6: Outlier Detection."""

from pathlib import Path

import numpy as np
import pytest


def test_planted_outliers_are_far_from_the_blobs(solution) -> None:
    X, is_outlier = solution.make_data_with_outliers(n_outliers=10, min_gap=3.0)
    assert X.shape == (310, 2) and is_outlier.sum() == 10
    gaps = np.linalg.norm(X[is_outlier][:, None] - X[~is_outlier], axis=2).min(axis=1)
    assert gaps.min() > 3.0


def test_distances_match_the_definition(solution) -> None:
    X, _ = solution.make_data_with_outliers(n_outliers=5)
    flagged, distances, model = solution.detect_outliers(X)
    expected = np.linalg.norm(X - model.cluster_centers_[model.labels_], axis=1)
    np.testing.assert_allclose(distances, expected, atol=1e-10)
    np.testing.assert_array_equal(flagged, distances > distances.mean() + 3 * distances.std())


def test_a_few_outliers_are_all_found(solution) -> None:
    X, is_outlier = solution.make_data_with_outliers(n_outliers=5)
    flagged, _, _ = solution.detect_outliers(X)
    np.testing.assert_array_equal(flagged, is_outlier)


def test_many_outliers_hide_one_another(solution) -> None:
    recalls = solution.recall_by_outlier_count(counts=(2, 40), n_repeats=3)
    assert recalls[2] == 1.0
    assert recalls[40] < 0.5


def test_score_flags_by_hand_and_with_empty_sets(solution) -> None:
    truth = np.array([True, True, False, False])
    s = solution.score_flags(np.array([True, False, True, False]), truth)
    assert (s["precision"], s["recall"], s["f1"]) == (0.5, 0.5, 0.5)
    nothing = np.zeros(4, dtype=bool)
    assert solution.score_flags(nothing, truth)["precision"] == 0.0
    assert solution.score_flags(nothing, nothing)["f1"] == 0.0


def test_the_iqr_cutoff_by_hand(solution) -> None:
    rows = solution.cutoffs(np.arange(0.0, 41.0))  # quartiles 10 and 30
    assert rows["Q3 + 1.5 IQR"] == pytest.approx(30 + 1.5 * 20)
    assert rows["95th percentile"] == pytest.approx(38.0)


def test_identical_distances_flag_nothing(solution) -> None:
    distances = np.full(10, 1.5)
    assert solution.three_sigma_cutoff(distances) == pytest.approx(1.5)
    assert not np.any(distances > solution.three_sigma_cutoff(distances))


def test_main_scores_every_rule_and_saves_the_plot(solution) -> None:
    out = solution.main()
    three_sigma = out["rules"]["mean + 3 std"]
    # With 20 outliers in 320 points: no false alarm, but a good share is missed.
    assert three_sigma["precision"] == 1.0
    assert 0.3 < three_sigma["recall"] < 0.9
    assert Path("figures/generated/outlier_detection.png").exists()


def test_starter_is_importable(starter) -> None:
    assert starter.__doc__
