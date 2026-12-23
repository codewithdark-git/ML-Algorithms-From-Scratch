"""Tests for Chapter 15, Exercise 5: Stratified K-Fold."""

import numpy as np
import pytest


@pytest.fixture(scope="module")
def heart(solution):
    return solution.load_heart_unique()


@pytest.mark.parametrize("splitter", ["k_fold_indices", "stratified_k_fold_indices"])
def test_folds_are_a_partition(solution, heart, splitter) -> None:
    _, y = heart
    folds = list(getattr(solution, splitter)(y, k=5, random_state=3))
    assert len(folds) == 5
    np.testing.assert_array_equal(
        np.sort(np.concatenate([test for _, test in folds])), np.arange(len(y))
    )
    for train, test in folds:
        assert np.intersect1d(train, test).size == 0
        assert len(train) + len(test) == len(y)


@pytest.mark.parametrize("k", [2, 5, 7])
def test_class_counts_and_fold_sizes_differ_by_at_most_one(solution, k) -> None:
    y = np.array(["a"] * 71 + ["b"] * 22 + ["c"] * 10)
    np.random.default_rng(0).shuffle(y)
    tests = [test for _, test in solution.stratified_k_fold_indices(y, k=k)]
    assert np.ptp([len(t) for t in tests]) <= 1
    for label in "abc":
        assert np.ptp([np.sum(y[t] == label) for t in tests]) <= 1


def test_fold_shares_are_closer_than_plain_k_fold(solution, heart) -> None:
    _, y = heart
    strat = solution.fold_shares(y, solution.stratified_k_fold_indices(y))
    plain = solution.fold_shares(y, solution.k_fold_indices(y))
    assert np.abs(strat - y.mean()).max() < 0.02
    assert np.ptp(strat) < np.ptp(plain)


def test_rare_class_reaches_every_fold(solution, heart) -> None:
    _, y = solution.make_imbalanced(*heart)
    assert y.sum() == 12
    stats = solution.balance_over_seeds(y, n_seeds=60)
    assert stats["stratified"]["runs_with_empty_fold"] == 0
    assert stats["stratified"]["min_share"] > 0
    assert stats["plain"]["runs_with_empty_fold"] > 0


def test_seed_controls_the_shuffle(solution, heart) -> None:
    _, y = heart
    first, again, other = (
        [test.tolist() for _, test in solution.stratified_k_fold_indices(y, random_state=seed)]
        for seed in (1, 1, 2)
    )
    assert first == again
    assert first != other


def test_impossible_requests_are_rejected(solution) -> None:
    with pytest.raises(ValueError, match="fewer than k"):
        list(solution.stratified_k_fold_indices(np.array([0] * 20 + [1] * 3), k=5))
    with pytest.raises(ValueError, match="at least 2"):
        list(solution.stratified_k_fold_indices(np.array([0, 1] * 5), k=1))


def test_pipeline_beats_the_healthy_baseline(solution, heart) -> None:
    X, y = heart
    scores = solution.cross_validate(
        solution.make_pipeline, X, y, solution.stratified_k_fold_indices(y)
    )
    assert scores.shape == (5,)
    assert scores.mean() > 0.75  # always answering "healthy" gives 0.54


def test_starter_is_importable(starter) -> None:
    with pytest.raises(NotImplementedError, match="TODO"):
        starter.stratified_k_fold_indices(np.array([0, 1] * 5))


@pytest.mark.slow
def test_main_runs_end_to_end(solution, capsys) -> None:
    solution.main()
    assert "stratified fold shares" in capsys.readouterr().out
