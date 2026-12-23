"""Tests for Chapter 15, Exercise 4: Pipeline-Aware Cross-Validation."""

import copy

import numpy as np
import pytest


def test_folds_partition_the_rows(solution) -> None:
    folds = list(solution.k_fold_indices(23, k=5, random_state=0))
    assert len(folds) == 5
    sizes = sorted(len(test) for _, test in folds)
    assert sizes == [4, 4, 5, 5, 5]
    all_test = np.concatenate([test for _, test in folds])
    np.testing.assert_array_equal(np.sort(all_test), np.arange(23))
    for train, test in folds:
        assert len(np.intersect1d(train, test)) == 0
        assert len(train) + len(test) == 23
    with pytest.raises(ValueError):
        list(solution.k_fold_indices(3, k=5))


def test_scores_match_manual_fresh_pipelines(solution) -> None:
    X, y = solution.make_data(n_samples=120, random_state=1)
    template = solution.make_pipeline(n_iters=100)
    scores, fitted = solution.k_fold_cross_validation(
        template, X, y, k=4, random_state=3, return_pipelines=True
    )
    manual = []
    for train, test in solution.k_fold_indices(len(y), 4, 3):
        pipe = solution.make_pipeline(n_iters=100).fit(X[train], y[train])
        manual.append(pipe.score(X[test], y[test]))
    np.testing.assert_allclose(scores, manual)
    assert len({id(p) for p in fitted}) == 4
    assert all(p is not template for p in fitted)
    assert scores.mean() > 0.7


def test_heart_scores_match_the_chapter(solution) -> None:
    X, y = solution.load_heart_train()
    assert X.shape == (242, 13)
    scores = solution.k_fold_cross_validation(solution.chapter_pipeline(), X, y, k=5)
    np.testing.assert_allclose(scores, [0.857, 0.816, 0.771, 0.833, 0.708], atol=6e-4)


def test_caller_pipeline_is_left_untouched(solution) -> None:
    X, y = solution.make_data(n_samples=80, random_state=2)
    template = solution.make_pipeline(n_iters=20)
    solution.k_fold_cross_validation(template, X, y, k=4)
    assert template.named_steps["scaler"].mean_ is None
    assert template.named_steps["imputer"].fill_values_ is None


def test_reuse_leaks_state_between_folds(solution) -> None:
    X, y = solution.make_data(n_samples=100, random_state=4)
    fresh = solution.fold_scaler_means(X, y, k=5, copy_per_fold=True)
    reused = solution.fold_scaler_means(X, y, k=5, copy_per_fold=False)
    for row in fresh:
        np.testing.assert_allclose(row["learned_mean"], row["train_mean"], atol=1e-10)
        assert row["n_seen"] == 80
    assert [r["n_seen"] for r in reused] == [80, 160, 240, 320, 400]
    gaps = [np.abs(r["learned_mean"] - r["train_mean"]).max() for r in reused[1:]]
    assert min(gaps) > 1e-3


def test_incremental_scaler_matches_batch_statistics(solution) -> None:
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(30, 3)), rng.normal(loc=2.0, size=(50, 3))
    sc = solution.IncrementalScaler().fit(A).fit(B)
    both = np.vstack([A, B])
    np.testing.assert_allclose(sc.mean_, both.mean(axis=0))
    np.testing.assert_allclose(sc.scale_, both.std(axis=0))
    np.testing.assert_allclose(sc.transform(A), (A - both.mean(axis=0)) / both.std(axis=0))
    assert copy.deepcopy(solution.IncrementalScaler()).n_seen_ == 0


def test_starter_is_importable(starter) -> None:
    assert starter.__doc__
    assert hasattr(starter, "k_fold_cross_validation")


@pytest.mark.slow
def test_main_runs_end_to_end(solution) -> None:
    solution.main()
