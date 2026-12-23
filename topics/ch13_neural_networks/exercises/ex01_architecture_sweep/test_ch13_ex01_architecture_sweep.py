"""Tests for Chapter 13, Exercise 1: Architecture Sweep."""

import numpy as np
import pytest

TINY, CHAPTER, LARGE = (13, 4, 1), (13, 16, 8, 1), (13, 64, 32, 16, 1)


@pytest.fixture(scope="module")
def results(solution):
    return solution.sweep()


def test_split_has_no_patient_in_both_parts(solution) -> None:
    X_train, X_test, y_train, y_test = solution.load_heart_split()
    assert (len(X_train), len(X_test)) == (241, 61)
    assert y_train.sum() + y_test.sum() == 138  # 1 = disease, among 302 different patients
    assert {tuple(row) for row in X_train}.isdisjoint(tuple(row) for row in X_test)
    np.testing.assert_allclose(X_train.mean(axis=0), 0.0, atol=1e-10)
    np.testing.assert_allclose(X_train.std(axis=0), 1.0)


def test_chapter_network_reproduces_the_accuracy_printed_in_the_book(results) -> None:
    # Chapter 13 prints 1.000 and 0.787 (48 of 61) for [13, 16, 8, 1] on the unique rows.
    assert results[CHAPTER]["train_acc"] == 1.0
    assert results[CHAPTER]["test_acc"] == pytest.approx(48 / 61, abs=1.5 / 61)


def test_gap_grows_from_the_tiny_to_the_larger_networks(results) -> None:
    assert results[TINY]["train_acc"] < 0.95
    assert results[LARGE]["train_acc"] == 1.0
    for sizes in (CHAPTER, LARGE):
        assert results[sizes]["gap"] > results[TINY]["gap"] + 0.05
    assert results[LARGE]["losses"][-1] < results[CHAPTER]["losses"][-1] < results[TINY]["losses"][-1]


def test_gap_is_train_minus_test_and_losses_cover_every_epoch(solution) -> None:
    r = solution.train_architecture(TINY, solution.load_heart_split(), epochs=30)
    assert r["gap"] == r["train_acc"] - r["test_acc"]
    assert len(r["losses"]) == 30
    assert r["losses"][-1] < r["losses"][0]


def test_count_parameters_matches_the_network(solution) -> None:
    for sizes in (TINY, CHAPTER, LARGE):
        net = solution.NeuralNetwork(sizes, random_state=0)
        assert solution.count_parameters(sizes) == sum(p.size for p in net.weights + net.biases)
    assert solution.count_parameters(CHAPTER) == 369


def test_plot_is_written(solution, tmp_path) -> None:
    path = solution.plot_losses({TINY: {"losses": [0.7, 0.5]}}, tmp_path / "new" / "loss.png")
    assert path.stat().st_size > 0


def test_starter_stops_at_its_first_todo(starter, capsys) -> None:
    starter.main()
    assert "TODO 1" in capsys.readouterr().out


@pytest.mark.slow
def test_mean_gap_over_five_splits(solution) -> None:
    gaps = solution.main()["means"]["gap"]
    assert gaps[TINY] < 0.15 < 0.2 < gaps[CHAPTER] and gaps[LARGE] > 0.2
