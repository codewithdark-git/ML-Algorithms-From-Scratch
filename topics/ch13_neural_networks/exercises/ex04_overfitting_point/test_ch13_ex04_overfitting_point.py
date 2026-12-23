"""Tests for Chapter 13, Exercise 4: Overfitting Point."""

import sys

import numpy as np
import pytest


@pytest.fixture(scope="module")
def result(solution):
    return solution.run_experiment()


def test_three_parts_share_no_patient(solution) -> None:
    parts = solution.load_three_way_split()
    assert {name: len(y) for name, (_, y) in parts.items()} == {"train": 192, "val": 49, "test": 61}
    rows = [tuple(row) for X, _ in parts.values() for row in X]
    assert len(set(rows)) == 302
    np.testing.assert_allclose(parts["train"][0].mean(axis=0), 0.0, atol=1e-10)
    # The test rows are the ones the chapter uses.
    chapter_split = sys.modules[solution.NeuralNetwork.__module__].load_heart_split()
    np.testing.assert_array_equal(parts["test"][1], chapter_split[3])


def test_training_improves_after_the_peak_while_validation_does_not(result) -> None:
    history, peak = result["history"], result["peak_epoch"]
    assert 50 < peak < 1000  # observed: 276
    assert history["train_acc"][-1] == 1.0 > history["train_acc"][peak - 1]
    assert history["val_acc"][-1] < history["val_acc"][peak - 1] == history["val_acc"].max()
    assert history["train_loss"][-1] < history["train_loss"][peak - 1]
    assert history["val_loss"][-1] > 2 * history["val_loss"].min()
    lowest = result["lowest_val_loss_epoch"]  # counted from 1, like the peak
    assert history["val_loss"][lowest - 1] == history["val_loss"].min()


def test_reported_network_is_the_one_from_the_peak_epoch(solution, result) -> None:
    parts, peak = result["parts"], result["peak_epoch"]
    again = solution.NeuralNetwork(
        solution.LAYER_SIZES, learning_rate=0.1, epochs=peak, random_state=42
    )
    again.fit(*parts["train"])
    for ours, retrained in zip(result["net"].weights, again.weights):
        np.testing.assert_allclose(ours, retrained)
    assert result["test_acc"] == again.score(*parts["test"])
    assert result["test_acc"] > 0.7


def test_peak_is_the_first_epoch_of_a_tie(solution) -> None:
    assert solution.find_peak_epoch(np.array([0.5, 0.8, 0.7, 0.8])) == 2
    assert solution.find_peak_epoch(np.array([0.6])) == 1


def test_plot_is_written(solution, result, tmp_path) -> None:
    path = solution.plot_history(result["history"], result["peak_epoch"], tmp_path / "curves.png")
    assert path.stat().st_size > 0


def test_starter_stops_at_its_first_todo(starter, capsys) -> None:
    starter.main()
    assert "TODO 1" in capsys.readouterr().out


@pytest.mark.slow
def test_main_runs_end_to_end(solution, capsys) -> None:
    solution.main()
    assert "Test accuracy at epoch" in capsys.readouterr().out
