"""Tests for Chapter 13, Exercise 6: Mini-Batch Training."""

import numpy as np
import pytest


@pytest.fixture(scope="module")
def results(solution):
    return solution.compare_batch_sizes(batch_sizes=(None, 32), epochs=150)


def test_every_row_is_used_once_per_epoch(solution) -> None:
    batches = list(solution.minibatches(10, 4, np.random.default_rng(0)))
    assert [len(batch) for batch in batches] == [4, 4, 2]  # the last batch is smaller
    assert sorted(np.concatenate(batches)) == list(range(10))


def test_each_epoch_gets_a_new_order(solution) -> None:
    rng = np.random.default_rng(0)
    first, second = (np.concatenate(list(solution.minibatches(50, 8, rng))) for _ in range(2))
    assert not np.array_equal(first, second)


@pytest.mark.parametrize("batch_size", [0, -1])
def test_batch_size_below_one_is_rejected(solution, batch_size) -> None:
    with pytest.raises(ValueError, match="batch_size"):
        next(solution.minibatches(10, batch_size, np.random.default_rng(0)))


def test_full_batch_equals_the_chapter_network(solution) -> None:
    X_train, _, y_train, _ = solution.load_heart_split()
    settings = {"learning_rate": 0.1, "epochs": 40, "random_state": 42}
    chapter = solution.NeuralNetwork(solution.LAYER_SIZES, **settings)
    expected = chapter.fit(X_train, y_train)
    for batch_size in (None, len(X_train), 10_000):  # larger than the data is one full batch
        net = solution.MiniBatchNetwork(solution.LAYER_SIZES, batch_size, **settings)
        np.testing.assert_allclose(net.fit(X_train, y_train)[:-1], expected)
        assert net.n_updates == 40
        assert len(net.seconds) == 41 and np.all(np.diff(net.seconds) >= 0)


def test_minibatches_reach_a_lower_loss_in_the_same_epochs(results) -> None:
    full, mini = results["full"], results["32"]
    assert full["n_updates"] == 150
    assert mini["n_updates"] == 150 * 8  # ceil(241 / 32) = 8
    # Observed at epoch 150: 0.32 for the full batch and 0.05 for batches of 32.
    assert mini["losses"][-1] < 0.5 * full["losses"][-1]
    assert mini["epochs_to_target"] is not None and full["epochs_to_target"] is None


def test_final_accuracy_is_similar(results) -> None:
    for r in results.values():
        assert r["test_acc"] > 0.7  # always predicting "healthy" scores 0.54


def test_starter_stops_at_its_first_todo(starter, capsys) -> None:
    starter.main()
    assert "TODO 1" in capsys.readouterr().out


@pytest.mark.slow
def test_main_writes_the_figure(solution, tmp_path) -> None:
    solution.main()
    assert (tmp_path / solution.FIGURE).stat().st_size > 0
