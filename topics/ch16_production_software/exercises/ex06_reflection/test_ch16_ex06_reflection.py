"""Tests for Chapter 16, Exercise 6: What Mattered Most.

A reflection has no correct answer. These tests check the form of the sample note and that
its claims are true.
"""

import numpy as np
import pytest


def test_note_fits_on_a_page_and_backs_every_claim(solution) -> None:
    assert 2 <= len(solution.NOTES) <= 4
    assert 150 < solution.word_count(solution.NOTES) <= 500
    for note in solution.NOTES:
        assert note.algorithm and note.lesson and callable(note.evidence)


def test_learning_rate_limit_is_sharp(solution) -> None:
    assert solution.learning_rate_limit(0.98) < 0.01
    assert solution.learning_rate_limit(1.02) > 100


def test_wrong_gradient_still_lowers_the_loss(solution) -> None:
    good_error, _, good_last = solution.backprop_check(forget_tanh=False)
    bug_error, bug_first, bug_last = solution.backprop_check(forget_tanh=True)
    assert good_error < 1e-6
    assert bug_error > 0.1
    assert good_last < bug_last < bug_first


def test_direct_e_step_fails_only_with_many_features(solution) -> None:
    np.testing.assert_allclose(
        solution.responsibilities(2, False), solution.responsibilities(2, True)
    )
    assert np.isnan(solution.responsibilities(1000, False)).all()
    logs = solution.responsibilities(1000, True)
    # log ratio = 1000 * (0.05^2 - 0.01^2) / 2 = 1.2
    assert logs[0] == pytest.approx(1 / (1 + np.exp(-1.2)))


def test_leaky_selection_scores_well_on_noise(solution) -> None:
    assert solution.noise_accuracy(True, n_splits=5) > 0.7
    assert solution.noise_accuracy(False, n_splits=5) < 0.65


def test_starter_review(starter) -> None:
    assert len(starter.review(starter.NOTES)) == 4
    entry = {"algorithm": "K-Means", "what I learned from writing it": "Empty clusters happen."}
    assert starter.review([entry, entry]) == []
    assert "two or three" in starter.review([entry])[0]
    long_entry = {**entry, "what I learned from writing it": "word " * 700}
    assert "more than one page" in starter.review([entry, long_entry])[0]


@pytest.mark.slow
def test_main_runs_end_to_end(solution, capsys) -> None:
    solution.main()
    assert capsys.readouterr().out.count("Evidence:") == len(solution.NOTES)
