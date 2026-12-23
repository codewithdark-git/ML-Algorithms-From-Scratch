"""Tests for Chapter 8, Exercise 7: Multinomial and Bernoulli Naive Bayes."""

import numpy as np
import pytest
from sklearn.naive_bayes import BernoulliNB as SklearnBernoulliNB
from sklearn.naive_bayes import MultinomialNB as SklearnMultinomialNB

from ml_from_scratch import BernoulliNB, MultinomialNB


@pytest.fixture(scope="module")
def result(solution):
    return solution.main()


def test_documents(solution) -> None:
    X, y = solution.make_documents(n_docs=2000, seed=1)
    assert X.shape == (2000, len(solution.VOCABULARY))
    assert X.sum(axis=1).min() >= 1  # no empty document
    observed = X[y == 0].sum(axis=0) / X[y == 0].sum()
    np.testing.assert_allclose(observed, solution.word_distributions()[0], atol=0.01)


def test_log_prob_by_hand(solution) -> None:
    X = np.array([[2, 0], [1, 1]])
    # Class 0: counts (2, 0) become (3, 1) of 4. Class 1: (1, 1) become (2, 2) of 4.
    expected = np.log([[3 / 4, 1 / 4], [1 / 2, 1 / 2]])
    np.testing.assert_allclose(solution.multinomial_log_prob(X, np.array([0, 1])), expected)


@pytest.mark.parametrize("alpha", [0.1, 1.0, 10.0])
def test_agrees_with_the_package_and_sklearn(solution, alpha) -> None:
    X, y = solution.make_documents(n_docs=200)
    model = MultinomialNB(alpha=alpha).fit(X, y)
    np.testing.assert_allclose(
        solution.multinomial_log_prob(X, y, alpha), model.feature_log_prob_
    )
    for ours, reference in (
        (model, SklearnMultinomialNB(alpha=alpha)),
        (BernoulliNB(alpha=alpha).fit(X, y), SklearnBernoulliNB(alpha=alpha)),
    ):
        np.testing.assert_allclose(ours.predict_proba(X), reference.fit(X, y).predict_proba(X))


def test_word_missing_from_a_class(solution) -> None:
    """Edge case: without smoothing, an unseen word has probability 0."""
    X, y = np.array([[3, 0], [1, 2]]), np.array([0, 1])
    with np.errstate(divide="ignore"):
        assert solution.multinomial_log_prob(X, y, alpha=0.0)[0, 1] == -np.inf
    assert np.isfinite(solution.multinomial_log_prob(X, y, alpha=0.01)).all()


def test_top_words_are_the_topic_words(solution, result) -> None:
    for topic, words in zip(solution.TOPICS, solution.TOPIC_WORDS):
        assert set(result["top_words"][topic]) == set(words)


def test_accuracy(result) -> None:
    a = result["accuracy"][1.0]
    assert a["multinomial"] > 0.75
    assert a["bernoulli"] > 0.65


def test_counts_beat_presence_on_average(solution) -> None:
    gaps = []
    for seed in range(5):
        X, y = solution.make_documents(n_docs=2400, seed=seed)
        train, test = slice(0, 400), slice(400, None)
        multinomial = MultinomialNB().fit(X[train], y[train]).score(X[test], y[test])
        gaps.append(multinomial - BernoulliNB().fit(X[train], y[train]).score(X[test], y[test]))
    assert np.mean(gaps) > 0.01


def test_starter_runs_to_its_first_todo(starter, capsys) -> None:
    starter.main()
    assert "TODO" in capsys.readouterr().out
