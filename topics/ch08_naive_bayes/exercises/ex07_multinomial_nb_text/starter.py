"""Starter for Chapter 8, Exercise 7: Multinomial and Bernoulli Naive Bayes (Hard).

Compute smoothed word probabilities by hand, then train MultinomialNB on word counts and
BernoulliNB on word presence, and compare them. The four small documents are provided.

Run from the repository root:
    python topics/ch08_naive_bayes/exercises/ex07_multinomial_nb_text/starter.py
"""

from __future__ import annotations

import numpy as np

from ml_from_scratch import MultinomialNB

WORDS = ("game", "team", "vote", "law")
SMALL_X = np.array([[2, 1, 0, 0], [1, 1, 0, 0], [0, 0, 2, 1], [0, 1, 1, 1]])
SMALL_Y = np.array([0, 0, 1, 1])  # 0 = sports, 1 = politics


def multinomial_log_prob(X: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Smoothed ``log P(word | class)`` computed by hand, one row per class."""
    # TODO: sum the counts of each class, add alpha to every count, and divide by the
    #       class total plus alpha times the vocabulary size.
    raise NotImplementedError("TODO: implement multinomial_log_prob")


def make_documents(n_docs: int = 600, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Word counts of random documents and their topics."""
    # TODO: give every topic its own word distribution and draw the counts of a document
    #       with rng.multinomial(length, probabilities).
    raise NotImplementedError("TODO: implement make_documents")


def main() -> None:
    model = MultinomialNB(alpha=1.0).fit(SMALL_X, SMALL_Y)
    print(f"Words: {WORDS}")
    print(f"P(word | class) from the model:\n{np.exp(model.feature_log_prob_).round(3)}")
    try:
        print(f"By hand:\n{np.exp(multinomial_log_prob(SMALL_X, SMALL_Y)).round(3)}")
        X, y = make_documents()
        print(f"{len(X)} documents, topics {np.bincount(y)}")
        # TODO: compare MultinomialNB and BernoulliNB on a test split for alpha in
        #       (0.01, 0.1, 1, 10, 100), and print the most telling words of each topic.
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
