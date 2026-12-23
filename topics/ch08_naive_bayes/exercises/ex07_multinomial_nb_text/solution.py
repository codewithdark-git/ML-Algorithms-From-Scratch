"""Solution for Chapter 8, Exercise 7: Multinomial and Bernoulli Naive Bayes (Hard).

Train the two Naive Bayes variants for text on word counts. The documents are synthetic:
each one is a bag of words drawn from the word distribution of its topic. ``MultinomialNB``
uses how often each word occurs, ``BernoulliNB`` only whether it occurs.

``multinomial_log_prob`` computes the smoothed word probabilities by hand,
``log[(count of word j in class c + alpha) / (words in class c + alpha * vocabulary)]``,
and the tests compare it with ``MultinomialNB.feature_log_prob_``.

Run from the repository root:
    python topics/ch08_naive_bayes/exercises/ex07_multinomial_nb_text/solution.py
"""

from __future__ import annotations

import numpy as np

from ml_from_scratch import BernoulliNB, MultinomialNB, train_test_split

TOPICS = ("sports", "politics", "technology")
TOPIC_WORDS = (
    ("game", "team", "coach", "season", "goal"),
    ("vote", "law", "party", "election", "senate"),
    ("software", "chip", "data", "app", "network"),
)
COMMON_WORDS = ("the", "and", "new", "year", "people", "plan", "report", "week", "time", "city")
VOCABULARY = tuple(word for words in TOPIC_WORDS for word in words) + COMMON_WORDS
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)


def word_distributions() -> np.ndarray:
    """P(word | topic), one row per topic: words of the own topic are 4 times as likely
    as words of another topic, and common words 6 times."""
    weights = np.ones((len(TOPICS), len(VOCABULARY)))
    for k, words in enumerate(TOPIC_WORDS):
        weights[k, [VOCABULARY.index(word) for word in words]] = 4.0
    weights[:, [VOCABULARY.index(word) for word in COMMON_WORDS]] = 6.0
    return weights / weights.sum(axis=1, keepdims=True)


def make_documents(
    n_docs: int = 600, mean_length: float = 25, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Word counts, shape (n_docs, vocabulary), and the topic of every document."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, len(TOPICS), n_docs)
    lengths = 1 + rng.poisson(mean_length - 1, n_docs)
    probabilities = word_distributions()
    X = np.array([rng.multinomial(n, probabilities[k]) for n, k in zip(lengths, y)])
    return X, y


def multinomial_log_prob(X: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Smoothed ``log P(word | class)`` computed by hand, one row per class."""
    counts = np.array([X[y == c].sum(axis=0) for c in np.unique(y)], dtype=float)
    return np.log((counts + alpha) / (counts.sum(axis=1, keepdims=True) + alpha * X.shape[1]))


def top_words(model: MultinomialNB, k: int, n_words: int = 5) -> list[str]:
    """Words whose log probability in class ``k`` most exceeds the mean of the others."""
    others = np.delete(model.feature_log_prob_, k, axis=0).mean(axis=0)
    order = np.argsort(others - model.feature_log_prob_[k])
    return [VOCABULARY[i] for i in order[:n_words]]


def main() -> dict:
    X, y = make_documents()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    print(f"{len(X)} documents, {len(VOCABULARY)} words, {X.sum(axis=1).mean():.1f} words each")
    model = MultinomialNB(alpha=1.0).fit(X_train, y_train)
    words = {topic: top_words(model, k) for k, topic in enumerate(TOPICS)}
    print("\nMost telling words (MultinomialNB):")
    for topic, best in words.items():
        print(f"  {topic:<10} {', '.join(best)}")

    accuracy = {}
    print("\n  alpha | MultinomialNB (counts) | BernoulliNB (present or not)")
    for alpha in ALPHAS:
        accuracy[alpha] = {
            "multinomial": MultinomialNB(alpha=alpha).fit(X_train, y_train).score(X_test, y_test),
            "bernoulli": BernoulliNB(alpha=alpha).fit(X_train, y_train).score(X_test, y_test),
        }
        a = accuracy[alpha]
        print(f"{alpha:>7g} | {a['multinomial']:>22.4f} | {a['bernoulli']:>28.4f}")
    print(f"\nTest accuracy on {len(y_test)} documents; guessing would give about 0.33.")
    print("The counts say more than presence alone: in a document of 25 words a topic word")
    print("often occurs two or three times. Smoothing hardly matters here, because every word")
    print("occurs in every topic of the training set. It is needed when a word is missing from")
    print("one: without it, that word alone would rule the topic out.")
    return {"accuracy": accuracy, "top_words": words}


if __name__ == "__main__":
    main()
