"""Solution for Chapter 16, Exercise 6: What Mattered Most (reflection).

There is no correct answer. This file holds one sample note, so you can see how specific to
be: each entry names something that goes wrong or surprises you when you write the code,
and that a library call would have hidden. Each entry also has a small experiment behind
it. A sentence such as "a wrong gradient can still train" is worth more when you can run
the four lines that show it.

The exercise asks for two or three algorithms. The sample covers three, plus the data
leakage of Chapter 15, which is not an algorithm.

Run from the repository root::

    python topics/ch16_production_software/exercises/ex06_reflection/solution.py
"""

from __future__ import annotations

import textwrap
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from ml_from_scratch import LogisticRegression, train_test_split


@dataclass(frozen=True)
class Note:
    """One entry: the algorithm, what writing it teaches, and an experiment that shows it."""

    algorithm: str
    lesson: str
    evidence: Callable[[], str]


def learning_rate_limit(factor: float, n_iters: int = 200) -> float:
    """Final cost of gradient descent on ||Xw - y||^2 / (2n), relative to the start.

    ``factor`` is the learning rate as a multiple of the limit 2 / (largest eigenvalue of
    X^T X / n). Below 1 the cost falls, above 1 it grows.
    """
    rng = np.random.default_rng(0)
    X = rng.standard_normal((100, 3)) * np.array([1.0, 2.0, 5.0])
    y = X @ np.array([1.0, -1.0, 0.5])
    learning_rate = factor * 2 / np.linalg.eigvalsh(X.T @ X / 100).max()
    w = np.zeros(3)
    start = np.mean((X @ w - y) ** 2)
    for _ in range(n_iters):
        w -= learning_rate * X.T @ (X @ w - y) / 100
    return float(np.mean((X @ w - y) ** 2) / start)


def gradient_descent_evidence() -> str:
    below, above = learning_rate_limit(0.98), learning_rate_limit(1.02)
    return (
        f"With a learning rate 2% below the limit, 200 steps multiply the cost by {below:.1e}. "
        f"At 2% above it, they multiply it by {above:.1e}."
    )


def _network_gradients(
    W1: np.ndarray, w2: np.ndarray, X: np.ndarray, y: np.ndarray, forget_tanh: bool
) -> tuple[float, np.ndarray, np.ndarray]:
    """Cross-entropy and gradients of a tanh -> sigmoid network. The bug drops tanh'."""
    hidden = np.tanh(X @ W1)
    p = 1 / (1 + np.exp(-(hidden @ w2)))
    loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    error = (p - y) / len(y)
    back = np.outer(error, w2)
    if not forget_tanh:
        back *= 1 - hidden**2
    return float(loss), X.T @ back, hidden.T @ error


def backprop_check(forget_tanh: bool) -> tuple[float, float, float]:
    """(relative gradient error against finite differences, first loss, loss after training)."""
    rng = np.random.default_rng(1)
    X = rng.standard_normal((200, 2))
    y = (X[:, 1] > 2 * np.sin(2 * X[:, 0])).astype(float)  # a wavy boundary
    W1, w2 = rng.standard_normal((2, 6)), rng.standard_normal(6)

    first, grad, _ = _network_gradients(W1, w2, X, y, forget_tanh)
    numeric, h = np.zeros_like(W1), 1e-6
    for index in np.ndindex(*W1.shape):
        step = np.zeros_like(W1)
        step[index] = h
        up = _network_gradients(W1 + step, w2, X, y, forget_tanh)[0]
        down = _network_gradients(W1 - step, w2, X, y, forget_tanh)[0]
        numeric[index] = (up - down) / (2 * h)
    relative_error = np.linalg.norm(grad - numeric) / np.linalg.norm(numeric)

    for _ in range(1000):
        _, g1, g2 = _network_gradients(W1, w2, X, y, forget_tanh)
        W1, w2 = W1 - 0.5 * g1, w2 - 0.5 * g2
    last = _network_gradients(W1, w2, X, y, forget_tanh)[0]
    return float(relative_error), first, last


def backprop_evidence() -> str:
    bug_error, bug_first, bug_last = backprop_check(forget_tanh=True)
    good_error, _, good_last = backprop_check(forget_tanh=False)
    return (
        f"Without the tanh derivative the loss still falls from {bug_first:.2f} to {bug_last:.2f} "
        f"(correct code: {good_last:.2f}). The gradient check shows the bug at once: its relative "
        f"error is {bug_error:.2f}, against {good_error:.0e} for the correct code."
    )


def responsibilities(n_features: int, use_logs: bool) -> np.ndarray:
    """E-step for one point and two equally likely unit Gaussians."""
    x = np.zeros(n_features)
    centers = np.array([np.full(n_features, 0.01), np.full(n_features, 0.05)])
    log_density = -0.5 * (n_features * np.log(2 * np.pi) + ((x - centers) ** 2).sum(axis=1))
    if use_logs:
        log_density -= log_density.max()  # the log-sum-exp trick
    density = np.exp(log_density)
    with np.errstate(invalid="ignore"):
        return density / density.sum()


def em_evidence() -> str:
    small, raw, logs = (
        responsibilities(2, False), responsibilities(1000, False), responsibilities(1000, True),
    )  # fmt: skip
    return (
        f"With 2 features the direct formula gives {small.round(3)}. With 1000 features both "
        f"densities round to 0 and it gives {raw}. With logarithms it gives {logs.round(3)}."
    )


def noise_accuracy(select_before_split: bool, n_splits: int = 10) -> float:
    """Mean test accuracy on random labels, after keeping 20 of 2000 random columns."""
    rng = np.random.default_rng(0)
    X, y = rng.standard_normal((100, 2000)), rng.integers(0, 2, 100)

    def top_columns(X: np.ndarray, y: np.ndarray) -> np.ndarray:
        gap = X[y == 1].mean(axis=0) - X[y == 0].mean(axis=0)
        return np.argsort(-np.abs(gap))[:20]

    scores = []
    for seed in range(n_splits):
        X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=seed)
        cols = top_columns(X, y) if select_before_split else top_columns(X_train, y_train)
        model = LogisticRegression(learning_rate=0.1, n_iters=500, penalty=None)
        scores.append(model.fit(X_train[:, cols], y_train).score(X_test[:, cols], y_test))
    return float(np.mean(scores))


def leakage_evidence() -> str:
    return (
        f"On labels drawn at random, choosing the columns before the split gives a test accuracy "
        f"of {noise_accuracy(True):.2f}. Choosing them after the split gives "
        f"{noise_accuracy(False):.2f}, about what a coin flip gives."
    )


NOTES = (
    Note(
        "Gradient descent (Chapter 3)",
        "The learning rate has a sharp limit, and the data set it. Just below the limit the cost "
        "falls; just above it the cost explodes. A library picks the step for you, so you never "
        "see the limit. When you write the loop yourself, one unscaled feature is enough to "
        "find it, and you understand why the book scales the features so often.",
        gradient_descent_evidence,
    ),
    Note(
        "Backpropagation (Chapter 13)",
        "A wrong gradient does not have to crash or even stop the training. Forget the derivative "
        "of one activation and the loss still goes down, only not to the right place. A falling "
        "loss is therefore no proof that the code is correct. Comparing the gradient with finite "
        "differences is.",
        backprop_evidence,
    ),
    Note(
        "EM for Gaussian mixtures (Chapter 12)",
        "The formula on paper and the formula in the code are not the same thing. The E-step "
        "divides one density by a sum of densities, and with many features each of them is too "
        "small for a floating-point number. The mathematics is right and the program returns nan. "
        "Working with logarithms repairs it.",
        em_evidence,
    ),
    Note(
        "Data leakage (Chapter 15)",
        "The most expensive mistake is not in any algorithm but in the order of two lines. "
        "Nothing warns you: the code runs, and the score looks better than the correct one.",
        leakage_evidence,
    ),
)


def word_count(notes: tuple[Note, ...]) -> int:
    """Length of the note without the evidence; one page is about 500 words."""
    return sum(len(f"{note.algorithm} {note.lesson}".split()) for note in notes)


def main() -> None:
    print("Chapter 16, Exercise 6: what mattered most (a sample note)")
    for note in NOTES:
        print(f"\n{note.algorithm}")
        print(textwrap.fill(note.lesson, width=88, initial_indent="  ", subsequent_indent="  "))
        evidence = "Evidence: " + note.evidence()
        print(textwrap.fill(evidence, width=88, initial_indent="  ", subsequent_indent="    "))
    print(f"\n{word_count(NOTES)} words without the evidence. Now write your own in starter.py.")


if __name__ == "__main__":
    main()
