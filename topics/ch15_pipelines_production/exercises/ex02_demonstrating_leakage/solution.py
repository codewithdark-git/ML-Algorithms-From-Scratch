"""Solution for Chapter 15, Exercise 2: Demonstrating Leakage.

Fit the ``StandardScaler`` on the full dataset before splitting it (the bug), and
compare the test accuracy with the correct order: split first, then fit the scaler
on the training rows only. The model is the chapter's RBF ``KernelSVM`` on the 302
unique heart disease patients, over 20 splits.

Section "How Much Does a Leak Cost?" found no change at all for logistic regression
without a penalty, because its weights can cancel a slightly different scale. An RBF
kernel has no weight per feature: a different scale changes every distance, so a few
borderline patients can switch side. Which way they switch is luck, because the scaler
never looks at the labels.

Run from the repository root (40 SVM fits, about half a minute)::

    python topics/ch15_pipelines_production/exercises/ex02_demonstrating_leakage/solution.py
"""

from __future__ import annotations

import numpy as np
from ml_from_scratch import (
    KernelSVM,
    Pipeline,
    StandardScaler,
    load_heart_disease,
    train_test_split,
)


def load_heart_unique() -> tuple[np.ndarray, np.ndarray]:
    """The 302 different patients, in file order, with 1 = disease."""
    X, y = load_heart_disease()
    _, first = np.unique(np.column_stack([X, y]), axis=0, return_index=True)
    keep = np.sort(first)
    return X[keep], y[keep]


def make_model() -> KernelSVM:
    """The SVM named in the exercise."""
    return KernelSVM(kernel="rbf", C=1.0, gamma=0.1, random_state=42)


def correct_accuracy(
    X: np.ndarray, y: np.ndarray, seed: int, test_size: float = 0.2
) -> tuple[float, StandardScaler]:
    """Split first; the pipeline fits the scaler on the training rows only."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed
    )
    pipe = Pipeline([("scaler", StandardScaler()), ("model", make_model())])
    pipe.fit(X_train, y_train)
    return float(pipe.score(X_test, y_test)), pipe.named_steps["scaler"]


def leaky_accuracy(
    X: np.ndarray, y: np.ndarray, seed: int, test_size: float = 0.2
) -> tuple[float, StandardScaler]:
    """THE BUG: fit the scaler on all rows, then split the scaled data."""
    scaler = StandardScaler().fit(X)  # sees the future test rows
    # Same seed and test_size, so the same patients are in the test set as above.
    X_train, X_test, y_train, y_test = train_test_split(
        scaler.transform(X), y, test_size=test_size, random_state=seed
    )
    model = make_model().fit(X_train, y_train)
    return float(model.score(X_test, y_test)), scaler


def compare_over_splits(X: np.ndarray, y: np.ndarray, n_splits: int = 20) -> dict[str, np.ndarray]:
    """Correct and leaky test accuracy on splits with seeds 0, 1, ..., n_splits - 1."""
    correct = np.array([correct_accuracy(X, y, seed)[0] for seed in range(n_splits)])
    leaky = np.array([leaky_accuracy(X, y, seed)[0] for seed in range(n_splits)])
    return {"correct": correct, "leaky": leaky, "difference": leaky - correct}


def main() -> None:
    print("Chapter 15, Exercise 2: demonstrating leakage with an RBF SVM")
    X, y = load_heart_unique()
    print(f"{len(y)} unique patients, {y.sum()} with disease")

    _, scaler_ok = correct_accuracy(X, y, seed=0)
    _, scaler_leak = leaky_accuracy(X, y, seed=0)
    shift = np.abs(scaler_leak.mean_ - scaler_ok.mean_) / scaler_ok.scale_
    print(f"Seed 0: the leak moves a feature mean by at most {shift.max():.3f} standard deviations")

    res = compare_over_splits(X, y)
    diff = res["difference"]
    n_test = int(0.2 * len(y))
    print(f"\nOver {len(diff)} splits ({n_test} test patients each):")
    print(f"  Scaler fitted after the split:  {res['correct'].mean():.4f}")
    print(f"  Scaler fitted before the split: {res['leaky'].mean():.4f}")
    print(f"  Average difference:             {diff.mean():+.4f}")
    print(
        f"  Leaked version higher in {np.sum(diff > 0)} splits, "
        f"lower in {np.sum(diff < 0)}, equal in {np.sum(diff == 0)}"
    )
    print(f"  Largest change in one split: {np.rint(np.abs(diff).max() * n_test):.0f} patient(s)")
    print(
        "\nThe average moves by much less than one test patient per split, and the leaked\n"
        "version is not always the higher one. The scaler learns only a mean and a standard\n"
        "deviation, and it never sees the labels, so it cannot smuggle in the answers. Keep\n"
        "the rule anyway: a step that does look at the labels, such as the feature selection\n"
        "in the chapter, can leak a great deal, and its code looks just as harmless."
    )


if __name__ == "__main__":
    main()
