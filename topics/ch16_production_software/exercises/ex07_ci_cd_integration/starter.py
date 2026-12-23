"""Starter for Chapter 16, Exercise 7: CI/CD Integration (repository extra).

Write a check script for the heart disease pipeline. Its stages run in order, and the
first failure stops the run. The training stage and the pipeline are provided. Fill in the
TODOs, then run::

    python scripts/run_exercise.py --chapter 16 --exercise 7 --variant starter
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from ml_from_scratch import (
    LogisticRegression,
    Pipeline,
    SimpleImputer,
    StandardScaler,
    load_heart_disease,
    train_test_split,
)

OUTPUT_DIR = Path("build") / "ch16_ex07"
MIN_CV_ACCURACY = 0.75

Context = dict[str, Any]  # what earlier stages leave for later ones
Stage = tuple[str, Callable[[Context], str]]  # name, function that returns a message or raises


@dataclass(frozen=True)
class StageResult:
    name: str
    passed: bool
    message: str


def run_stages(stages: Sequence[Stage], context: Context) -> list[StageResult]:
    """Run the stages in order and stop at the first failure (any exception)."""
    # TODO 1: call each stage in a try block, collect StageResults, break after a failure.
    raise NotImplementedError("TODO: implement run_stages")


def make_pipeline() -> Pipeline:
    """The Chapter 15 pipeline. Provided."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(learning_rate=0.1, n_iters=2000, penalty=None)),
        ]
    )


def train(context: Context) -> str:
    """Unique patients, 1 = disease, the chapter's split. Provided."""
    X, y = load_heart_disease()
    _, first = np.unique(np.column_stack([X, y]), axis=0, return_index=True)
    keep = np.sort(first)
    X_train, X_test, y_train, _ = train_test_split(X[keep], y[keep], test_size=0.2, random_state=42)
    context.update(X_train=X_train, y_train=y_train, X_test=X_test)
    context["model"] = make_pipeline().fit(X_train, y_train)
    return f"fitted on {len(y_train)} patients"


def quality(context: Context) -> str:
    # TODO 2: cross-validate on the training rows; raise if the mean is below MIN_CV_ACCURACY.
    raise NotImplementedError("TODO: implement quality")


def save_and_load(context: Context) -> str:
    # TODO 3: ModelSerializer.save and .load; raise if the probabilities differ.
    raise NotImplementedError("TODO: implement save_and_load")


def unusual_inputs(context: Context) -> str:
    # TODO 4: one patient, a missing value, extreme values; a missing column must be refused.
    raise NotImplementedError("TODO: implement unusual_inputs")


# TODO 5: add a stage that runs ruff and one that runs pytest (subprocess.run) at the front.
STAGES: tuple[Stage, ...] = (
    ("train", train),
    ("quality", quality),
    ("save_and_load", save_and_load),
    ("unusual_inputs", unusual_inputs),
)
# TODO 6: write a GitHub Actions file that installs the package and runs this script.


def main() -> None:
    print("Chapter 16, Exercise 7 (starter): CI/CD integration")
    try:
        for result in run_stages(STAGES, {}):
            print(f"{result.name:<15} {'passed' if result.passed else 'FAILED'}  {result.message}")
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
