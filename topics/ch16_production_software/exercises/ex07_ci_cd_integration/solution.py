"""Solution for Chapter 16, Exercise 7: CI/CD Integration (repository extra).

Continuous integration (CI) runs the same checks after every change, so a mistake is found
before it reaches users. This script is such a check list for the heart disease pipeline.
The stages run in order and the first failure stops the run:

1. style:           ruff on this file
2. tests:           the package's own pipeline tests, with pytest
3. train:           fit the Chapter 15 pipeline on the training rows
4. quality:         cross-validation accuracy must be at least 0.75
5. save_and_load:   the loaded model must give identical probabilities
6. unusual_inputs:  one patient, a missing value, extreme values, a missing column

The script ends with exit code 1 if a stage fails. A CI service looks at that code to
decide between a green and a red mark. ``write_workflow`` also writes a GitHub Actions
file, which makes GitHub run the checks on every push and pull request.

Run from the repository root (writes to ``build/ch16_ex07/``)::

    python topics/ch16_production_software/exercises/ex07_ci_cd_integration/solution.py
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from ml_from_scratch import (
    LogisticRegression,
    ModelSerializer,
    Pipeline,
    SimpleImputer,
    StandardScaler,
    StratifiedKFold,
    cross_val_score,
    load_heart_disease,
    train_test_split,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
OUTPUT_DIR = Path("build") / "ch16_ex07"
MIN_CV_ACCURACY = 0.75  # calling every patient healthy gives 0.58 on the training rows

Context = dict[str, Any]  # what earlier stages leave for later ones
Stage = tuple[str, Callable[[Context], str]]


class CheckFailed(Exception):
    """A stage found a problem. The message says what is wrong."""


@dataclass(frozen=True)
class StageResult:
    name: str
    passed: bool
    message: str
    seconds: float


def run_stages(stages: Sequence[Stage], context: Context) -> list[StageResult]:
    """Run the stages in order and stop at the first failure.

    Any exception counts as a failure, not only ``CheckFailed``: a check that crashed has
    not shown that the code is fine.
    """
    results = []
    for name, stage in stages:
        start = time.perf_counter()
        try:
            message, passed = stage(context), True
        except Exception as error:
            message, passed = f"{type(error).__name__}: {error}", False
        results.append(StageResult(name, passed, message, time.perf_counter() - start))
        if not passed:
            break
    return results


def _run_tool(*args: str) -> str:
    """Run a Python tool in the repository; return its last output line or fail."""
    done = subprocess.run(
        [sys.executable, "-m", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )
    lines = (done.stdout + done.stderr).strip().splitlines() or ["no output"]
    if done.returncode != 0:
        raise CheckFailed("\n".join(lines[-15:]))
    return lines[-1]


def style(context: Context) -> str:
    if importlib.util.find_spec("ruff") is None:
        raise CheckFailed('ruff is not installed; run: pip install -e ".[dev]"')
    return _run_tool("ruff", "check", str(Path(__file__).resolve()))


def tests(context: Context) -> str:
    return _run_tool("pytest", "-q", "-p", "no:cacheprovider", "tests/unit/test_pipeline.py")


def make_pipeline() -> Pipeline:
    """The Chapter 15 pipeline."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(learning_rate=0.1, n_iters=2000, penalty=None)),
        ]
    )


def train(context: Context) -> str:
    """Unique patients, 1 = disease, the chapter's split."""
    X, y = load_heart_disease()
    _, first = np.unique(np.column_stack([X, y]), axis=0, return_index=True)
    keep = np.sort(first)
    X_train, X_test, y_train, _ = train_test_split(X[keep], y[keep], test_size=0.2, random_state=42)
    context.update(X_train=X_train, y_train=y_train, X_test=X_test)
    context["model"] = make_pipeline().fit(X_train, y_train)
    return f"fitted on {len(y_train)} patients"


def quality(context: Context) -> str:
    """Judge the model by cross-validation. The test set stays out of an automatic gate:

    if every change had to pass a minimum test accuracy, you would tune to the test set.
    """
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    score = cross_val_score(
        make_pipeline(), context["X_train"], context["y_train"], cv=folds
    ).mean()
    minimum = context.get("min_cv_accuracy", MIN_CV_ACCURACY)
    if score < minimum:
        raise CheckFailed(f"cross-validation accuracy {score:.4f} is below {minimum}")
    return f"cross-validation accuracy {score:.4f} (at least {minimum} needed)"


def save_and_load(context: Context) -> str:
    folder = Path(context.get("output_dir", OUTPUT_DIR))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "model.pkl"
    ModelSerializer.save(context["model"], path, metadata={"n_rows": len(context["y_train"])})
    loaded = ModelSerializer.load(path)
    X = context["X_test"]
    if not np.array_equal(loaded.predict_proba(X), context["model"].predict_proba(X)):
        raise CheckFailed("the loaded model gives different probabilities")
    return f"{path.as_posix()}, identical probabilities"


def unusual_inputs(context: Context) -> str:
    model, X = context["model"], context["X_test"]
    missing = X[:1].copy()
    missing[0, 4] = np.nan
    extreme = X[:1] * 1e6
    for name, row in (
        ("one patient", X[:1]),
        ("missing value", missing),
        ("extreme values", extreme),
    ):
        proba = np.asarray(model.predict_proba(row))
        if proba.shape != (1, 2) or not np.isfinite(proba).all() or not np.isclose(proba.sum(), 1):
            raise CheckFailed(f"{name}: got probabilities {proba}")
    try:
        model.predict(X[:, :-1])
    except ValueError:
        return "one patient, missing value, extreme values: valid; missing column: refused"
    raise CheckFailed("a table with a missing column was accepted")


STAGES: tuple[Stage, ...] = (
    ("style", style),
    ("tests", tests),
    ("train", train),
    ("quality", quality),
    ("save_and_load", save_and_load),
    ("unusual_inputs", unusual_inputs),
)


def workflow() -> dict[str, Any]:
    """The GitHub Actions file as a dictionary."""
    script = Path(__file__).resolve().relative_to(REPO_ROOT).as_posix()
    return {
        "name": "model-checks",
        "on": {"push": {"branches": ["main"]}, "pull_request": {}},
        "permissions": {"contents": "read"},
        "jobs": {
            "checks": {
                "runs-on": "ubuntu-latest",
                "steps": [
                    {"uses": "actions/checkout@v4"},
                    {"uses": "actions/setup-python@v5", "with": {"python-version": "3.12"}},
                    {"name": "Install", "run": 'python -m pip install -e ".[dev]"'},
                    {"name": "Run all checks", "run": f"python {script}"},
                ],
            }
        },
    }


def write_workflow(path: Path) -> Path:
    """Write the workflow. GitHub runs it only from the folder ``.github/workflows/``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(workflow(), sort_keys=False), encoding="utf-8")
    return path


def main() -> None:
    print("Chapter 16, Exercise 7: CI/CD integration\n")
    results = run_stages(STAGES, {})
    for result in results:
        mark = "passed" if result.passed else "FAILED"
        print(f"{result.name:<15} {mark}  {result.seconds:5.1f} s  {result.message}")
    skipped = [name for name, _ in STAGES[len(results) :]]
    if skipped:
        print(f"not run: {', '.join(skipped)}")
    path = write_workflow(OUTPUT_DIR / "model-checks.yaml")
    print(f"\nGitHub Actions file: {path.as_posix()}")
    print("To use it, copy it to .github/workflows/ in your own repository.")
    if not results[-1].passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
