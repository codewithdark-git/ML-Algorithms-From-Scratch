"""Starter for Chapter 15, Exercise 7: Production Pipeline (repository extra).

Join the imputer, the scaler, a model, cross-validation and the test metrics in one
``ProductionPipeline`` that remembers how it was trained and can be saved and loaded.
The data and the inner pipeline are provided. Fill in the TODOs, then run::

    python scripts/run_exercise.py --chapter 15 --exercise 7 --variant starter
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from ml_from_scratch import (  # noqa: F401 - used once the TODOs are filled in
    LogisticRegression,
    ModelSerializer,
    Pipeline,
    SimpleImputer,
    StandardScaler,
    StratifiedKFold,
    accuracy_score,
    clone,
    confusion_matrix,
    cross_val_score,
    f1_score,
    load_heart_disease,
    precision_score,
    recall_score,
    train_test_split,
)
from ml_from_scratch.datasets import HEART_FEATURES

OUTPUT_DIR = Path("build") / "ch15_ex07"


def load_heart_unique() -> tuple[np.ndarray, np.ndarray]:
    """The 302 different patients, in file order, with 1 = disease. Provided."""
    X, y = load_heart_disease()
    _, first = np.unique(np.column_stack([X, y]), axis=0, return_index=True)
    keep = np.sort(first)
    return X[keep], y[keep]


class ProductionPipeline:
    """Imputer, scaler and classifier with validation, metrics, notes and storage."""

    def __init__(self, model: Any = None, imputer_strategy: str = "mean", cv_folds: int = 5):
        self.model = model
        self.imputer_strategy = imputer_strategy
        self.cv_folds = cv_folds
        self.pipeline_: Pipeline | None = None
        self.metadata_: dict[str, Any] = {}

    def _build(self) -> Pipeline:
        """A new, untrained imputer -> scaler -> model pipeline. Provided."""
        model = self.model
        if model is None:
            model = LogisticRegression(learning_rate=0.1, n_iters=2000, penalty=None)
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy=self.imputer_strategy)),
                ("scaler", StandardScaler()),
                ("model", clone(model)),
            ]
        )

    def fit(
        self, X: np.ndarray, y: np.ndarray, feature_names: Sequence[str] | None = None
    ) -> ProductionPipeline:
        # TODO 1: cross_val_score(self._build(), X, y, cv=StratifiedKFold(...)).
        # TODO 2: fit self._build() on all rows and keep it in self.pipeline_.
        # TODO 3: fill self.metadata_: date, model settings, rows, feature names, CV score.
        raise NotImplementedError("TODO: implement fit")

    def predict(self, X: np.ndarray) -> np.ndarray:
        # TODO 4: raise a clear error if unfitted or if the number of columns is wrong.
        raise NotImplementedError("TODO: implement predict")

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
        # TODO 5: accuracy, precision, recall, f1 and the confusion matrix.
        raise NotImplementedError("TODO: implement evaluate")

    def save(self, path: str | Path) -> Path:
        # TODO 6: ModelSerializer.save(self.pipeline_, path, metadata=self.metadata_).
        raise NotImplementedError("TODO: implement save")

    @classmethod
    def load(cls, path: str | Path) -> ProductionPipeline:
        # TODO 7: rebuild the object from ModelSerializer.load and .load_metadata.
        raise NotImplementedError("TODO: implement load")


def main() -> None:
    print("Chapter 15, Exercise 7 (starter): production pipeline")
    X, y = load_heart_unique()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"{len(y_train)} training patients, {len(y_test)} test patients")
    try:
        production = ProductionPipeline().fit(X_train, y_train, feature_names=HEART_FEATURES)
        print(production.metadata_)
        print(production.evaluate(X_test, y_test))
        loaded = ProductionPipeline.load(production.save(OUTPUT_DIR / "heart_pipeline.pkl"))
        print(
            "same predictions:", np.array_equal(loaded.predict(X_test), production.predict(X_test))
        )
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
