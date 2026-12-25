#!/usr/bin/env python
"""Compare the package's models on one dataset.

Usage:
    python scripts/algorithm_comparison.py --dataset iris
    python scripts/algorithm_comparison.py --dataset breast_cancer --cv 5
    python scripts/algorithm_comparison.py --dataset synthetic --task regression
    python scripts/algorithm_comparison.py --dataset iris --task clustering

Classification and regression scores come from one 80/20 split, or from K-fold
cross-validation with ``--cv K``. The scaler is fitted on the training rows only.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from ml_from_scratch import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    ElasticNetRegression,
    GaussianMixture,
    GaussianNB,
    KernelSVM,
    KFold,
    KMeans,
    LassoRegression,
    LinearRegression,
    LinearSVM,
    LogisticRegression,
    MLPClassifier,
    MLPRegressor,
    RidgeRegression,
    StandardScaler,
    StratifiedKFold,
    accuracy_score,
    adjusted_rand_score,
    f1_score,
    make_blobs,
    make_classification,
    make_regression,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    silhouette_score,
)

SEED = 42
DATASETS = {
    "classification": ("iris", "breast_cancer", "synthetic"),
    "regression": ("diabetes", "synthetic"),
    "clustering": ("iris", "breast_cancer", "synthetic"),
}

# Factories, so that every fold trains a new model.
CLASSIFIERS: dict[str, Callable[[], Any]] = {
    "LogisticRegression": lambda: LogisticRegression(learning_rate=0.1, n_iters=1000),
    "GaussianNB": GaussianNB,
    "LinearSVM": lambda: LinearSVM(C=1.0, random_state=SEED),
    "KernelSVM (RBF)": lambda: KernelSVM(kernel="rbf", C=1.0, random_state=SEED),
    "DecisionTree": lambda: DecisionTreeClassifier(max_depth=5, random_state=SEED),
    "MLPClassifier": lambda: MLPClassifier(
        hidden_layer_sizes=(16,), learning_rate_init=0.01, max_iter=100, random_state=SEED
    ),
}
BINARY_ONLY = {"LogisticRegression", "LinearSVM", "KernelSVM (RBF)"}

REGRESSORS: dict[str, Callable[[], Any]] = {
    "LinearRegression": lambda: LinearRegression(learning_rate=0.1),
    "RidgeRegression": lambda: RidgeRegression(alpha=1.0, learning_rate=0.1),
    "LassoRegression": lambda: LassoRegression(alpha=0.1),
    "ElasticNet": lambda: ElasticNetRegression(alpha=0.1, l1_ratio=0.5),
    "DecisionTree": lambda: DecisionTreeRegressor(max_depth=5, random_state=SEED),
    "MLPRegressor": lambda: MLPRegressor(
        hidden_layer_sizes=(16,), learning_rate_init=0.01, max_iter=200, random_state=SEED
    ),
}


def load_data(
    dataset: str, task: str, n_samples: int, n_features: int
) -> tuple[np.ndarray, np.ndarray]:
    if dataset == "synthetic":
        if task == "regression":
            return make_regression(
                n_samples, n_features, n_informative=max(1, n_features // 2), random_state=SEED
            )
        if task == "clustering":
            return make_blobs(n_samples, n_features, centers=3, random_state=SEED)
        return make_classification(
            n_samples, n_features, n_informative=max(1, n_features // 2), random_state=SEED
        )
    from sklearn import datasets  # the bundled copies; nothing is downloaded

    loader = getattr(datasets, f"load_{dataset}")
    X, y = loader(return_X_y=True)
    return X, y


def make_splits(
    X: np.ndarray, y: np.ndarray, task: str, cv: int | None
) -> list[tuple[np.ndarray, np.ndarray]]:
    """(train, test) row indices: the first of five folds, or all ``cv`` folds."""
    splitter = StratifiedKFold if task == "classification" else KFold
    folds = splitter(n_splits=cv or 5, shuffle=True, random_state=SEED).split(X, y)
    return list(folds) if cv else [next(iter(folds))]


def score_supervised(
    make_model: Callable[[], Any],
    X: np.ndarray,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    task: str,
) -> dict[str, float]:
    """Mean test scores over the splits."""
    rows = []
    for train, test in splits:
        scaler = StandardScaler().fit(X[train])
        X_train, X_test = scaler.transform(X[train]), scaler.transform(X[test])
        y_train, y_test = y[train], y[test]
        shift, scale = 0.0, 1.0
        if task == "regression":  # train on a standardized target, score in its own units
            shift, scale = float(y_train.mean()), float(y_train.std()) or 1.0
            y_train = (y_train - shift) / scale

        start = time.perf_counter()
        model = make_model().fit(X_train, y_train)
        seconds = time.perf_counter() - start
        y_pred = model.predict(X_test)
        if task == "regression":
            y_pred = y_pred * scale + shift
            row = {
                "RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),
                "MAE": float(mean_absolute_error(y_test, y_pred)),
                "R2": float(r2_score(y_test, y_pred)),
            }
        else:
            row = {
                "Accuracy": float(accuracy_score(y_test, y_pred)),
                "Precision": float(precision_score(y_test, y_pred, average="macro")),
                "Recall": float(recall_score(y_test, y_pred, average="macro")),
                "F1": float(f1_score(y_test, y_pred, average="macro")),
            }
        rows.append({**row, "Fit (s)": seconds})
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def score_clustering(model: Any, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
    start = time.perf_counter()
    labels = model.fit(X).predict(X)
    seconds = time.perf_counter() - start
    return {
        "Silhouette": float(silhouette_score(X, labels)),
        "Adj. Rand": float(adjusted_rand_score(y, labels)),
        "Fit (s)": seconds,
    }


def compare(
    task: str, X: np.ndarray, y: np.ndarray, cv: int | None = None
) -> dict[str, dict[str, float]]:
    """Scores for every model that can handle this data."""
    if task == "clustering":
        X = StandardScaler().fit_transform(X)
        k = len(np.unique(y))
        return {
            "KMeans": score_clustering(KMeans(k, random_state=SEED), X, y),
            "GaussianMixture": score_clustering(GaussianMixture(k, random_state=SEED), X, y),
        }
    models = CLASSIFIERS if task == "classification" else REGRESSORS
    if task == "classification" and len(np.unique(y)) > 2:
        print(f"Skipped (two classes only): {', '.join(sorted(BINARY_ONLY))}")
        models = {name: make for name, make in models.items() if name not in BINARY_ONLY}
    splits = make_splits(X, y, task, cv)
    return {name: score_supervised(make, X, y, splits, task) for name, make in models.items()}


def print_table(results: dict[str, dict[str, float]]) -> None:
    columns = list(next(iter(results.values())))
    print(f"\n{'Model':<20}" + "".join(f"{column:>12}" for column in columns))
    print("-" * (20 + 12 * len(columns)))
    for name, row in results.items():
        print(f"{name:<20}" + "".join(f"{row[column]:>12.4f}" for column in columns))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare the package's models")
    choices = sorted({name for names in DATASETS.values() for name in names})
    parser.add_argument("--task", choices=list(DATASETS), default="classification")
    parser.add_argument("--dataset", choices=choices, help="default: the first for the task")
    parser.add_argument("--cv", type=int, metavar="K", help="K-fold cross-validation")
    parser.add_argument("--n-samples", type=int, default=500, help="synthetic data only")
    parser.add_argument("--n-features", type=int, default=10, help="synthetic data only")
    args = parser.parse_args(argv)
    dataset = args.dataset or DATASETS[args.task][0]
    if dataset not in DATASETS[args.task]:
        parser.error(f"{args.task} supports: {', '.join(DATASETS[args.task])}")
    if args.cv is not None and args.cv < 2:
        parser.error("--cv must be at least 2")

    X, y = load_data(dataset, args.task, args.n_samples, args.n_features)
    print(f"{args.task.capitalize()} on {dataset}: {X.shape[0]} rows, {X.shape[1]} features")
    if args.task == "clustering":
        print("Fitted on all rows; the labels are used only for the adjusted Rand index.")
    else:
        print(f"Scores: {f'mean of {args.cv} folds' if args.cv else 'one 80/20 split'}")
    print_table(compare(args.task, X, y, args.cv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
