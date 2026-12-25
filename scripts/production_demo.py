#!/usr/bin/env python
"""Train, evaluate, save and monitor one model (Chapters 15 and 16 in one script).

Usage:
    python scripts/production_demo.py
    python scripts/production_demo.py --write-config my_run.yaml
    python scripts/production_demo.py --config my_run.yaml

The model file and the run log go to ``build/production_demo/`` (ignored by git)
unless ``--output-dir`` says otherwise.
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from _common import ROOT
from ml_from_scratch import (
    ExperimentTracker,
    LogisticRegression,
    ModelMonitor,
    ModelSerializer,
    Pipeline,
    StandardScaler,
    accuracy_score,
    cross_val_score,
    f1_score,
    make_classification,
    precision_score,
    recall_score,
    train_test_split,
)

DEFAULT_CONFIG: dict[str, dict[str, Any]] = {
    "data": {"n_samples": 2000, "n_features": 20, "n_informative": 10, "random_state": 42},
    "split": {"test_size": 0.2, "random_state": 42},
    "model": {"learning_rate": 0.1, "n_iters": 500, "C": 1.0},
    "cross_validation": {"cv": 5, "random_state": 42},
    "monitoring": {"drift_threshold": 0.3, "simulated_shift": 1.0},
}


def load_config(path: Path) -> dict[str, dict[str, Any]]:
    """Defaults, updated section by section with the values in a YAML file."""
    config = copy.deepcopy(DEFAULT_CONFIG)
    for section, values in (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).items():
        if section not in config:
            raise ValueError(f"unknown section {section!r}; use one of {sorted(config)}")
        config[section].update(values or {})
    return config


def run_pipeline(config: dict[str, dict[str, Any]], output_dir: Path) -> dict[str, Any]:
    """Run every step once and return the numbers that are printed."""
    print("1. Data")
    X, y = make_classification(**config["data"])
    X_train, X_test, y_train, y_test = train_test_split(X, y, **config["split"])
    print(f"   {len(y_train)} training rows, {len(y_test)} test rows, {X.shape[1]} features")

    print("2. Cross-validation on the training rows (the scaler is refitted in every fold)")

    def make_pipeline() -> Pipeline:
        return Pipeline(
            [("scaler", StandardScaler()), ("model", LogisticRegression(**config["model"]))]
        )

    scores = cross_val_score(
        make_pipeline(), X_train, y_train, scoring="accuracy", **config["cross_validation"]
    )
    print(f"   accuracy {scores.mean():.3f} +/- {scores.std():.3f} over {len(scores)} folds")

    print("3. Final fit and test scores")
    pipeline = make_pipeline().fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
    }
    print("   " + ", ".join(f"{name} {value:.3f}" for name, value in metrics.items()))

    print("4. Save the classifier, load it again and compare predictions")
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.pkl"
    ModelSerializer.save(pipeline.named_steps["model"], str(model_path), metadata=metrics)
    reloaded = ModelSerializer.load(str(model_path))
    X_test_scaled = pipeline.transform(X_test)
    same = bool(np.array_equal(reloaded.predict(X_test_scaled), y_pred))
    print(f"   {model_path}: predictions {'match' if same else 'DIFFER'}")
    if not same:
        raise RuntimeError("the reloaded model does not reproduce the predictions")

    print("5. Monitoring: new rows like the training data, then rows with one shifted feature")
    shifted = X_test_scaled.copy()
    shifted[:, 0] += config["monitoring"]["simulated_shift"]
    drift = {}
    for name, rows in (("unchanged", X_test_scaled), ("shifted", shifted)):
        monitor = ModelMonitor(
            reference_data=pipeline.transform(X_train),
            reference_predictions=pipeline.predict(X_train),
            drift_threshold=config["monitoring"]["drift_threshold"],
        )
        monitor.update(rows, reloaded.predict(rows))
        report = monitor.check_feature_drift()
        drift[name] = bool(report["drift_detected"])
        verdict = "DRIFT" if drift[name] else "ok"
        print(f"   {name:<9} largest mean shift {report['max_drift']:.2f} std: {verdict}")

    print("6. Log the run")
    tracker = ExperimentTracker("production_demo", storage_dir=str(output_dir / "runs"))
    run_id = tracker.start_run("logistic_regression", params=config)
    for name, value in metrics.items():
        tracker.log_metric(name, value)
    tracker.end_run()
    print(f"   {output_dir / 'runs' / f'{run_id}.json'}")
    return {"cv_mean": float(scores.mean()), "metrics": metrics, "drift": drift, "run_id": run_id}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train, evaluate, save and monitor one model")
    parser.add_argument("--config", type=Path, help="YAML file with settings to change")
    parser.add_argument("--write-config", type=Path, help="write the default settings and stop")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "build" / "production_demo")
    args = parser.parse_args(argv)

    if args.write_config:
        if args.write_config.exists():
            print(f"Error: {args.write_config} already exists")
            return 1
        text = yaml.safe_dump(DEFAULT_CONFIG, sort_keys=False)
        args.write_config.write_text(text, encoding="utf-8")
        print(f"Wrote {args.write_config}")
        return 0
    try:
        config = load_config(args.config) if args.config else DEFAULT_CONFIG
    except (OSError, ValueError, yaml.YAMLError) as error:
        print(f"Error: cannot use {args.config}: {error}")
        return 1
    run_pipeline(config, args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
