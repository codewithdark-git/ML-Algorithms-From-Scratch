"""Small production tools (Chapter 16): monitoring, saving, serving and experiment tracking.

They show the ideas in a few lines each and are not a replacement for a
monitoring or model-registry service.
"""

from __future__ import annotations

import json
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np

_RECENT_BATCHES = 100  # batches pooled for the drift checks


class ModelMonitor:
    """
    Compare recent model inputs, outputs and scores with a reference.

    Every call of :meth:`update` adds one batch.

    Parameters
    ----------
    reference_data : ndarray, shape (n_samples, n_features), optional
        Features the model was trained on; needed for :meth:`check_feature_drift`.
    reference_predictions : ndarray, shape (n_samples,), optional
        Predictions on reference data; needed for :meth:`check_prediction_drift`.
    drift_threshold : float, default=0.1
        A drift score or a drop in performance above this value is reported.
    window_size : int, default=1000
        Number of most recent *batches* to keep.
    task : {'auto', 'classification', 'regression'}, default='auto'
        Performance is accuracy for classification and R^2 for regression.
        ``'auto'`` assumes classification when labels and predictions are
        strings or whole numbers.
    """

    def __init__(
        self,
        reference_data: Optional[np.ndarray] = None,
        reference_predictions: Optional[np.ndarray] = None,
        drift_threshold: float = 0.1,
        window_size: int = 1000,
        task: str = "auto",
    ):
        if task not in ("auto", "classification", "regression"):
            raise ValueError(f"Unknown task: {task!r}")
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        self.reference_data = reference_data
        self.reference_predictions = reference_predictions
        self.drift_threshold = drift_threshold
        self.window_size = window_size
        self.task = task

        self.prediction_history_: list[np.ndarray] = []
        self.feature_history_: list[np.ndarray] = []
        self.performance_history_: list[float] = []
        self.timestamps_: list[datetime] = []

    def _performance(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        from ..metrics import accuracy_score, r2_score

        def discrete(values: np.ndarray) -> bool:
            return values.dtype.kind not in "fc" or bool(np.all(values == np.round(values)))

        classification = self.task == "classification" or (
            self.task == "auto" and discrete(y_true) and discrete(y_pred)
        )
        return accuracy_score(y_true, y_pred) if classification else r2_score(y_true, y_pred)

    def update(self, X: np.ndarray, y_pred: np.ndarray, y_true: Optional[np.ndarray] = None) -> None:
        """
        Record one batch of predictions.

        Parameters
        ----------
        X : ndarray, shape (n_samples, n_features)
            Inputs of the model.
        y_pred : ndarray, shape (n_samples,)
            Predictions.
        y_true : ndarray, shape (n_samples,), optional
            True values, if they are known; used to track performance.
        """
        X, y_pred = np.atleast_2d(np.asarray(X)), np.asarray(y_pred).ravel()
        if len(X) != len(y_pred):
            raise ValueError(f"X and y_pred have different lengths: {len(X)} vs {len(y_pred)}")
        if y_true is not None:
            self.performance_history_.append(self._performance(np.asarray(y_true).ravel(), y_pred))
        self.prediction_history_.append(y_pred)
        self.feature_history_.append(X)
        self.timestamps_.append(datetime.now())
        for history in (
            self.prediction_history_,
            self.feature_history_,
            self.performance_history_,
            self.timestamps_,
        ):
            del history[: -self.window_size]  # type: ignore[attr-defined]

    def check_prediction_drift(self) -> dict[str, Any]:
        """
        Compare recent predictions with the reference predictions.

        For binary predictions the drift score is the change in the share of the
        larger label. Otherwise it is the change in the mean, measured in
        standard deviations of the reference predictions. For three or more
        text labels, where a mean does not exist, it is the largest change in
        the share of any label, and the two "means" are the shares of that label.
        """
        if not self.prediction_history_ or self.reference_predictions is None:
            return {"drift_detected": False, "message": "No reference data"}

        recent = np.concatenate(self.prediction_history_[-_RECENT_BATCHES:])
        reference = np.asarray(self.reference_predictions).ravel()
        labels = np.unique(np.concatenate([reference, recent]))
        if len(labels) <= 2:
            recent_mean = float(np.mean(recent == labels[-1]))
            reference_mean = float(np.mean(reference == labels[-1]))
            score = abs(recent_mean - reference_mean)
        elif labels.dtype.kind not in "biuf":
            recent_shares = np.array([np.mean(recent == label) for label in labels])
            reference_shares = np.array([np.mean(reference == label) for label in labels])
            most_changed = int(np.argmax(np.abs(recent_shares - reference_shares)))
            recent_mean = float(recent_shares[most_changed])
            reference_mean = float(reference_shares[most_changed])
            score = abs(recent_mean - reference_mean)
        else:
            recent_mean, reference_mean = float(np.mean(recent)), float(np.mean(reference))
            score = abs(recent_mean - reference_mean) / (float(np.std(reference)) or 1.0)
        return {
            "drift_detected": score > self.drift_threshold,
            "drift_score": score,
            "threshold": self.drift_threshold,
            "recent_mean": recent_mean,
            "reference_mean": reference_mean,
        }

    def check_feature_drift(self) -> dict[str, Any]:
        """
        Compare the mean of every recent feature with the reference data.

        The drift of a feature is the change in its mean, measured in standard
        deviations of the reference data. A change of shape that leaves the
        mean alone is not detected.
        """
        if not self.feature_history_ or self.reference_data is None:
            return {"drift_detected": False, "message": "No reference data"}

        recent = np.vstack(self.feature_history_[-_RECENT_BATCHES:])
        reference = np.atleast_2d(np.asarray(self.reference_data))
        if recent.shape[1] != reference.shape[1]:
            raise ValueError(
                f"Recent data has {recent.shape[1]} features, reference data {reference.shape[1]}"
            )
        spread = np.std(reference, axis=0)
        spread[spread == 0] = 1.0
        drifts = np.abs(np.mean(recent, axis=0) - np.mean(reference, axis=0)) / spread
        max_drift = float(drifts.max())
        return {
            "drift_detected": max_drift > self.drift_threshold,
            "max_drift": max_drift,
            "feature_drifts": drifts.tolist(),
            "threshold": self.drift_threshold,
        }

    def check_performance_degradation(self) -> dict[str, Any]:
        """Compare the mean score of the last 10 scored batches with up to 40 batches before them."""
        if len(self.performance_history_) <= 10:
            return {"degradation_detected": False, "message": "Insufficient history"}

        recent = float(np.mean(self.performance_history_[-10:]))
        historical = float(np.mean(self.performance_history_[-50:-10]))
        degradation = historical - recent
        return {
            "degradation_detected": degradation > self.drift_threshold,
            "recent_performance": recent,
            "historical_performance": historical,
            "degradation": degradation,
            "threshold": self.drift_threshold,
        }

    def get_status(self) -> dict[str, Any]:
        """All checks together; ``overall_healthy`` is False if any of them raised an alarm."""
        prediction_drift = self.check_prediction_drift()
        feature_drift = self.check_feature_drift()
        degradation = self.check_performance_degradation()
        return {
            "timestamp": datetime.now().isoformat(),
            "total_predictions": sum(len(p) for p in self.prediction_history_),
            "prediction_drift": prediction_drift,
            "feature_drift": feature_drift,
            "performance_degradation": degradation,
            "overall_healthy": not (
                prediction_drift["drift_detected"]
                or feature_drift["drift_detected"]
                or degradation["degradation_detected"]
            ),
        }


class ModelSerializer:
    """
    Save fitted models to disk and load them again.

    The whole model object is pickled together with some metadata, so any
    estimator or :class:`~ml_from_scratch.ch15_pipelines_production.pipeline.Pipeline`
    works. Loading a pickle can run code: only load files you trust, and use the
    same package version that saved them.
    """

    @staticmethod
    def save(
        model: Any, filepath: Union[str, Path], metadata: Optional[dict[str, Any]] = None
    ) -> None:
        """
        Save a model.

        Parameters
        ----------
        model : object
            Fitted model.
        filepath : str or Path
            Target file; its folder must exist.
        metadata : dict, optional
            Extra information to store, such as metrics or the data version.
        """
        data = {
            "model": model,
            "model_class": type(model).__name__,
            "model_module": type(model).__module__,
            "metadata": dict(metadata or {}),
            "timestamp": datetime.now().isoformat(),
        }
        # Pickle first, so a failure does not leave a half-written file behind.
        Path(filepath).write_bytes(pickle.dumps(data))

    @staticmethod
    def _read(filepath: Union[str, Path]) -> dict[str, Any]:
        with open(filepath, "rb") as file:
            data = pickle.load(file)
        if not isinstance(data, dict) or "model" not in data:
            raise ValueError(f"{filepath} was not written by this version of ModelSerializer")
        return data

    @staticmethod
    def load(filepath: Union[str, Path]) -> Any:
        """Return the model stored in ``filepath``."""
        return ModelSerializer._read(filepath)["model"]

    @staticmethod
    def load_metadata(filepath: Union[str, Path]) -> dict[str, Any]:
        """Return everything stored next to the model: metadata, class name and time stamp."""
        return {key: value for key, value in ModelSerializer._read(filepath).items() if key != "model"}


class ModelServer:
    """
    Wrap a fitted model behind one interface and count its requests.

    Parameters
    ----------
    model : object
        Fitted model with ``predict`` (and optionally ``predict_proba``).
    preprocessor : object, optional
        Fitted transformer applied to every input first.
    """

    def __init__(self, model: Any, preprocessor: Optional[Any] = None):
        self.model = model
        self.preprocessor = preprocessor
        self.request_count = 0
        self.error_count = 0

    def _call(self, method: str, X: np.ndarray) -> np.ndarray:
        self.request_count += 1
        try:
            if self.preprocessor is not None:
                X = self.preprocessor.transform(X)
            if not hasattr(self.model, method):
                raise AttributeError(f"Model does not support {method}")
            return getattr(self.model, method)(X)
        except Exception:
            self.error_count += 1
            raise

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predictions for ``X``. An error is counted and then raised again."""
        return self._call("predict", X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Class probabilities for ``X``, if the model provides them."""
        return self._call("predict_proba", X)

    def get_stats(self) -> dict[str, float]:
        """Number of requests, number of errors and their ratio."""
        return {
            "request_count": self.request_count,
            "error_count": self.error_count,
            "error_rate": self.error_count / max(1, self.request_count),
        }

    def reset_stats(self) -> None:
        """Set the counters back to 0."""
        self.request_count = 0
        self.error_count = 0


def _jsonable(value: Any) -> Any:
    """Convert NumPy values for ``json``; anything else unknown is stored as text."""
    return value.tolist() if hasattr(value, "tolist") else str(value)


class ExperimentTracker:
    """
    Record the parameters and metrics of experiments, one JSON file per run.

    Parameters
    ----------
    experiment_name : str
        Name stored with every run.
    storage_dir : str or Path, default='./experiments'
        Folder for the JSON files; created if it does not exist.
    """

    def __init__(self, experiment_name: str, storage_dir: Union[str, Path] = "./experiments"):
        self.experiment_name = experiment_name
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.current_run: Optional[dict[str, Any]] = None
        self.runs: list[dict[str, Any]] = []

    def start_run(self, run_name: str, params: Optional[dict[str, Any]] = None) -> str:
        """Start a run and return its id, which is also the name of its JSON file."""
        if self.current_run is not None:
            raise RuntimeError(f"Run {self.current_run['run_id']} is still active; call end_run()")
        if any(char in '<>:"/\\|?*' for char in run_name):  # it becomes a file name
            raise ValueError(f"run_name must not contain any of < > : \" / \\ | ? *, got {run_name!r}")
        base = f"{run_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        run_id, number = base, 2
        while (self.storage_dir / f"{run_id}.json").exists():  # same name within one second
            run_id, number = f"{base}_{number}", number + 1
        self.current_run = {
            "run_id": run_id,
            "experiment": self.experiment_name,
            "params": dict(params or {}),
            "metrics": {},
            "tags": {},
            "start_time": datetime.now().isoformat(),
            "end_time": None,
            "status": "running",
        }
        return run_id

    def _active_run(self) -> dict[str, Any]:
        if self.current_run is None:
            raise RuntimeError("No active run; call start_run() first")
        return self.current_run

    def log_param(self, key: str, value: Any) -> None:
        """Store a parameter of the active run."""
        self._active_run()["params"][key] = value

    def log_metric(self, key: str, value: float, step: Optional[int] = None) -> None:
        """Append a value to a metric of the active run."""
        entry = {"value": value, "step": step, "timestamp": datetime.now().isoformat()}
        self._active_run()["metrics"].setdefault(key, []).append(entry)

    def log_tag(self, key: str, value: str) -> None:
        """Store a text label with the active run."""
        self._active_run()["tags"][key] = value

    def end_run(self, status: str = "completed") -> None:
        """Finish the active run and write it to ``storage_dir``."""
        run = self._active_run()
        run["end_time"] = datetime.now().isoformat()
        run["status"] = status
        text = json.dumps(run, indent=2, default=_jsonable)
        (self.storage_dir / f"{run['run_id']}.json").write_text(text, encoding="utf-8")
        self.runs.append(run)
        self.current_run = None

    def get_best_run(self, metric: str, maximize: bool = True) -> Optional[dict[str, Any]]:
        """Finished run of this tracker with the best last value of ``metric`` (None if none)."""
        runs = [run for run in self.runs if metric in run["metrics"]]
        if not runs:
            return None
        pick = max if maximize else min
        return pick(runs, key=lambda run: run["metrics"][metric][-1]["value"])
