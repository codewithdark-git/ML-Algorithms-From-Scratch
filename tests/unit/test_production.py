import json

import numpy as np
import pytest

from ml_from_scratch import (
    ExperimentTracker,
    KMeans,
    LogisticRegression,
    ModelMonitor,
    ModelSerializer,
    ModelServer,
    StandardScaler,
)


def test_monitor_reports_prediction_rate_change() -> None:
    monitor = ModelMonitor(reference_predictions=np.array([0, 1, 0, 1]), drift_threshold=0.2)
    monitor.update(np.zeros((4, 1)), np.array([1, 1, 1, 0]))
    report = monitor.check_prediction_drift()
    assert report["drift_score"] == pytest.approx(0.25)
    assert report["drift_detected"]


def test_monitor_flags_only_a_shifted_feature() -> None:
    reference = np.random.default_rng(0).normal(size=(500, 2))
    calm = ModelMonitor(reference_data=reference, drift_threshold=0.5)
    calm.update(reference[:200], np.zeros(200))
    assert not calm.check_feature_drift()["drift_detected"]

    shifted = ModelMonitor(reference_data=reference, drift_threshold=0.5)
    shifted.update(reference + [0.0, 2.0], np.zeros(500))
    report = shifted.check_feature_drift()
    assert report["drift_detected"]
    assert int(np.argmax(report["feature_drifts"])) == 1


def test_saved_models_predict_the_same_after_loading(tmp_path, binary_data) -> None:
    X, y = binary_data
    models = [LogisticRegression(n_iters=50).fit(X, y), KMeans(2, random_state=0).fit(X)]
    for number, model in enumerate(models):
        path = str(tmp_path / f"{number}.pkl")
        ModelSerializer.save(model, path)
        np.testing.assert_array_equal(ModelSerializer.load(path).predict(X), model.predict(X))


def test_server_preprocesses_and_counts_errors(binary_data) -> None:
    X, y = binary_data
    scaler = StandardScaler().fit(X)
    model = LogisticRegression(n_iters=50).fit(scaler.transform(X), y)
    server = ModelServer(model, preprocessor=scaler)
    np.testing.assert_array_equal(server.predict(X), model.predict(scaler.transform(X)))
    with pytest.raises(ValueError):
        server.predict(np.zeros((1, 5)))
    assert server.get_stats() == {"request_count": 2, "error_count": 1, "error_rate": 0.5}


def test_tracker_saves_runs_and_finds_the_best(tmp_path) -> None:
    tracker = ExperimentTracker("demo", storage_dir=str(tmp_path))
    for name, accuracy in (("small", 0.7), ("large", 0.9)):
        run_id = tracker.start_run(name, params={"size": name})
        tracker.log_metric("accuracy", accuracy)
        tracker.end_run()
        saved = json.loads((tmp_path / f"{run_id}.json").read_text(encoding="utf-8"))
        assert saved["status"] == "completed"
    assert tracker.get_best_run("accuracy")["params"]["size"] == "large"
    assert tracker.get_best_run("accuracy", maximize=False)["params"]["size"] == "small"
