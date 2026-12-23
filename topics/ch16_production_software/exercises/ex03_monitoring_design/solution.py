"""Solution for Chapter 16, Exercise 3: Monitoring Design.

The exercise asks for a design on paper. ``DESIGN`` and ``RETRAINING_RULE`` are that
design for the heart disease pipeline of Chapter 15. ``HeartMonitor`` writes it as a small
class, and ``main`` tries it on four simulated situations:

1. normal traffic: no alarm;
2. a laboratory changes its cholesterol test, so every reading is 80 mg/dL higher: the
   inputs shift;
3. the link between the measurements and the disease changes: the inputs look normal, and
   only the accuracy, once the true diagnoses arrive, shows the problem;
4. the server slows down.

The traffic is simulated by drawing from patients that the model never saw in training.
The response times are invented numbers.

Run from the repository root::

    python topics/ch16_production_software/exercises/ex03_monitoring_design/solution.py
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ml_from_scratch import (
    LogisticRegression,
    Pipeline,
    SimpleImputer,
    StandardScaler,
    cross_val_score,
    load_heart_disease,
    train_test_split,
)
from ml_from_scratch.datasets import HEART_FEATURES


@dataclass(frozen=True)
class Signal:
    """One row of the design: what to watch, when to raise an alarm, what to do then."""

    name: str
    measure: str
    limit: float
    available: str
    action: str


DESIGN = (
    Signal(
        "input_drift",
        "largest change of a feature mean, in standard deviations of the training rows",
        0.5,
        "at once",
        "check the data source: units, device, form, or a new group of patients",
    ),
    Signal(
        "missing_values",
        "largest share of missing entries in one column",
        0.2,
        "at once",
        "repair the data feed; the imputer hides the gap but not the lost information",
    ),
    Signal(
        "prediction_drift",
        "change in the share of patients called sick",
        0.15,
        "at once",
        "look at the inputs first, then ask whether the patients really changed",
    ),
    Signal(
        "accuracy_drop",
        "cross-validation accuracy before release minus accuracy now",
        0.1,
        "weeks later, with the true diagnoses",
        "retrain if the drop lasts; also compare recall, since a missed patient costs most",
    ),
    Signal(
        "response_time",
        "95th percentile of the response time in milliseconds",
        200.0,
        "at once",
        "look at the server load; the model itself is not the problem",
    ),
)
LIMITS = {signal.name: signal.limit for signal in DESIGN}
RETRAINING_RULE = (
    "Retrain when the accuracy drop passes its limit in two windows in a row. One bad window of\n"
    "200 patients can be bad luck. An input alarm alone is a reason to investigate, not to\n"
    "retrain: a wrong unit has to be fixed at its source, not learned."
)


@dataclass(frozen=True)
class Alarm:
    """A signal that passed its limit."""

    signal: str
    value: float
    detail: str = ""


class HeartMonitor:
    """Compare each window of traffic with the training rows.

    Parameters
    ----------
    X_reference : ndarray
        Training rows, in raw units.
    positive_rate : float
        Share of patients the model called sick on data it had not seen.
    accuracy : float
        Cross-validation accuracy. Training accuracy would be too high, and the
        monitor would then report a drop on the first day.
    """

    def __init__(self, X_reference: np.ndarray, positive_rate: float, accuracy: float):
        self.mean = np.nanmean(X_reference, axis=0)
        self.std = np.nanstd(X_reference, axis=0)
        self.std[self.std == 0] = 1.0
        self.positive_rate = positive_rate
        self.accuracy = accuracy
        self.accuracy_alarms_in_a_row = 0

    def check(
        self,
        X: np.ndarray,
        predictions: np.ndarray,
        response_ms: np.ndarray,
        y_true: np.ndarray | None = None,
    ) -> list[Alarm]:
        """Return the alarms for one window. Pass ``y_true`` once the diagnoses are known."""
        if len(X) == 0:
            raise ValueError("a window needs at least one patient")
        alarms = []

        missing = np.isnan(X).mean(axis=0)
        if missing.max() > LIMITS["missing_values"]:
            column = HEART_FEATURES[int(missing.argmax())]
            alarms.append(Alarm("missing_values", float(missing.max()), column))

        # A column that is missing completely has no mean; the check above reports it.
        seen = missing < 1
        shift = np.zeros(X.shape[1])
        shift[seen] = np.abs(np.nanmean(X[:, seen], axis=0) - self.mean[seen]) / self.std[seen]
        if shift.max() > LIMITS["input_drift"]:
            column = HEART_FEATURES[int(shift.argmax())]
            alarms.append(Alarm("input_drift", float(shift.max()), column))

        rate_change = abs(float(np.mean(predictions == 1)) - self.positive_rate)
        if rate_change > LIMITS["prediction_drift"]:
            alarms.append(Alarm("prediction_drift", rate_change))

        slow = float(np.percentile(response_ms, 95))
        if slow > LIMITS["response_time"]:
            alarms.append(Alarm("response_time", slow))

        if y_true is not None:
            drop = self.accuracy - float(np.mean(predictions == y_true))
            if drop > LIMITS["accuracy_drop"]:
                self.accuracy_alarms_in_a_row += 1
                alarms.append(Alarm("accuracy_drop", drop))
            else:
                self.accuracy_alarms_in_a_row = 0
        return alarms

    @property
    def should_retrain(self) -> bool:
        """The retraining rule: two accuracy alarms in a row."""
        return self.accuracy_alarms_in_a_row >= 2


def load_heart_unique() -> tuple[np.ndarray, np.ndarray]:
    """The 302 different patients, in file order, with 1 = disease."""
    X, y = load_heart_disease()
    _, first = np.unique(np.column_stack([X, y]), axis=0, return_index=True)
    keep = np.sort(first)
    return X[keep], y[keep]


def make_pipeline() -> Pipeline:
    """The chapter 15 pipeline."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(learning_rate=0.1, n_iters=2000, penalty=None)),
        ]
    )


def deploy() -> tuple[Pipeline, HeartMonitor, np.ndarray, np.ndarray]:
    """Train the pipeline, set up its monitor, and return unseen patients for the traffic."""
    X, y = load_heart_unique()
    X_train, X_new, y_train, y_new = train_test_split(
        X, y, test_size=0.4, random_state=42, stratify=y
    )
    pipeline = make_pipeline().fit(X_train, y_train)
    accuracy = cross_val_score(make_pipeline(), X_train, y_train, cv=5, random_state=42).mean()
    rate = cross_val_score(
        make_pipeline(),
        X_train,
        y_train,
        cv=5,
        random_state=42,
        scoring=lambda model, X_test, y_test: float(np.mean(model.predict(X_test) == 1)),
    ).mean()
    return pipeline, HeartMonitor(X_train, float(rate), float(accuracy)), X_new, y_new


SITUATIONS = ("normal", "cholesterol test changed", "disease pattern changed", "slow server")


def make_window(
    situation: str, X_new: np.ndarray, y_new: np.ndarray, rng: np.random.Generator, size: int = 200
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw ``size`` patients with replacement and apply one situation: (X, y, response_ms)."""
    if situation not in SITUATIONS:
        raise ValueError(f"unknown situation {situation!r}")
    rows = rng.integers(0, len(y_new), size)
    X, y = X_new[rows].copy(), y_new[rows].copy()
    response_ms = rng.gamma(shape=4.0, scale=10.0, size=size)  # 40 ms on average
    if situation == "cholesterol test changed":
        X[:, HEART_FEATURES.index("chol")] += 80
    elif situation == "disease pattern changed":
        older = X[:, HEART_FEATURES.index("age")] > 55
        y[older] = 1 - y[older]  # for these patients the old rule is now wrong
    elif situation == "slow server":
        response_ms *= 10
    return X, y, response_ms


def main() -> None:
    print("Chapter 16, Exercise 3: monitoring design for the heart disease pipeline\n")
    for signal in DESIGN:
        print(f"{signal.name} (limit {signal.limit:g}, known {signal.available})")
        print(f"    measure: {signal.measure}\n    action:  {signal.action}")
    print(f"\n{RETRAINING_RULE}")

    pipeline, monitor, X_new, y_new = deploy()
    print(
        f"\nReference: accuracy {monitor.accuracy:.3f}, "
        f"{monitor.positive_rate:.1%} of patients called sick"
    )
    rng = np.random.default_rng(0)
    for situation in SITUATIONS:
        print(f"\nSituation: {situation}")
        for window in (1, 2):
            X, y, response_ms = make_window(situation, X_new, y_new, rng)
            alarms = monitor.check(X, pipeline.predict(X), response_ms, y_true=y)
            text = "; ".join(f"{a.signal} {a.value:.2f} {a.detail}".strip() for a in alarms)
            print(f"  window {window}: {text or 'no alarm'}")
        print(f"  retrain: {'yes' if monitor.should_retrain else 'no'}")
        monitor.accuracy_alarms_in_a_row = 0  # each situation starts fresh


if __name__ == "__main__":
    main()
