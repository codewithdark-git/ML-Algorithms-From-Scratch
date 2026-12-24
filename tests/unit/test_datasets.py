import csv

import numpy as np
import pytest

from ml_from_scratch import (
    load_heart_disease,
    make_blobs,
    make_classification,
    make_regression,
)


def test_heart_target_is_one_for_disease(repo_root, monkeypatch) -> None:
    """The raw file stores 1 = healthy; the loader must return 1 = disease."""
    monkeypatch.chdir(repo_root)
    with open(repo_root / "data" / "raw" / "heart.csv", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    raw_target = np.array([int(row["target"]) for row in rows])
    oldpeak = np.array([float(row["oldpeak"]) for row in rows])

    X, y = load_heart_disease()
    assert X.shape == (1025, 13)
    np.testing.assert_array_equal(y, 1 - raw_target)
    assert int(y.sum()) == 499
    assert oldpeak[y == 1].mean() > oldpeak[y == 0].mean()  # ST depression goes with disease


@pytest.mark.parametrize("maker", [make_regression, make_classification, make_blobs])
def test_generators_are_seeded(maker) -> None:
    first, second, other = (maker(n_samples=31, random_state=seed) for seed in (0, 0, 1))
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])
    assert not np.array_equal(first[0], other[0])
    assert len(first[0]) == len(first[1]) == 31
