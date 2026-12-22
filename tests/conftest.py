"""Shared setup for the package tests: headless figures and small datasets."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("MPLBACKEND", "Agg")


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def linear_data() -> tuple[np.ndarray, np.ndarray]:
    """Standardized features and a target with known weights [2, -1, 0.5], intercept 3."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 3))
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    y = 3.0 + X @ np.array([2.0, -1.0, 0.5]) + rng.normal(scale=0.1, size=120)
    return X, y


@pytest.fixture(scope="session")
def binary_data() -> tuple[np.ndarray, np.ndarray]:
    """Two overlapping classes, so that no model reaches a perfect fit by accident."""
    rng = np.random.default_rng(1)
    y = np.repeat([0, 1], 60)
    X = rng.normal(size=(120, 2)) + 1.5 * y[:, None]
    return X, y


@pytest.fixture(scope="session")
def three_blobs() -> tuple[np.ndarray, np.ndarray]:
    """Three clearly separated clusters."""
    rng = np.random.default_rng(2)
    centers = np.array([[0.0, 0.0], [8.0, 0.0], [0.0, 8.0]])
    y = np.repeat(np.arange(3), 40)
    return centers[y] + rng.normal(scale=0.7, size=(120, 2)), y
