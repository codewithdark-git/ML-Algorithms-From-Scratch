"""Shared pytest fixtures for the exercise tests under ``topics/``.

Every exercise directory has its own ``solution.py``. Importing them with
``from solution import ...`` would let Python cache the first one it finds and
silently hand the same module to every later test, so the fixtures here load
each file by path under a unique module name instead.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest

os.environ.setdefault("MPLBACKEND", "Agg")

TOPICS_DIR = Path(__file__).resolve().parent


def load_exercise_module(path: Path) -> ModuleType:
    """Import ``path`` under a module name unique to its exercise directory."""
    path = Path(path).resolve()
    relative = path.relative_to(TOPICS_DIR).with_suffix("")
    name = "_exercise_" + "_".join(relative.parts)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def solution(request: pytest.FixtureRequest) -> ModuleType:
    """The ``solution.py`` that sits next to the requesting test file."""
    return load_exercise_module(Path(request.path).parent / "solution.py")


@pytest.fixture(scope="module")
def starter(request: pytest.FixtureRequest) -> ModuleType:
    """The ``starter.py`` that sits next to the requesting test file."""
    return load_exercise_module(Path(request.path).parent / "starter.py")


@pytest.fixture(autouse=True)
def _isolated_workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Run each exercise test in a temporary directory with a headless backend.

    Solutions write figures to ``figures/generated/`` relative to the working
    directory; running in ``tmp_path`` keeps the checkout clean.
    """
    monkeypatch.chdir(tmp_path)
    yield
    if "matplotlib.pyplot" in sys.modules:
        sys.modules["matplotlib.pyplot"].close("all")
