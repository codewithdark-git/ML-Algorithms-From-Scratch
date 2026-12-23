"""Solution for Chapter 16, Exercise 4: Project Reorganization.

Moves the logistic regression of Chapter 7 into the directory layout of this chapter.
``create_project`` writes a small, complete project:

    heart_disease_project/
    |-- data/raw/heart.csv               the file as downloaded, never changed
    |-- data/processed/heart_clean.csv   written by the cleaning code
    |-- src/preprocessing/cleaning.py    raw file -> clean file (unique rows, 1 = disease)
    |-- src/preprocessing/scaling.py
    |-- src/models/logistic_regression.py    the from-scratch model
    |-- src/models/registry.py           turns the configuration into a model
    |-- src/pipelines/training.py        clean, split, scale, fit, score
    |-- src/evaluation/metrics.py
    |-- configs/train.yaml               every setting, no code
    |-- scripts/train.py                 the command-line entry point
    |-- tests/                           tests of the model and of the cleaning code
    `-- notebooks/, README.md, requirements.txt

The script then trains from the command line, changes one line of the configuration to
switch to scikit-learn, trains again, and runs the project's own tests.

Run from the repository root (writes to ``build/ch16_ex04/``)::

    python topics/ch16_production_software/exercises/ex04_project_reorganization/solution.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
RAW_DATA = REPO_ROOT / "data" / "raw" / "heart.csv"
PROJECT_DIR = Path("build") / "ch16_ex04" / "heart_disease_project"

DIRECTORIES = (
    "data/raw",
    "data/processed",
    "src/preprocessing",
    "src/models",
    "src/pipelines",
    "src/evaluation",
    "notebooks",
    "tests",
    "configs",
    "scripts",
)

# The files of the project: path -> content.
FILES: dict[str, str] = {}

FILES[
    "src/preprocessing/cleaning.py"
] = '''"""Raw file -> clean file. The raw file is only read, never written."""

from pathlib import Path

import numpy as np


def clean(raw_path: Path, processed_path: Path) -> None:
    """Drop repeated patients and recode ``target`` so that 1 = disease."""
    with open(raw_path, encoding="utf-8-sig") as file:
        header = file.readline().strip()
    if header.split(",")[-1] != "target":
        raise ValueError(f"{raw_path}: the last column must be 'target'")
    table = np.loadtxt(raw_path, delimiter=",", skiprows=1, ndmin=2, encoding="utf-8-sig")
    table[:, -1] = 1 - table[:, -1]  # this copy stores 1 = healthy; make 1 = disease
    _, first = np.unique(table, axis=0, return_index=True)
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        processed_path, table[np.sort(first)], delimiter=",", header=header, comments="", fmt="%g"
    )


def load_processed(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Features and labels of the clean file."""
    table = np.loadtxt(path, delimiter=",", skiprows=1)
    return table[:, :-1], table[:, -1].astype(int)
'''

FILES["src/preprocessing/scaling.py"] = '''"""Feature scaling."""

import numpy as np


class StandardScaler:
    """Mean 0 and standard deviation 1, learned from the training rows."""

    def fit(self, X: np.ndarray) -> "StandardScaler":
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.scale_
'''

FILES[
    "src/models/logistic_regression.py"
] = '''"""Logistic regression from scratch, trained by gradient descent."""

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


class LogisticRegression:
    """Binary classifier for labels 0 and 1."""

    def __init__(self, learning_rate: float = 0.1, n_iters: int = 2000):
        self.learning_rate = learning_rate
        self.n_iters = n_iters

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegression":
        n_samples, n_features = X.shape
        self.coef_ = np.zeros(n_features)
        self.intercept_ = 0.0
        for _ in range(self.n_iters):
            error = sigmoid(X @ self.coef_ + self.intercept_) - y
            self.coef_ -= self.learning_rate * (X.T @ error) / n_samples
            self.intercept_ -= self.learning_rate * error.mean()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = sigmoid(X @ self.coef_ + self.intercept_)
        return np.column_stack([1 - p, p])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
'''

FILES["src/models/registry.py"] = '''"""The only place that knows which implementations exist."""

from typing import Any

from src.models.logistic_regression import LogisticRegression


def make_model(config: dict[str, Any]) -> Any:
    """Build the model described by the ``model`` section of a configuration file."""
    implementation = config["implementation"]
    if implementation == "from_scratch":
        return LogisticRegression(config["learning_rate"], config["n_iters"])
    if implementation == "sklearn":
        from sklearn.linear_model import LogisticRegression as SklearnLR

        return SklearnLR(C=1e6, max_iter=1000)  # almost no penalty, like our model
    raise ValueError(f"unknown implementation {implementation!r}; use from_scratch or sklearn")
'''

FILES["src/evaluation/metrics.py"] = '''"""Evaluation metrics. The positive class is 1 (disease)."""

import numpy as np


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred))


def recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Share of the sick patients that the model found."""
    return float(np.mean(y_pred[y_true == 1] == 1))
'''

FILES[
    "src/pipelines/training.py"
] = '''"""The complete workflow: clean, split, scale, fit, score."""

from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation.metrics import accuracy, recall
from src.models.registry import make_model
from src.preprocessing.cleaning import clean, load_processed
from src.preprocessing.scaling import StandardScaler


def train(config: dict[str, Any], root: Path) -> dict[str, float]:
    """Run one experiment and return its test metrics."""
    data = config["data"]
    clean(root / data["raw"], root / data["processed"])
    X, y = load_processed(root / data["processed"])

    order = np.random.default_rng(data["random_state"]).permutation(len(y))
    n_test = int(len(y) * data["test_size"])
    test, rest = order[:n_test], order[n_test:]

    scaler = StandardScaler().fit(X[rest])
    model = make_model(config["model"]).fit(scaler.transform(X[rest]), y[rest])
    predicted = model.predict(scaler.transform(X[test]))
    return {
        "n_train": len(rest),
        "n_test": len(test),
        "accuracy": accuracy(y[test], predicted),
        "recall": recall(y[test], predicted),
    }
'''

FILES["configs/train.yaml"] = """data:
  raw: data/raw/heart.csv
  processed: data/processed/heart_clean.csv
  test_size: 0.2
  random_state: 42
model:
  implementation: from_scratch
  learning_rate: 0.1
  n_iters: 2000
"""

FILES["scripts/train.py"] = '''"""Train and score the model described by a configuration file.

    python scripts/train.py --config configs/train.yaml
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipelines.training import train  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="configs/train.yaml")
args = parser.parse_args()
config = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
print(json.dumps(train(config, ROOT)))
'''

FILES["tests/test_logistic_regression.py"] = """import numpy as np

from src.models.logistic_regression import LogisticRegression, sigmoid


def test_sigmoid_at_zero_and_far_out():
    np.testing.assert_allclose(sigmoid(np.array([-1000.0, 0.0, 1000.0])), [0, 0.5, 1], atol=1e-12)


def test_weights_match_sklearn():
    from sklearn.linear_model import LogisticRegression as SklearnLR

    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 2))
    y = (X[:, 0] - X[:, 1] + rng.standard_normal(200) > 0).astype(int)
    ours = LogisticRegression(learning_rate=0.5, n_iters=3000).fit(X, y)
    library = SklearnLR(C=1e8, tol=1e-10, max_iter=1000).fit(X, y)
    np.testing.assert_allclose(ours.coef_, library.coef_[0], atol=1e-3)
"""

FILES["tests/test_cleaning.py"] = """from src.preprocessing.cleaning import clean, load_processed


def test_repeats_are_dropped_and_labels_recoded(tmp_path):
    raw = tmp_path / "raw.csv"
    text = "age,target\\n50,1\\n50,1\\n61,0\\n"
    raw.write_text(text)
    clean(raw, tmp_path / "clean.csv")
    X, y = load_processed(tmp_path / "clean.csv")
    assert X.ravel().tolist() == [50, 61]
    assert y.tolist() == [0, 1]  # 1 = disease
    assert raw.read_text() == text  # the raw file is untouched
"""

FILES["pytest.ini"] = """[pytest]
testpaths = tests
pythonpath = .
"""
FILES["requirements.txt"] = "numpy\nscikit-learn\npyyaml\npytest\n"
FILES["notebooks/README.md"] = "Exploration only. Nothing in `src/` may depend on a notebook.\n"
FILES["README.md"] = """# Heart disease project

    python scripts/train.py --config configs/train.yaml
    python -m pytest

- `data/raw` is read-only. `src/preprocessing/cleaning.py` writes `data/processed`.
- To switch the model, change `implementation` in `configs/train.yaml` to `sklearn`.
"""


def create_project(root: Path) -> list[Path]:
    """Create every missing folder and file. Existing files are kept, so your edits survive."""
    root = Path(root)
    for directory in DIRECTORIES:
        (root / directory).mkdir(parents=True, exist_ok=True)
    created = []
    for name, content in FILES.items():
        path = root / name
        if not path.exists():
            path.write_text(content, encoding="utf-8")
            created.append(path)
    raw = root / "data" / "raw" / "heart.csv"
    if not raw.exists():
        shutil.copyfile(RAW_DATA, raw)
        created.append(raw)
    return created


def run_in_project(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run Python inside the project, as a user of the project would."""
    # Ignore the surrounding repository's settings, so the project stands on its own.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "PYTHONPATH"))}
    return subprocess.run(
        [sys.executable, *args], cwd=root, env=env, capture_output=True, text=True, check=False
    )


def train(root: Path, config: str) -> dict[str, float]:
    """Call the project's training script and read the metrics it prints."""
    result = run_in_project(root, "scripts/train.py", "--config", config)
    if result.returncode != 0:
        raise RuntimeError(result.stderr)
    return json.loads(result.stdout)


def switch_implementation(root: Path, new_config: str = "configs/train_sklearn.yaml") -> str:
    """Copy the configuration and change one line of it: the implementation."""
    text = (root / "configs" / "train.yaml").read_text(encoding="utf-8")
    old, new = "implementation: from_scratch", "implementation: sklearn"
    if text.count(old) != 1:
        raise ValueError(f"expected exactly one line {old!r} in configs/train.yaml")
    (root / new_config).write_text(text.replace(old, new), encoding="utf-8")
    return new_config


def main() -> None:
    print("Chapter 16, Exercise 4: project reorganization")
    created = create_project(PROJECT_DIR)
    print(f"\n{PROJECT_DIR.as_posix()}: {len(created)} files created")
    for path in sorted(p for p in PROJECT_DIR.rglob("*") if p.is_file()):
        relative = path.relative_to(PROJECT_DIR)
        if not {"__pycache__", ".pytest_cache"} & set(relative.parts):
            print(f"  {relative.as_posix()}")

    print("\npython scripts/train.py --config configs/train.yaml")
    print(f"  {train(PROJECT_DIR, 'configs/train.yaml')}")
    config = switch_implementation(PROJECT_DIR)
    print(f"python scripts/train.py --config {config}   (one line changed, no code)")
    print(f"  {train(PROJECT_DIR, config)}")

    tests = run_in_project(PROJECT_DIR, "-m", "pytest", "-q")
    print(f"python -m pytest\n  {tests.stdout.strip().splitlines()[-1]}")
    if tests.returncode != 0:
        raise RuntimeError(tests.stdout)


if __name__ == "__main__":
    main()
