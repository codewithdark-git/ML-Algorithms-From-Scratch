# ML Algorithms From Scratch

Companion code for *Building Machine Learning Algorithms from First Principles*:
NumPy implementations of the book's algorithms, chapter notebooks, and 89
exercises with starters, solutions and tests.

## Install

You need Python 3.10 or newer. These are the steps of the book's *Getting
Started* pages.

**1. Download the repository.**

```bash
git clone https://github.com/codewithdark-git/ML-Algorithms-From-Scratch.git
cd ML-Algorithms-From-Scratch
```

**2. Create a virtual environment, then activate it.** Activate it again in
every new terminal.

```bash
python -m venv .venv
source .venv/bin/activate        # macOS and Linux
.venv\Scripts\Activate.ps1       # Windows PowerShell
```

**3. Install the packages.**

```bash
python -m pip install -e ".[dev]"
```

To check the setup, run `python -m pytest tests`. It takes a few minutes and
should report no failures.

Exercise 14.6 also uses PyTorch, which is a large download. Install it when you
get there: `python -m pip install -e ".[pinn]"`.

Run every command and listing from the repository root, so that paths such as
`data/raw/heart.csv` resolve.

## Quick start

```python
import numpy as np

from ml_from_scratch import LinearRegression

X = np.array([[1.0], [2.0], [3.0]])
y = np.array([3.0, 5.0, 7.0])

model = LinearRegression(learning_rate=0.1, n_iters=2000).fit(X, y)
print(model.predict(np.array([[4.0]])))  # about 9
```

Not sure where to start? Take the self-check from Chapter 2:

```bash
python scripts/self_assess.py
```

## Work through an exercise

```bash
# See what is available
python scripts/list_exercises.py --chapter 3

# Edit the TODOs in starter.py, then run it
python scripts/run_exercise.py --chapter 3 --exercise 1 --variant starter

# Compare with the reference solution
python scripts/run_exercise.py --chapter 3 --exercise 1 --variant solution

# Run the exercise's tests (they check solution.py)
python -m pytest topics/ch03_gradient_descent/exercises/ex01_unified_optimizer
```

The 89 exercises cover Chapters 3 to 16: 84 come from the book, and Exercise 7
of Chapters 8, 9, 14, 15 and 16 is a repository extra.
[docs/LEARNING_PATHS.md](docs/LEARNING_PATHS.md) shows which chapters build on
which.

## Layout

```text
src/ml_from_scratch/chNN_topic/   The maintained code and notebooks for a chapter
topics/chNN_topic/exercises/      README, starter, solution and test per exercise
tests/                            Unit, invariant, scikit-learn parity and smoke tests
scripts/                          Command-line helpers (see below)
data/raw/heart.csv                The heart disease data used in the book
figures/generated/                Plots written by the exercise solutions (not in Git)
docs/                             Learning paths
```

| Chapter | Topic | Main names in `ml_from_scratch` |
|---|---|---|
| 2 | Prerequisites | notebooks only |
| 3 | Gradient descent | `gradient_descent`, `MomentumOptimizer` |
| 4 | Linear regression | `LinearRegression` |
| 5 | Multiple and polynomial regression | `StandardScaler`, `PolynomialFeatures`, `train_test_split` |
| 6 | Regularized regression | `RidgeRegression`, `LassoRegression`, `ElasticNetRegression` |
| 7 | Logistic regression | `LogisticRegression` |
| 8 | Naive Bayes | `GaussianNB`, `MultinomialNB`, `BernoulliNB` |
| 9 | Support vector machines | `LinearSVM`, `KernelSVM` |
| 10 | Decision trees | `DecisionTreeClassifier`, `DecisionTreeRegressor` |
| 11 | K-means | `KMeans` |
| 12 | Gaussian mixtures | `GaussianMixture` |
| 13 | Neural networks | `MLPClassifier`, `MLPRegressor` |
| 14 | Physics-informed networks | `PINNBase`, `PoissonEquation1D`, `HeatEquation1D` |
| 15 | Pipelines | `Pipeline`, `cross_val_score`, `StratifiedKFold` |
| 16 | Production | `ModelMonitor`, `ModelSerializer`, `ExperimentTracker` |

In `data/raw/heart.csv`, `target = 1` means *no* disease. The book, the
exercises and `load_heart_disease()` recode it so that 1 means disease.

## Scripts

Each script has a `--help` option.

| Script | What it does |
|---|---|
| `list_exercises.py` | Lists the exercises |
| `run_exercise.py` | Runs one starter or solution |
| `self_assess.py` | Recommends a learning path |
| `beginner_tour.py` | Walks through five starter exercises |
| `algorithm_comparison.py` | Compares the models on one dataset |
| `production_demo.py` | Trains, checks, saves and monitors one model |
| `regenerate_figures.py` | Rebuilds the plots in `figures/generated/` |
| `new_exercise.py` | Creates the files for a new exercise |
| `check_exercise_coverage.py` | Checks that all 89 exercises are complete |
| `check_book_routes.py` | Checks the code paths printed in the manuscript (authors only) |

## Test and lint

```bash
python -m pytest -m "not slow"    # quick checks
python -m pytest                  # everything, including the slow tests
ruff check .
mypy src/
```

## Contributing

- Put algorithm code in `src/ml_from_scratch/`; exercises import it.
- Seed all randomness with `numpy.random.default_rng(random_state)`.
- In an exercise test, use the `solution` and `starter` fixtures from
  `topics/conftest.py`. Do not write `from solution import ...`: Python would
  reuse the first `solution.py` it loaded for every exercise.
- Run the commands above before you open a pull request.

## License

MIT; see [LICENSE](LICENSE). The heart disease data has its own license, given in
[data/README.md](data/README.md).
