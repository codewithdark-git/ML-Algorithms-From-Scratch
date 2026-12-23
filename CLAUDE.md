# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Setup

### Installation
```bash
python -m pip install -e ".[dev]"
```

### Running Tests
```bash
# Run all tests (add -m "not slow" for the quick ones)
pytest

# Run specific test suite
pytest tests/unit/
pytest tests/smoke/
pytest topics/

# Run exercise-specific tests
python scripts/run_exercise.py --chapter 3 --exercise 1 --variant solution
pytest topics/ch03_gradient_descent/exercises/ex01_unified_optimizer/
```

### Linting and Type Checking
```bash
# Lint
ruff check .

# Apply the automatic fixes
ruff check --fix .

# Type checking
mypy src/
```

## Project Structure

### Core Implementation
- `src/ml_from_scratch/` - Maintained algorithm implementations
  - One folder per chapter (`chNN_topic/`), with its code and `notebooks/`
  - Public names are imported from the package root: `from ml_from_scratch import KMeans`
  - Shared code in `_estimator.py`, `datasets/`, `metrics/` and `utils/`;
    `validation.py` and `randomness.py` live in `ch03_gradient_descent/`

### Exercise Organization
- `topics/chXX_topic/` - Chapter-specific topic directories
  - `topics/chXX_topic/exercises/exNN_slug/` - Individual exercise directories
    - `starter.py` - Starting point with TODOs
    - `solution.py` - Complete, tested solution
    - `test_chNN_exNN_slug.py` - Focused tests, using the `solution` and `starter`
      fixtures of `topics/conftest.py` (never `from solution import ...`)
    - `README.md` - Exercise description, learning objectives, run commands

### Supporting Directories
- `scripts/` - Helper scripts for exercise management
  - `list_exercises.py` - List all exercises
  - `run_exercise.py` - Run starter/solution variants
  - `new_exercise.py` - Create the files for a new exercise
  - `check_exercise_coverage.py` - Verify all 89 exercises are present (84 from the
    book, 5 repository extras: Exercise 7 of Chapters 8, 9, 14, 15 and 16)
  - `check_book_routes.py` - Validate manuscript code references
  - `regenerate_figures.py` - Generate plots by running the exercise solutions
  - `self_assess.py`, `beginner_tour.py`, `algorithm_comparison.py`,
    `production_demo.py` - Entry points for readers
- `tests/` - Test suites
  - `unit/` - Mathematical kernel tests
  - `invariants/` - Property tests
  - `parity/` - scikit-learn comparison tests
  - `smoke/` - Scripts, public names and exercise folders
- `docs/` - Documentation
  - `LEARNING_PATHS.md` - Reading paths and chapter dependencies
  - Setup and contribution notes are in `README.md`, data notes in `data/README.md`
- `data/` - Datasets
  - `raw/heart.csv` - The heart disease data (committed). Its `target` is reversed;
    recode with `data['target'] = 1 - data['target']` right after loading
- `figures/generated/`, `build/` - Written by solutions and scripts (not committed)

## Key Conventions

### Algorithm API
All estimators follow a consistent interface:
- `fit(X, y=None) -> self`
- `predict(X) -> predictions or labels`
- `predict_proba(X) -> probabilities (when applicable)`
- `fit_predict(X) -> labels (for clustering)`
- `score(X, y=None) -> metric score`

### Randomness Control
- Use `numpy.random.default_rng(random_state)` for all stochastic operations
- Document seeds in all exercises and examples
- Never shuffle X and y independently

### Notebooks
- Notebooks should be thin: explain, visualize, and call maintained modules
- Not contain core algorithm logic (that belongs in src/)
- Execute from clean checkout when optional dependencies are installed
- Valid JSON format

## Common Commands

### Exercise Management
```bash
# List all exercises
python scripts/list_exercises.py

# Run exercise starter
python scripts/run_exercise.py --chapter 3 --exercise 1 --variant starter

# Run exercise solution
python scripts/run_exercise.py --chapter 3 --exercise 1 --variant solution

# Check exercise coverage
python scripts/check_exercise_coverage.py

# Validate book routes
python scripts/check_book_routes.py

# Regenerate figures
python scripts/regenerate_figures.py
```

### Development Workflow
```bash
# Install development dependencies
pip install -e '.[dev]'

# Run linter
ruff check .

# Apply the automatic lint fixes
ruff check --fix .

# Run type checker
mypy src/

# Run full test suite
pytest

# Run exercise tests specifically
pytest topics/
```

## Algorithm Organization

The repository maintains one implementation per algorithm in `src/ml_from_scratch/`:
- Optimization: `ch03_gradient_descent/optimization.py`
- Linear regression: `ch04_linear_regression/linear_regression.py`
- Scaling, imputation, polynomial features: `ch05_multiple_polynomial_regression/preprocessing.py`
- Ridge, lasso, elastic net: `ch06_regularized_regression/regularized_regression.py`
- Logistic regression: `ch07_logistic_regression/logistic_regression.py`
- Naive Bayes: `ch08_naive_bayes/naive_bayes.py`
- SVM: `ch09_svm/svm.py`
- Decision trees: `ch10_decision_trees/trees.py`
- K-means: `ch11_kmeans_clustering/clustering.py`
- Gaussian mixtures: `ch12_gaussian_mixture/clustering.py`
- Neural networks: `ch13_neural_networks/neural_networks.py`
- Physics-informed networks: `ch14_pinn/pinn.py`
- Pipelines: `ch15_pipelines_production/pipeline.py`
- Production tools: `ch16_production_software/production.py`

Exercises import from these maintained modules rather than duplicating implementations.

## Exercise Standards

Each exercise follows this structure:
1. **README.md** - Complete description with:
   - Chapter, exercise number, name, difficulty
   - Learning objectives (observable skills)
   - Complete task description from manuscript
   - Starter guide (explains TODOs without revealing solution)
   - Exact run commands
   - Acceptance criteria (numerical tolerances, required outputs)
   - Common pitfalls to avoid
   - Further exploration (optional, clearly labeled)

2. **Starter** - Runs far enough to expose TODOs, includes:
   - Focused TODO markers (not empty files)
   - Small deterministic data or documented loader
   - Actionable errors for missing prerequisites

3. **Solution** - Complete, readable, tested implementation that:
   - Reuses maintained modules from src/
   - Explains non-obvious mathematical choices
   - Preserves intended difficulty (doesn't trivialize with library calls unless comparison is the task)
   - Reports actual results (not manuscript expectations)

4. **Tests** - Each solution has:
   - At least one focused correctness test
   - One relevant edge case or invariant test
   - For stochastic tests: fixed seeds with tolerant assertions
   - For plotting tests: data/metric validation + file generation check
   - For performance tests: hardware-tolerant checks with environment recording

## Quality Gates

Before considering work complete:
1. All 89 exercises present exactly once (84 from the book, 5 repository extras)
2. Every exercise has documented starter, solution, and passing tests
3. Linting and type checks pass
4. At least one representative solution from each topic executes successfully
5. All notebooks are valid JSON and representative ones execute
6. All active manuscript code routes resolve
7. Representative figures regenerate correctly from scripts
8. Book compiles cleanly after any route/code-snippet edits
9. No credentials or private data committed
10. Dependency groups documented (core vs optional heavyweight)

This structure allows learners to progress naturally from book equations → tested implementation → runnable example → guided starter → complete solution → clear verification without encountering duplicated logic, missing routes, or insecure access.