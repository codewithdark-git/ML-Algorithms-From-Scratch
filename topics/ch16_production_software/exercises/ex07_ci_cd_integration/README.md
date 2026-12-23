# Exercise 16.7: CI/CD Integration

**Chapter:** 16 - Production Software
**Difficulty:** Hard (repository extra)
**Path:** `topics/ch16_production_software/exercises/ex07_ci_cd_integration`

---

## Task Description

This exercise is not in the book. Write a script that runs these checks for the heart disease
pipeline of Chapter 15 in order, and stops at the first failure:

1. code style, 2. tests, 3. training, 4. a minimum accuracy, 5. saving and loading the model,
6. a few unusual inputs.

Then write a GitHub Actions file, which makes GitHub run the same checks each time you push a
change. The data are the unique rows of `data/raw/heart.csv`, with 1 = disease.

---

## Learning Objectives

- Order checks so that the fast and basic ones fail first.
- Report failure to other programs through the exit code.
- Test the checks themselves: each must fail when something is wrong.

---

## Starter Guide

The training stage and the pipeline are provided. You write:

1. `run_stages`: run in order, stop at the first exception.
2. `quality`, `save_and_load` and `unusual_inputs`.
3. Two stages in front that call `ruff` and `pytest` with `subprocess.run`.
4. The GitHub Actions file.

### Run Commands

```bash
# Run your attempt
python scripts/run_exercise.py --chapter 16 --exercise 7 --variant starter

# Run the reference solution
python scripts/run_exercise.py --chapter 16 --exercise 7 --variant solution

# Run the tests (add -m "not slow" for the quick ones only)
python -m pytest topics/ch16_production_software/exercises/ex07_ci_cd_integration/test_ch16_ex07_ci_cd_integration.py -v
```

The style and test stages need the development tools: `python -m pip install -e ".[dev]"`.
The solution writes to `build/ch16_ex07/`. It does not change this repository's own workflow.

---

## Acceptance Criteria

The tests check that:

- the run stops at the first failure, and later stages do not run;
- the model stages pass on the heart data;
- the accuracy check rejects a model trained on shuffled labels;
- the input check catches a model that returns nan;
- the script exits with code 1 after a failure;
- the GitHub Actions file is valid YAML and names a script that exists.

---

## Common Pitfalls

- Catching an exception and carrying on. A check that crashed has not passed.
- Using the test set for the accuracy check. If every change has to pass it, you tune to it.
- Forgetting the exit code. GitHub would then show a green mark after a failure.

---

## Further Exploration

- Compare the new model with the last saved one instead of a fixed limit.
- Run the checks on two Python versions with a matrix in the GitHub Actions file.
