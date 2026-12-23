# Exercise 15.6: Hyperparameter Search

**Chapter:** 15 - Pipelines and Production
**Difficulty:** Hard
**Path:** `topics/ch15_pipelines_production/exercises/ex06_hyperparameter_search`

---

## Task Description

Build a small hyperparameter search function. It should try several combinations of model
hyperparameters, for example different learning rates and regularization strengths for
logistic regression. Evaluate each combination with cross-validation on the training set only,
and pick the one with the best mean cross-validation accuracy. Then report one final test-set
score for that combination, computed once and not used for selection.

The data are the 302 different patients in `data/raw/heart.csv` (the file has 1,025 rows,
but most are repeats), with 1 = disease. Chapter 7 explains the label coding. The split
is the chapter's: 242 training and 60 test patients.

---

## Learning Objectives

- Loop over every combination of a parameter grid.
- Keep the test set out of every decision.
- Judge the winner: is its lead larger than the spread between folds?

---

## Starter Guide

The data, the pipeline and cross-validation are provided. You write:

1. `grid_search`: build each combination with `itertools.product`, score it with the same
   folds, and refit the best one on all training rows.
2. In `main`: print the test accuracy, once.

### Run Commands

```bash
# Run your attempt
python scripts/run_exercise.py --chapter 15 --exercise 6 --variant starter

# Run the reference solution
python scripts/run_exercise.py --chapter 15 --exercise 6 --variant solution

# Run the tests (add -m "not slow" for the quick ones only)
python -m pytest topics/ch15_pipelines_production/exercises/ex06_hyperparameter_search/test_ch15_ex06_hyperparameter_search.py -v
```

The reference grid has 20 combinations. The best one in our run was learning rate 0.01 with
`C=0.01`: 0.8222 in cross-validation and 0.8333 on the test set.

---

## Acceptance Criteria

The tests check that:

- every combination is scored exactly once;
- the best score is the maximum of the table and equals a separate run with those settings;
- the final model is fitted on all training rows;
- a model that records its input never meets a row from outside the training set;
- on a tie the first combination wins, and an empty grid raises `ValueError`.

---

## Common Pitfalls

- Scoring combinations on different folds, which adds noise to the comparison.
- Printing the test score inside the loop. Once you have seen it, it influences you.
- Reading a strong penalty and a large learning rate separately. At `C=0.001` and rate 0.5 the penalty makes gradient descent diverge.

---

## Further Exploration

- Add the imputer strategy or a tree's `max_depth` to the grid. The function does not need to change.
- Replace the grid with 20 random combinations and compare the best scores.
