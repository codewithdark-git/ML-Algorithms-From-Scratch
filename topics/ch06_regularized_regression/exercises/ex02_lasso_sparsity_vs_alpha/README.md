# Exercise 2: Lasso Sparsity vs Alpha

**Chapter:** 6 - Regularized Regression  
**Difficulty:** Easy  
**Path:** `topics/ch06_regularized_regression/exercises/ex02_lasso_sparsity_vs_alpha`

## Task Description

Use the chapter's sparse dataset with 20 features, 3 of them informative. Fit Lasso models for 20
log-spaced lambda values from 0.01 to 10.0. For each lambda, count the coefficients larger than
0.01 in magnitude, then plot the count against lambda. At what lambda does Lasso correctly find
that only 3 features are active?

### Notation

For Lasso the repository, scikit-learn and the book share one scale, so `alpha` is the book's lambda.

## Learning Objectives

- Trace how the L1 penalty removes features
- Tell the right number of features apart from the right features
- See that the surviving weights are shrunk as well

## Starter Guide

`starter.py` runs from the start. It prints what it has and stops at the first unfinished step.
Provided: the chapter's data and the plot. You write:

1. `lasso_path`: coefficients for every strength
2. `count_active`: how many exceed 0.01
3. `alphas_recovering`: the strengths whose active set is exactly the informative one

Reuse the classes in `ml_from_scratch` that the starter imports.

### Run Commands

Run these from the repository root.

```bash
python scripts/run_exercise.py --chapter 6 --exercise 2 --variant starter
python scripts/run_exercise.py --chapter 6 --exercise 2 --variant solution
python -m pytest topics/ch06_regularized_regression/exercises/ex02_lasso_sparsity_vs_alpha/test_ch06_ex02_lasso_sparsity_vs_alpha.py -v
```

The tests check `solution.py` and that the unfinished starter runs.

## Acceptance Criteria

- [ ] The count falls from 18 at 0.01 to 1 at 10
- [ ] Only the three informative features stay above 0.01 from about 0.38 to 4.83
- [ ] `figures/generated/lasso_sparsity_vs_alpha.png` is written

## Common Pitfalls

- Fitting raw features: the same penalty then treats features with different spreads differently
- Stopping at "the count is 3" without checking which three
- Taking the largest strength that keeps 3 features: the remaining weights are then far too small

## Further Exploration

Optional:

- Compare with scikit-learn's `Lasso`, which uses the same objective
- Refit ordinary least squares on the selected features to undo the shrinkage
