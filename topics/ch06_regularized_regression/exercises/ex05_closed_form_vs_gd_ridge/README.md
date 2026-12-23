# Exercise 5: Closed-Form vs Gradient Descent for Ridge

**Chapter:** 6 - Regularized Regression  
**Difficulty:** Medium  
**Path:** `topics/ch06_regularized_regression/exercises/ex05_closed_form_vs_gd_ridge`

## Task Description

Run the closed-form Ridge solver and gradient descent on the same data with the same strength, and
run enough steps for gradient descent to converge. Compare the learned coefficients and compute
their largest absolute difference. Which method is faster? Which is more accurate? Repeat on a
large dataset of 10,000 samples.

The book's `fit_ridge_closed()` is `RidgeRegression.fit_normal_equation()` here, and its `fit()` with
`regularization='ridge'` is `RidgeRegression.fit()`. Both take the same `alpha`.

### Notation

In the book the Ridge cost is `||Xw - y||^2 / (2m) + lambda ||w||^2`. `RidgeRegression` follows
scikit-learn and minimizes `||Xw - y||^2 + alpha ||w||^2`, so `alpha = 2 m lambda`, where m is the
number of training samples.

## Learning Objectives

- Verify an iterative solver against an exact one
- Measure accuracy with the gradient at the solution
- Compare running costs for different data sizes

## Starter Guide

`starter.py` runs from the start. It prints what it has and stops at the first unfinished step.
Provided: the data generator and the report. You write:

1. `compare_solvers`: fit both, time both, and return the largest difference
2. `gradient_norm`: how far a fit is from the exact minimum

Reuse the classes in `ml_from_scratch` that the starter imports.

### Run Commands

Run these from the repository root.

```bash
python scripts/run_exercise.py --chapter 6 --exercise 5 --variant starter
python scripts/run_exercise.py --chapter 6 --exercise 5 --variant solution
python -m pytest topics/ch06_regularized_regression/exercises/ex05_closed_form_vs_gd_ridge/test_ch06_ex05_closed_form_vs_gd_ridge.py -v
```

The tests check `solution.py` and that the unfinished starter runs.

## Acceptance Criteria

- [ ] After 300 steps the largest coefficient difference is below 1e-8 on both datasets
- [ ] After 10 steps gradient descent is visibly less accurate
- [ ] The closed form is faster for 20 features (timings depend on your machine)

## Common Pitfalls

- Comparing before gradient descent has converged
- Timing a single very short call and trusting the digits; repeat it and take the median
- Using a learning rate above 2 divided by the largest curvature, which diverges

## Further Exploration

Optional:

- Raise the number of features to 2,000. How does the comparison change?
- Pass `tol` to stop gradient descent automatically
