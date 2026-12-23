# Exercise 3: Scale Sensitivity

**Chapter:** 6 - Regularized Regression  
**Difficulty:** Medium  
**Path:** `topics/ch06_regularized_regression/exercises/ex03_scale_sensitivity`

## Task Description

Take a dataset with two features, one with values in [0, 1] and one in [0, 10,000]. Fit Ridge
regression with lambda = 1.0 on the raw features, then again on standardized features. Compare the
learned coefficients and the test R^2. Explain why scaling matters so much for regularization.

### Notation

In the book the Ridge cost is `||Xw - y||^2 / (2m) + lambda ||w||^2`. `RidgeRegression` follows
scikit-learn and minimizes `||Xw - y||^2 + alpha ||w||^2`, so `alpha = 2 m lambda`, where m is the
number of training samples.

## Learning Objectives

- Explain why a penalty depends on the units of a feature
- Measure how much of each coefficient survives the penalty
- Scale the test data with training statistics

## Starter Guide

`starter.py` runs from the start. It prints what it has and stops at the first unfinished step.
Provided: the data generator and the train/test split. You write:

1. `compare_raw_vs_scaled`: fits without penalty, on raw and on scaled features, with coefficients in original units, the share kept, and test R^2
2. An explanation of who pays for the penalty

Reuse the classes in `ml_from_scratch` that the starter imports.

### Run Commands

Run these from the repository root.

```bash
python scripts/run_exercise.py --chapter 6 --exercise 3 --variant starter
python scripts/run_exercise.py --chapter 6 --exercise 3 --variant solution
python -m pytest topics/ch06_regularized_regression/exercises/ex03_scale_sensitivity/test_ch06_ex03_scale_sensitivity.py -v
```

The tests check `solution.py` and that the unfinished starter runs.

## Acceptance Criteria

- [ ] With `alpha = 1`, raw Ridge keeps about 82% of the x1 coefficient and 99% of x2; scaled Ridge keeps about 98% of both
- [ ] Test R^2 is 0.886 on raw and 0.914 on scaled features
- [ ] With the book-scale lambda = 1 (`alpha = 140`), raw Ridge keeps only 3% of x1

## Common Pitfalls

- Comparing coefficients in different units: divide the scaled ones by `scaler.scale_` first
- Fitting the scaler on all data, test rows included
- Concluding that scaling always gives a high R^2: with `alpha = 140` both fits score below 0.5, because that penalty is too strong

## Further Exploration

Optional:

- Express x1 in thousandths. Which of the two fits changes?
- Sweep alpha and plot test R^2 for raw and scaled features
