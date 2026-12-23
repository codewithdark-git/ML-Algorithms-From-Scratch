# Exercise 1: Ridge Alpha Sweep

**Chapter:** 6 - Regularized Regression  
**Difficulty:** Easy  
**Path:** `topics/ch06_regularized_regression/exercises/ex01_ridge_alpha_sweep`

## Task Description

Generate 30 points from a degree-3 polynomial. Fit degree-10 polynomials with Ridge
regularization for lambda values 0.01, 0.1, 1.0, 10.0 and 100.0, and plot all five fitted curves
on one graph. For lambda = 100, use the closed form or a smaller learning rate, since gradient
descent at the default rate of 0.01 does not settle there. How does the curve change as lambda
grows? At what lambda does it become too smooth and underfit?

### Notation

In the book the Ridge cost is `||Xw - y||^2 / (2m) + lambda ||w||^2`. `RidgeRegression` follows
scikit-learn and minimizes `||Xw - y||^2 + alpha ||w||^2`, so `alpha = 2 m lambda`, where m is the
number of training samples.

## Learning Objectives

- Fit Ridge exactly with the closed form
- Convert between the book's lambda and scikit-learn's alpha
- Recognize underfitting caused by too much regularization

## Starter Guide

`starter.py` runs from the start. It prints what it has and stops at the first unfinished step.
Provided: the data, the polynomial features and the plot. You write:

1. `lambda_to_alpha`: the conversion
2. `fit_ridge_sweep`: one exact fit per lambda, with training R^2, weight norm and distance to the true curve

Reuse the classes in `ml_from_scratch` that the starter imports.

### Run Commands

Run these from the repository root.

```bash
python scripts/run_exercise.py --chapter 6 --exercise 1 --variant starter
python scripts/run_exercise.py --chapter 6 --exercise 1 --variant solution
python -m pytest topics/ch06_regularized_regression/exercises/ex01_ridge_alpha_sweep/test_ch06_ex01_ridge_alpha_sweep.py -v
```

The tests check `solution.py` and that the unfinished starter runs.

## Acceptance Criteria

- [ ] The weight norm and training R^2 fall as lambda grows
- [ ] lambda = 0.01 comes closest to the true curve; from lambda = 1 on the curve is clearly too smooth
- [ ] At lambda = 100 the curve is almost flat (training R^2 about 0.03)
- [ ] `figures/generated/ridge_alpha_sweep.png` is written

## Common Pitfalls

- Passing lambda directly as `alpha`: the penalty is then 60 times too weak
- Not standardizing the polynomial columns, whose ranges run from 3 to about 59,000
- Picking lambda by training R^2, which always prefers no penalty

## Further Exploration

Optional:

- Choose lambda by cross-validation, without using the true curve
- Try smaller values such as 1e-4. Does the fit get better or worse?
