# Exercise 4: Intercept Penalty Effect

**Chapter:** 6 - Regularized Regression  
**Difficulty:** Medium  
**Path:** `topics/ch06_regularized_regression/exercises/ex04_intercept_penalty`

## Task Description

Modify the `fit()` method so it also penalizes the intercept (remove the zero-padding at the
intercept position). Refit the model and compare its predictions with the version that leaves the
intercept unpenalized. Why does penalizing the intercept give worse results?

In the repository, `fit()` calls `_compute_gradient` and `_compute_cost`, and `RidgeRegression`
masks the intercept in both. Override these two methods in a subclass.

### Notation

In the book the Ridge cost is `||Xw - y||^2 / (2m) + lambda ||w||^2`. `RidgeRegression` follows
scikit-learn and minimizes `||Xw - y||^2 + alpha ||w||^2`, so `alpha = 2 m lambda`, where m is the
number of training samples.

## Learning Objectives

- Find where a penalty enters the gradient
- Derive the penalized intercept for centered features
- Explain bias that does not reduce overfitting

## Starter Guide

`starter.py` runs from the start. It prints what it has and stops at the first unfinished step.
Provided: the data, the training of both versions and the report. You write:

1. `_compute_gradient`: penalize every weight, the intercept included
2. `_compute_cost`: the matching cost
3. A derivation of the penalized intercept

Reuse the classes in `ml_from_scratch` that the starter imports.

### Run Commands

Run these from the repository root.

```bash
python scripts/run_exercise.py --chapter 6 --exercise 4 --variant starter
python scripts/run_exercise.py --chapter 6 --exercise 4 --variant solution
python -m pytest topics/ch06_regularized_regression/exercises/ex04_intercept_penalty/test_ch06_ex04_intercept_penalty.py -v
```

The tests check `solution.py` and that the unfinished starter runs.

## Acceptance Criteria

- [ ] The unpenalized intercept equals `mean(y_train)`; the penalized one equals `mean(y_train) / (1 + 2 lambda)`
- [ ] The feature weights of the two versions are identical
- [ ] Every prediction shifts by the same amount (about -4.54), and test R^2 falls from 0.61 to -1.45

## Common Pitfalls

- Penalizing in the cost but not in the gradient, or the reverse
- Testing on data whose target averages zero, where the intercept has nothing to lose
- Forgetting that index 0 of `weights` is the intercept

## Further Exploration

Optional:

- Set the true intercept to 0. How large is the damage now?
- Check your gradient against finite differences of your cost
