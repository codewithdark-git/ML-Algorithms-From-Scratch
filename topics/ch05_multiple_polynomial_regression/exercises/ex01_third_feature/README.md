# Exercise 1: Third Feature

**Chapter:** 5 - Multiple and Polynomial Regression  
**Difficulty:** Easy  
**Path:** `topics/ch05_multiple_polynomial_regression/exercises/ex01_third_feature`

## Task Description

Add a third feature to the chapter's house price example: the age of the house in years.
Generate data with

    price = 50,000 + 150 * size + 20,000 * bedrooms - 2,000 * age + noise

Fit a model with all three features. Do you recover coefficients close to the true ones?
What does the negative coefficient on age mean?

## Learning Objectives

- Fit a linear regression with three features of very different ranges
- Convert coefficients of standardized features back to dollars per unit
- Interpret a negative coefficient while the other features are held fixed

## Starter Guide

`starter.py` runs from the start. It prints what it has and stops at the first unfinished step.
Provided: the data generator. You write:

1. `fit_original_units`: standardize, fit, convert back, return `(coef, intercept, r2)`
2. The comparison with the normal equation, and one sentence about the sign of age

Reuse the classes in `ml_from_scratch` that the starter imports.

### Run Commands

Run these from the repository root.

```bash
python scripts/run_exercise.py --chapter 5 --exercise 1 --variant starter
python scripts/run_exercise.py --chapter 5 --exercise 1 --variant solution
python -m pytest topics/ch05_multiple_polynomial_regression/exercises/ex01_third_feature/test_ch05_ex01_third_feature.py -v
```

The tests check `solution.py` and that the unfinished starter runs.

## Acceptance Criteria

- [ ] With `noise=0` the fit returns 150, 20,000 and -2,000 (relative error below 1e-6)
- [ ] Gradient descent and `fit_normal_equation` agree
- [ ] With the default noise the solution prints about 155.7, 20,062 and -1,733, with R^2 = 0.925

## Common Pitfalls

- Running gradient descent on the raw columns: size is in the thousands and bedrooms below 6, so it diverges or crawls
- Forgetting to correct the intercept when you convert the coefficients back
- Reading the age coefficient as "old houses are cheap": it compares houses of equal size and bedrooms

## Further Exploration

Optional:

- Raise `n_samples` to 2,000 and watch the estimates move toward the true values
- Drop age from the model. How do R^2 and the other two coefficients change?
