# Exercise 3: Back-Transform Coefficients

**Chapter:** 5 - Multiple and Polynomial Regression  
**Difficulty:** Medium  
**Path:** `topics/ch05_multiple_polynomial_regression/exercises/ex03_backtransform_coef`

## Task Description

Take the chapter's house price data with size and bedrooms. Standardize the features and fit a
model. Then use the formula from the chapter to convert the learned coefficients back to the
original scale. Check that they match the values reported in the chapter (about $143 per square
foot and $20,105 per bedroom), and explain why they differ from the true $150 and $20,000.

## Learning Objectives

- Derive and apply the back-transformation of coefficients and intercept
- Check that both parameterizations make the same predictions
- Use standard errors to judge whether a gap can come from noise

## Starter Guide

`starter.py` runs from the start. It prints what it has and stops at the first unfinished step.
Provided: the chapter's data. You write:

1. `back_transform_coefficients`: original-unit coefficients and intercept
2. The check that R^2 is unchanged
3. `standard_errors`: how far estimates typically land from the truth

Reuse the classes in `ml_from_scratch` that the starter imports.

### Run Commands

Run these from the repository root.

```bash
python scripts/run_exercise.py --chapter 5 --exercise 3 --variant starter
python scripts/run_exercise.py --chapter 5 --exercise 3 --variant solution
python -m pytest topics/ch05_multiple_polynomial_regression/exercises/ex03_backtransform_coef/test_ch05_ex03_backtransform_coef.py -v
```

The tests check `solution.py` and that the unfinished starter runs.

## Acceptance Criteria

- [ ] Size 143.21, bedrooms 20,105.16, intercept 63,901
- [ ] R^2 is the same (to 1e-10) from the scaled model and from the converted coefficients
- [ ] Every estimate lies within 2.5 standard errors of the value that made the data

## Common Pitfalls

- Converting the coefficients but not the intercept
- Multiplying by the standard deviation instead of dividing
- Blaming standardization for the gap: least squares on the raw features gives the same numbers

## Further Exploration

Optional:

- Repeat with 2,000 houses. How do the standard errors change?
- Write the inverse transformation, from original units to standardized ones
