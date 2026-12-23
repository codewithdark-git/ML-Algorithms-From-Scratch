# Exercise 4: Residual Analysis

**Chapter:** 5 - Multiple and Polynomial Regression  
**Difficulty:** Medium  
**Path:** `topics/ch05_multiple_polynomial_regression/exercises/ex04_residual_analysis`

## Task Description

Make residual plots for the linear and quadratic fits to the curved data
(`y = 2x^2 + 3x + 10`, plus noise). The linear model's residuals should form a clear U shape. The
quadratic model's residuals should scatter randomly. Explain what each pattern tells you about
the model.

## Learning Objectives

- Compute residuals and plot them against predictions
- Recognize a missing squared term from the pattern
- Summarize a pattern with group averages

## Starter Guide

`starter.py` runs from the start. It prints what it has and stops at the first unfinished step.
Provided: the chapter's data and the plot. You write:

1. `fit_polynomial`: predictions of a polynomial fit
2. The residuals, actual minus predicted
3. `binned_residual_means`: the average residual in groups ordered by prediction

Reuse the classes in `ml_from_scratch` that the starter imports.

### Run Commands

Run these from the repository root.

```bash
python scripts/run_exercise.py --chapter 5 --exercise 4 --variant starter
python scripts/run_exercise.py --chapter 5 --exercise 4 --variant solution
python -m pytest topics/ch05_multiple_polynomial_regression/exercises/ex04_residual_analysis/test_ch05_ex04_residual_analysis.py -v
```

The tests check `solution.py` and that the unfinished starter runs.

## Acceptance Criteria

- [ ] R^2 is 0.1430 for the line and 0.9367 for the quadratic, as in the chapter
- [ ] Group averages for the line are about +17, -5, -18, -10, +16: a U
- [ ] Group averages for the quadratic all lie within 1 of zero, and the residual standard deviation is close to the noise level of 5
- [ ] `figures/generated/residual_analysis.png` is written

## Common Pitfalls

- Using predicted minus actual, which turns the U upside down
- Judging a model by the average residual: it is zero for any least-squares fit with an intercept
- Calling every wobble a pattern; 100 noisy points are never perfectly even

## Further Exploration

Optional:

- Add noise that grows with x and look for a funnel
- Fit degree 5. Do the residuals look different from degree 2?
