# Exercise 2: Sine Wave

**Chapter:** 5 - Multiple and Polynomial Regression  
**Difficulty:** Easy  
**Path:** `topics/ch05_multiple_polynomial_regression/exercises/ex02_sine_wave`

## Task Description

Generate data from `y = sin(x) + noise` for x in [0, 2 pi]. Fit polynomial models of
degrees 1, 3, 5, 7 and 9, and plot all five fits on one graph. Which degree follows the sine
shape best without overfitting?

## Learning Objectives

- Build polynomial features and fit them with a linear model
- Explain why training error cannot choose the degree
- Choose a degree with cross-validation

## Starter Guide

`starter.py` runs from the start. It prints what it has and stops at the first unfinished step.
Provided: the data, the comparison table and the plot. You write:

1. `polynomial_features`: the columns x, x^2, ..., x^degree
2. `fit_and_predict`: scale with training statistics, fit, predict at new points
3. `cross_validated_rmse`: error on points left out of the fit

Reuse the classes in `ml_from_scratch` that the starter imports.

### Run Commands

Run these from the repository root.

```bash
python scripts/run_exercise.py --chapter 5 --exercise 2 --variant starter
python scripts/run_exercise.py --chapter 5 --exercise 2 --variant solution
python -m pytest topics/ch05_multiple_polynomial_regression/exercises/ex02_sine_wave/test_ch05_ex02_sine_wave.py -v
```

The tests check `solution.py` and that the unfinished starter runs.

## Acceptance Criteria

- [ ] Training RMSE never rises with the degree
- [ ] Cross-validated RMSE is lowest at degree 5 (about 0.103, against 0.126 for degree 3)
- [ ] `figures/generated/sine_wave_polynomials.png` shows the data, sin(x) and all five fits

## Common Pitfalls

- Choosing the degree with the lowest training error; that is always degree 9
- Scaling the new points with their own mean and standard deviation instead of the training ones
- Using gradient descent for degree 9: its columns are strongly correlated and convergence is very slow

## Further Exploration

Optional:

- Use 30 points and noise 0.3. How much worse does degree 9 get?
- Predict at x = 7, just outside the data. Which degrees fail first?
