# Exercise 4.2: More Noise

**Chapter:** 4 - Linear Regression
**Difficulty:** Easy
**Path:** `topics/ch04_linear_regression/exercises/ex02_more_noise`

---

## Task Description

Generate new synthetic data with a noise standard deviation of $100,000 instead of $30,000.
Train a model and compute the R^2 score. How does the extra noise affect performance? Is the
model "broken", or is this the result you should expect?

---

## Learning Objectives

- Relate R^2 to the variance of the signal and of the noise.
- Judge a model against the best score the data allows.
- Separate two effects of noise: a lower R^2, and less certain parameters.

---

## Starter Guide

`starter.py` provides `make_house_data`, which draws the chapter's 100 houses with any noise
level. You write:

1. `fit_line`: gradient descent on the standardized size, converted back to dollars.
2. `run`: the fitted line, its R^2, its RMSE, and the R^2 of the true line on the same data.
3. `expected_r2`: signal variance divided by signal plus noise variance.
4. `plot_fits`: data and lines for both noise levels, saved to
   `figures/generated/noise_comparison.png`.

### Run Commands

Run these from the repository root.

```bash
# Run your attempt
python scripts/run_exercise.py --chapter 4 --exercise 2 --variant starter

# Run the reference solution
python scripts/run_exercise.py --chapter 4 --exercise 2 --variant solution

# Run the tests (they check solution.py)
python -m pytest topics/ch04_linear_regression/exercises/ex02_more_noise/test_ch04_ex02_more_noise.py -v
```

---

## Acceptance Criteria

The tests check that:

- the $30,000 run reproduces the chapter: slope 195.40, intercept 58,751.75, R^2 0.9765;
- R^2 is within 0.03 of `expected_r2` for both noise levels (0.75 for $100,000);
- the fitted line scores at least as well as the true line on its own data;
- the parameter errors grow by exactly 10/3, like the noise;
- without noise the line is exact and R^2 is 1.

The solution prints R^2 0.9765 for $30,000 and 0.7693 for $100,000. The true line itself scores
only 0.7640 on the noisy data, so the model is not broken.

---

## Common Pitfalls

- Using a different seed for each noise level. The houses then change as well, and the
  comparison mixes two effects.
- Calling a low R^2 a failure without knowing how noisy the target is.
- Expecting more data to raise R^2. With 10,000 houses the slope gets close to 200, but R^2
  stays near 0.75.

---

## Further Exploration

- Repeat the $100,000 run with 1,000 seeds and plot a histogram of the slopes.
- Find the noise level at which R^2 falls to 0.5, first from `expected_r2`, then by experiment.
