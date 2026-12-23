# Exercise 4.3: No Intercept

**Chapter:** 4 - Linear Regression
**Difficulty:** Medium
**Path:** `topics/ch04_linear_regression/exercises/ex03_no_intercept`

---

## Task Description

Train a model with `fit_intercept=False`, which forces the line through the origin. Compare its
R^2 score with that of the model with an intercept. Use `fit_normal_equation()` for both fits:
on the raw sizes gradient descent leaves the intercept near zero, so the two scores would look
the same. Why is the score lower? When would it make
sense to drop the intercept?

---

## Learning Objectives

- Explain why removing a parameter can never raise the training R^2.
- See that the damage depends on where the origin lies relative to the data.
- Interpret a negative R^2.
- Name the two cases in which dropping the intercept is safe.

---

## Starter Guide

`starter.py` provides `make_house_data`, `standardize` and `cases` (four versions of the
chapter's data). You write:

1. `train`: `ml_from_scratch.LinearRegression` with a learning rate of `1 / lambda_max`.
2. `compare`: slope, intercept and R^2 with and without an intercept.
3. `plot_fits`: both lines on the raw and on the standardized size, saved to
   `figures/generated/no_intercept_comparison.png`.

### Run Commands

Run these from the repository root.

```bash
# Run your attempt
python scripts/run_exercise.py --chapter 4 --exercise 3 --variant starter

# Run the reference solution
python scripts/run_exercise.py --chapter 4 --exercise 3 --variant solution

# Run the tests (they check solution.py)
python -m pytest topics/ch04_linear_regression/exercises/ex03_no_intercept/test_ch04_ex03_no_intercept.py -v
```

---

## Acceptance Criteria

The tests check that:

- both fits match the closed-form answers: `np.polyfit` with an intercept, and
  `sum(xy) / sum(x^2)` without;
- the score without an intercept is never higher;
- on the raw size R^2 is 0.9765 with and 0.9566 without an intercept;
- on the standardized size R^2 is negative without an intercept;
- after centering the size and the price, both models are the same;
- data that lies on a line through the origin is fitted exactly without an intercept.

The solution prints R^2 -5.08 for the standardized size without an intercept: the line has to
predict $0 for a house of average size.

---

## Common Pitfalls

- Training the model with an intercept on the raw size at rate 1e-7. Its intercept barely
  moves in 10,000 iterations, so both models look the same (R^2 0.9566).
- Standardizing the feature and then dropping the intercept. Standardizing moves the origin to
  the average house. Center the target as well, or keep the intercept.
- Comparing R^2 values from different definitions. Some libraries leave out the mean of `y`
  when there is no intercept, which makes the score look higher.

---

## Further Exploration

- Change the base price from 50,000 to 0 and to 500,000 and plot the loss in R^2.
- Compare the two models on new houses between 100 and 400 square feet.
