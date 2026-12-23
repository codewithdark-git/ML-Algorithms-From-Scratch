# Exercise 15.3: Regression Metrics

**Chapter:** 15 - Pipelines and Production
**Difficulty:** Medium
**Path:** `topics/ch15_pipelines_production/exercises/ex03_regression_metrics`

---

## Task Description

Add `mean_absolute_error` and `r_squared` functions to the evaluation metrics from Step 5 of the
chapter. Follow the pattern of `precision_recall_f1`, so you can use them with regression
models such as the linear regression pipeline from Chapter 4.

The data are synthetic: 300 rows, four features on different scales, and noise with standard
deviation 1, so you know what error a good model should reach.

---

## Learning Objectives

- Turn the two formulas into one or two lines of NumPy each.
- Read R² as a comparison with always predicting the mean.
- Handle the case where R² is undefined: a constant target.

---

## Starter Guide

The data, the pipeline and `mean_squared_error` are provided. You write:

1. `mean_absolute_error`: use `_as_1d`, then average the absolute residuals.
2. `r_squared`: compute SS_res and SS_tot, and handle SS_tot = 0 as the docstring says.

### Run Commands

```bash
# Run your attempt
python scripts/run_exercise.py --chapter 15 --exercise 3 --variant starter

# Run the reference solution
python scripts/run_exercise.py --chapter 15 --exercise 3 --variant solution

# Run the tests (add -m "not slow" for the quick ones only)
python -m pytest topics/ch15_pipelines_production/exercises/ex03_regression_metrics/test_ch15_ex03_regression_metrics.py -v
```

---

## Acceptance Criteria

The tests check that:

- both functions match scikit-learn to a relative error of 1e-12;
- a hand-computed example gives MAE 0.5 and R² = 1 - 2/5;
- perfect predictions give 1, predicting the mean gives 0, and worse predictions are negative;
- a constant target gives 1 for a perfect prediction and 0 otherwise;
- arrays of different lengths raise `ValueError`.

---

## Common Pitfalls

- Comparing a column of shape `(m, 1)` with a vector of shape `(m,)`: NumPy silently builds an m by m table.
- Using the mean of the predictions in SS_tot. It is the mean of `y_true`.
- Expecting exactly 0 for the baseline on test data. It predicts the training mean, so R² is slightly negative.

---

## Further Exploration

- Add one outlier of 100 to the target. Which metric moves more, MAE or RMSE?
- Add the median absolute error and compare it with the other two.
