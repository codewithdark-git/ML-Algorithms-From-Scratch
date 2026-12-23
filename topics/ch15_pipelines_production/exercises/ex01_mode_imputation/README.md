# Exercise 15.1: Mode Imputation

**Chapter:** 15 - Pipelines and Production
**Difficulty:** Easy
**Path:** `topics/ch15_pipelines_production/exercises/ex01_mode_imputation`

---

## Task Description

Add a third strategy, `'most_frequent'`, to the `SimpleImputer` class of the chapter. It
should fill missing categorical or discrete values with the mode (the most common value) of
each column instead of the mean or median.

The heart file has no missing values, so the data here are synthetic: two continuous columns
and two columns of category codes 0, 1, 2, with 15% of the entries removed.

---

## Learning Objectives

- Compute the mode of a column that contains NaN, with a clear rule for ties.
- Learn fill values in `fit` and reuse them in `transform`.
- Explain why a mean is not a valid fill value for a category code.

---

## Starter Guide

The mean and median strategies, the data and the comparison are provided. You write:

1. `SimpleImputer._mode`: drop the NaN entries, count the values, return the most common one
   (the smallest one on a tie, 0.0 for a column with no values at all).
2. The `'most_frequent'` branch of `fit`.
3. `ColumnwiseImputer.fit`: mean for continuous columns, mode for categorical ones.

### Run Commands

```bash
# Run your attempt
python scripts/run_exercise.py --chapter 15 --exercise 1 --variant starter

# Run the reference solution
python scripts/run_exercise.py --chapter 15 --exercise 1 --variant solution

# Run the tests (add -m "not slow" for the quick ones only)
python -m pytest topics/ch15_pipelines_production/exercises/ex01_mode_imputation/test_ch15_ex01_mode_imputation.py -v
```

---

## Acceptance Criteria

The tests check that:

- `'most_frequent'` gives the same table as scikit-learn's `SimpleImputer`;
- a tie goes to the smallest value;
- every filled category cell holds a code that exists, while the mean manages that for fewer than half;
- `transform` uses the training values and does not change its input;
- an unknown strategy, or `transform` before `fit`, raises `ValueError`.

---

## Common Pitfalls

- Computing the mode of the test rows inside `transform`. That is leakage.
- Counting NaN as a value.
- Using the mode on a continuous column: nearly every value appears once, so the "mode" is just the smallest value.

---

## Further Exploration

- Add a column that marks which values were missing. Does it help the model?
- Fill a gap with the mode of the patient's own class. Why can you not do that at prediction time?
