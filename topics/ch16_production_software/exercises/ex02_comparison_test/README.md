# Exercise 16.2: Comparison Test

**Chapter:** 16 - Production Software
**Difficulty:** Easy
**Path:** `topics/ch16_production_software/exercises/ex02_comparison_test`

---

## Task Description

Pick a model from an earlier chapter and write a comparison test for it, following the pattern
in this chapter. Train your implementation and a trusted library on the same synthetic
dataset, and check that their predictions agree closely.

The solution uses the logistic regression of Chapter 7. It also repeats the comparison on 50
random splits and applies McNemar's test, which looks only at the rows where exactly one of
two models is right.

---

## Learning Objectives

- Set up two implementations so that they solve the same problem.
- Choose a tolerance that a correct model passes and an unfinished one fails.
- Compare two classifiers on the same rows with McNemar's test.

---

## Starter Guide

The data and both models are provided. You write:

1. `compare`: largest gap in the weights and in the probabilities, and the share of equal predictions.
2. `test_logistic_regression_against_sklearn`: the assertions. Print the gaps before you choose
   a tolerance.
3. Optional: repeat the comparison on 50 random splits.

### Run Commands

```bash
# Run your attempt
python scripts/run_exercise.py --chapter 16 --exercise 2 --variant starter

# Run the reference solution
python scripts/run_exercise.py --chapter 16 --exercise 2 --variant solution

# Run the tests (add -m "not slow" for the quick ones only)
python -m pytest topics/ch16_production_software/exercises/ex02_comparison_test/test_ch16_ex02_comparison_test.py -v
```

---

## Acceptance Criteria

The tests check that:

- the finished model passes: all predictions equal, all gaps below 1e-5;
- a model stopped after 1 or 20 iterations fails;
- a planted error of 0.25 in one weight is reported as 0.25;
- on other splits at least 99% of the predictions agree;
- the McNemar p-value matches SciPy, and is 1 for two identical models.

---

## Common Pitfalls

- Comparing models with different penalties. scikit-learn uses `C=1` unless you change it.
- Comparing only the predictions. After 20 iterations 99% of them agree, although a weight is off by 0.4.
- Choosing the tolerance after the test failed, just large enough to pass.

---

## Further Exploration

- Write the same test for `RidgeRegression` or `GaussianNB`.
- Scale one feature by 100. Which side of the comparison breaks first, and why?
