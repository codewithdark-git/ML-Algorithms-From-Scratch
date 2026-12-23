# Exercise 7.5: L2 Regularization

**Chapter:** 7 - Logistic Regression
**Difficulty:** Hard
**Path:** `topics/ch07_logistic_regression/exercises/ex05_l2_regularization`

---

## Task Description

Add L2 regularization to the `fit()` method. Use the gradient
`(1/m) X^T (p - y) + lambda * w`, and leave the intercept unregularized. Train models with
`lambda` in {0, 0.01, 0.1, 1.0, 10.0} and compare their test accuracy and coefficient
magnitudes. At what `lambda` does the model start to underfit?

**Data:** `load_heart_disease()` reads `data/raw/heart.csv` and returns labels with
1 = disease. The file stores them the other way round; Chapter 7, "Check What the Labels
Mean", shows how you can tell. The split is the chapter's (20% test, `random_state=42`,
stratified, made with scikit-learn), so results can be compared with the book. The file
has 1,025 rows but only 302 different ones, and 196 of the 205 test rows also occur in the
training set. Read the scores as a comparison between models, not as the accuracy on new
patients.

---

## Learning Objectives

- Add a penalty to the gradient without touching the intercept.
- Check a gradient against finite differences.
- Translate between `lambda` and scikit-learn's `C`: `C = 1 / (lambda * m)`.
- Recognize underfitting from the training scores.

---

## Starter Guide

`starter.py` provides the class without its gradient, and the standardized data. You write:

1. `L2LogisticRegression.gradient`: log-loss gradient plus penalty.
2. The sweep over the five values, with training accuracy, test accuracy and weight size,
   and the plot in `figures/generated/l2_regularization_logistic.png`.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 7 --exercise 5 --variant starter
python scripts/run_exercise.py --chapter 7 --exercise 5 --variant solution
python -m pytest topics/ch07_logistic_regression/exercises/ex05_l2_regularization/test_ch07_ex05_l2_regularization.py -v
```

---

## Acceptance Criteria

The tests check that:

- the gradient matches finite differences of the cost;
- the penalty leaves the intercept alone and does not modify `w` in place;
- the weights equal those of `ml_from_scratch.LogisticRegression` and scikit-learn with
  `C = 1 / (lambda * m)`;
- a very large `lambda` leaves only the intercept, so every prediction is the share of the
  positive class;
- the weights shrink and the training loss rises at every step of the sweep.

The solution prints:

| lambda | training loss | training accuracy | test accuracy | weight length |
|---|---|---|---|---|
| 0 | 0.3506 | 0.8500 | 0.8244 | 1.9039 |
| 0.01 | 0.3524 | 0.8524 | 0.8293 | 1.6685 |
| 0.1 | 0.3861 | 0.8451 | 0.8098 | 1.0366 |
| 1 | 0.5291 | 0.8317 | 0.8049 | 0.3545 |
| 10 | 0.6626 | 0.7780 | 0.7707 | 0.0540 |

Underfitting starts around 0.1, is clear at 1 and severe at 10. The gain at 0.01 is one
patient, too small to mean anything.

---

## Common Pitfalls

- Penalizing the intercept. The model then cannot match the share of sick patients.
- Writing `penalty = w; penalty[0] = 0`, which changes the weights themselves.
- A learning rate that is too large for the penalty: at `lambda = 10`, gradient descent
  needs a rate below about 0.2.
- Setting `C = 1 / lambda` in scikit-learn. The factor `m` is missing.

---

## Further Exploration

- Train on 40 rows only. Does some `lambda` above 0 now help on the test set?
- Make the classes perfectly separable and watch the weights with `lambda = 0`.
