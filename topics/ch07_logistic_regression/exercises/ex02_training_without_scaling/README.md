# Exercise 7.2: Training Without Scaling

**Chapter:** 7 - Logistic Regression
**Difficulty:** Easy
**Path:** `topics/ch07_logistic_regression/exercises/ex02_training_without_scaling`

---

## Task Description

Train the model on the raw, unscaled features. Compare three things against the scaled
model: the iterations needed to converge, the final test accuracy, and the size of the
learned coefficients. Explain why scaling helps gradient descent converge faster.

**Data:** `load_heart_disease()` reads `data/raw/heart.csv` and returns labels with
1 = disease. The file stores them the other way round; Chapter 7, "Check What the Labels
Mean", shows how you can tell. The split is the chapter's (20% test, `random_state=42`,
stratified, made with scikit-learn), so results can be compared with the book. The file
has 1,025 rows but only 302 different ones, and 196 of the 205 test rows also occur in the
training set. Read the scores as a comparison between models, not as the accuracy on new
patients.

---

## Learning Objectives

- Measure convergence as the number of iterations until the loss is close to its minimum.
- Find the largest safe learning rate from the curvature of the loss.
- Convert coefficients between standardized and raw units before comparing them.

---

## Starter Guide

`starter.py` provides `load_heart_split`. You write:

1. `largest_safe_step`: 2 / L, where L is the largest eigenvalue of `X^T X / (4m)`.
2. `iterations_to_converge`: the first iteration within 0.01 of the lowest loss.
3. `compare_scaling`: both runs, each with two thirds of its own largest safe step. The
   chapter's learning rate of 0.1 also works for the scaled run, but not for the raw one.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 7 --exercise 2 --variant starter
python scripts/run_exercise.py --chapter 7 --exercise 2 --variant solution
python -m pytest topics/ch07_logistic_regression/exercises/ex02_training_without_scaling/test_ch07_ex02_training_without_scaling.py -v
```

---

## Acceptance Criteria

The tests use 1,500 iterations and check that:

- the scaled model converges in fewer than 100 iterations to the chapter's loss of 0.351,
  and the raw model stays more than 0.1 above it;
- the raw model's test accuracy is at least 5 points lower at that moment;
- the loss never rises below the step bound and does rise at three times the bound;
- the scaled coefficients divided by the standard deviations describe the same model;
- `iterations_to_converge` returns `None` when the loss never gets close enough.

With 5,000 iterations the solution prints:

| model | learning rate | iterations to converge | final loss | test accuracy |
|---|---|---|---|---|
| scaled | 1.9 | 5 | 0.3506 | 0.8244 |
| raw | 0.000051 | more than 5,000 | 0.5612 | 0.6780 |

---

## Common Pitfalls

- Using the same learning rate for both models. At 0.1 the raw run jumps back and forth.
- Comparing the raw coefficients with the standardized ones directly. One is per unit
  (per mg/dl), the other per standard deviation.
- Calling the raw model "worse" in general. It has the same best solution; it has just not
  reached it.
- Fitting the scaler on all rows. The test set must not influence it.

---

## Further Exploration

- Train the raw model with scikit-learn's `lbfgs` solver. Does it reach 0.3506?
- Subtract the mean without dividing by the standard deviation. How much does the
  condition number drop?
