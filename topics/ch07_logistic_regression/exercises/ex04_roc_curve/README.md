# Exercise 7.4: ROC Curve

**Chapter:** 7 - Logistic Regression
**Difficulty:** Medium
**Path:** `topics/ch07_logistic_regression/exercises/ex04_roc_curve`

---

## Task Description

Write a function that computes the Receiver Operating Characteristic (ROC) curve. The curve
plots the true positive rate (recall) against the false positive rate across all possible
classification thresholds. Then compute the area under the curve (ROC-AUC). An ROC-AUC of
0.5 means random guessing, and 1.0 means perfect classification. What ROC-AUC does your
model reach on the heart disease test set?

**Data:** `load_heart_disease()` reads `data/raw/heart.csv` and returns labels with
1 = disease. The file stores them the other way round; Chapter 7, "Check What the Labels
Mean", shows how you can tell. The split is the chapter's (20% test, `random_state=42`,
stratified, made with scikit-learn), so results can be compared with the book. The file
has 1,025 rows but only 302 different ones, and 196 of the 205 test rows also occur in the
training set. Read the scores as a comparison between models, not as the accuracy on new
patients.

---

## Learning Objectives

- Build the whole curve from one sort and two cumulative sums.
- Treat tied scores correctly.
- See how repeated rows and small test sets affect a score.

---

## Starter Guide

`starter.py` provides the fitted model's test scores and a four-row example whose AUC is
0.75. You write:

1. `roc_curve`: false positive rate, true positive rate and threshold for every point.
2. `auc`: the area by the trapezoid rule.
3. The plot, saved to `figures/generated/roc_curve.png`, and the AUC without repeated rows.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 7 --exercise 4 --variant starter
python scripts/run_exercise.py --chapter 7 --exercise 4 --variant solution
python -m pytest topics/ch07_logistic_regression/exercises/ex04_roc_curve/test_ch07_ex04_roc_curve.py -v
```

---

## Acceptance Criteria

The tests check that:

- the four-row example gives the exact curve and an AUC of 0.75;
- the curve and the AUC equal scikit-learn's, also with many tied scores;
- a perfect ranking gives 1, a reversed one 0, and constant scores 0.5;
- labels with only one class raise a `ValueError`;
- the AUC on the heart test set is within 0.01 of 0.914, and the figure is written.

The solution prints an ROC-AUC of **0.9138** on the chapter's split. After removing the
repeated rows, 20 random splits give a mean of 0.880, between 0.792 and 0.924. That mean is
the better estimate for new patients.

---

## Common Pitfalls

- Passing `predict` labels instead of probabilities. The curve then has a single corner.
- Stepping through tied scores one row at a time. The area then depends on the sort order.
- Forgetting the starting point (0, 0), which cuts off part of the area.
- Trusting one split of a small data set.

---

## Further Exploration

- Show numerically that the AUC is the chance that a random sick patient scores higher
  than a random healthy one.
- Plot the precision-recall curve of the same scores.
