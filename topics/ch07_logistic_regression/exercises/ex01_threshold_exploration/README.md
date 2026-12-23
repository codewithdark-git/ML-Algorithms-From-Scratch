# Exercise 7.1: Threshold Exploration

**Chapter:** 7 - Logistic Regression
**Difficulty:** Easy
**Path:** `topics/ch07_logistic_regression/exercises/ex01_threshold_exploration`

---

## Task Description

Change the classification threshold from 0.5 to 0.3, and then to 0.7. For each threshold,
compute precision, recall and F1 on the heart disease test set. Explain the tradeoff. In a
medical setting, which error costs more: a false positive or a false negative? Which
threshold would you recommend for clinical screening, and why?

**Data:** `load_heart_disease()` reads `data/raw/heart.csv` and returns labels with
1 = disease. The file stores them the other way round; Chapter 7, "Check What the Labels
Mean", shows how you can tell. The split is the chapter's (20% test, `random_state=42`,
stratified, made with scikit-learn), so results can be compared with the book. The file
has 1,025 rows but only 302 different ones, and 196 of the 205 test rows also occur in the
training set. Read the scores as a comparison between models, not as the accuracy on new
patients.

---

## Learning Objectives

- Turn probabilities into labels at any threshold without training again.
- Compute precision, recall and F1 from your own confusion counts.
- Choose a threshold from the cost of the two kinds of error.

---

## Starter Guide

`starter.py` provides `load_heart_split`. You write:

1. `disease_probabilities`: standardize, fit logistic regression, return P(disease).
2. `threshold_metrics`: the four confusion counts and the three metrics at one threshold.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 7 --exercise 1 --variant starter
python scripts/run_exercise.py --chapter 7 --exercise 1 --variant solution
python -m pytest topics/ch07_logistic_regression/exercises/ex01_threshold_exploration/test_ch07_ex01_threshold_exploration.py -v
```

---

## Acceptance Criteria

The tests check that:

- the counts and metrics are right on a five-row example worked by hand, where a
  probability equal to the threshold counts as positive;
- the labels mean disease (499 positive rows, lower maximum heart rate among them);
- precision and recall match the chapter's table within 0.02;
- the metrics equal scikit-learn's;
- recall is 1 at threshold 0 and never rises with the threshold;
- a threshold that labels nothing positive gives 0 instead of a division error.

The solution prints:

| threshold | precision | recall | F1 | false alarms | missed patients |
|---|---|---|---|---|---|
| 0.3 | 0.7739 | 0.8900 | 0.8279 | 26 | 11 |
| 0.5 | 0.8721 | 0.7500 | 0.8065 | 11 | 25 |
| 0.7 | 0.9286 | 0.6500 | 0.7647 | 5 | 35 |

---

## Common Pitfalls

- Training a new model for every threshold. The model does not change, only the labels.
- Using `predict` (fixed at 0.5) instead of `predict_proba`.
- Reading column 0 of `predict_proba`, which is P(no disease).
- Skipping the label recoding when you read the CSV yourself. Recall would then count the
  healthy patients.

---

## Further Exploration

- Give a missed patient ten times the cost of a false alarm and find the threshold with
  the lowest total cost.
- Choose the threshold on a validation set instead of the test set. Does it change?
