# Exercise 8.4: Iris Multiclass Confusion Matrix

**Chapter:** 8 - Naive Bayes
**Difficulty:** Medium
**Path:** `topics/ch08_naive_bayes/exercises/ex04_iris_multiclass_confusion`

---

## Task Description

Train Naive Bayes on the Iris dataset, which has three classes. Compute the 3x3 confusion
matrix of true against predicted species. Which two species does the model confuse most
often? What about their measurements makes them harder to separate?

**Data:** `sklearn.datasets.load_iris`, which ships with scikit-learn and needs no download.

---

## Learning Objectives

- Build a confusion matrix for any number of classes.
- Notice when a test set has too few errors to answer the question, and use
  cross-validation instead.
- Explain the errors from the class means and variances.

---

## Starter Guide

`starter.py` provides the chapter's split and a fitted model. You write:

1. `confusion_matrix`: rows are true species, columns are predicted ones.
2. `most_confused_pair`: the pair with the most mix-ups in both directions.
3. Cross-validated predictions for all 150 flowers with `StratifiedKFold`, and the
   distances between the class means.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 8 --exercise 4 --variant starter
python scripts/run_exercise.py --chapter 8 --exercise 4 --variant solution
python -m pytest topics/ch08_naive_bayes/exercises/ex04_iris_multiclass_confusion/test_ch08_ex04_iris_multiclass_confusion.py -v
```

---

## Acceptance Criteria

The tests check that:

- the matrix is right on a five-row example and equals scikit-learn's on random labels;
- a class that never occurs keeps its row of zeros, and different lengths raise an error;
- the pair is found from both directions together;
- on the chapter's split, 44 of 45 flowers are right (accuracy 0.9778);
- with 10-fold cross-validation setosa is never confused and the pair is versicolor and
  virginica.

The solution prints this cross-validated matrix (accuracy 0.9533):

| true \ predicted | setosa | versicolor | virginica |
|---|---|---|---|
| setosa | 50 | 0 | 0 |
| versicolor | 0 | 47 | 3 |
| virginica | 0 | 4 | 46 |

All seven errors are between versicolor and virginica. Their petal lengths are 2.55 pooled
standard deviations apart, those of setosa and versicolor 7.98.

---

## Common Pitfalls

- Swapping rows and columns. State which axis is the truth.
- Answering "most often" from the single error on the 45-flower test set.
- Building the matrix from training predictions.

---

## Further Exploration

- Train on the two petal measurements only. Do the errors change?
- Compute precision and recall for every species from the matrix.
