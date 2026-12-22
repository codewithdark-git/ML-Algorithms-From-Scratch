# Exercise 6: Heart Disease Confusion Matrix

**Chapter:** 9 - Support Vector Machines  
**Difficulty:** Hard  
**Path:** `topics/ch09_svm/exercises/ex06_heart_disease_confusion`

---

## Task Description

From the book: take the best SVM from the grid search on the heart disease dataset.
Compute its full confusion matrix, then its precision, recall and F1 score. Compare
these with logistic regression from Chapter 7. Which model wins on each metric?

`load_heart_disease()` reads `data/raw/heart.csv` and returns `y = 1` for disease (the
file stores the labels reversed; Chapter 7 explains this). The solution makes the
comparison twice:

- **All 1,025 rows**, with the chapter's split, grid and selection by test accuracy.
  196 of the 205 test rows also occur in the training set.
- **The 302 unique rows**, with `C` and `gamma` chosen by 5-fold cross-validation on
  the training rows. This is the comparison to trust.

---

## Learning Objectives

- Read a confusion matrix and derive precision, recall and F1 from it.
- Choose hyperparameters without touching the test set.
- Recognize a perfect score that comes from repeated rows.

---

## Starter Guide

`drop_duplicate_rows()`, `standardize()`, the split and both model calls are provided. The TODOs are:

1. `grid_search(folds)` - best `C` and `gamma` over the 4 x 5 grid.
2. `evaluate(y_true, y_pred)` - confusion matrix, accuracy, precision, recall, F1.
3. The same comparison on the unique rows, with cross-validation.

### Run Commands

```bash
# Run starter
python scripts/run_exercise.py --chapter 9 --exercise 6 --variant starter

# Run solution
python scripts/run_exercise.py --chapter 9 --exercise 6 --variant solution

# Run tests
python -m pytest topics/ch09_svm/exercises/ex06_heart_disease_confusion/test_ch09_ex06_heart_disease_confusion.py -v
```

---

## Acceptance Criteria

- A hand-made example with TN=3, FP=1, FN=2, TP=3 gives precision 3/4, recall 3/5 and F1 2/3.
- On all rows the search returns `C = 1`, `gamma = 1` with accuracy 1.0, as in the chapter.
- The unique rows split into 241 and 61 with no shared rows, and both models beat the majority class (0.541).
- The figure `figures/generated/heart_disease_confusion.png` is written.
- Results of the solution on unique rows: SVM accuracy 0.803, precision 0.808, recall 0.750, F1 0.778; logistic regression 0.787, 0.778, 0.750, 0.764. The SVM is ahead by one test row and recall is a tie.

---

## Common Pitfalls

- Reporting the 1.0 from the full file as performance on new patients.
- Scaling with statistics from all rows, or from the validation fold.
- Swapping rows and columns: here rows are the true class and columns the prediction.
- Calling a one-row difference among 61 test rows a win.

---

## Further Exploration

- Repeat the unique-rows comparison for several seeds and report mean and spread.
- Lower the decision threshold of both models until recall reaches 0.9 and compare precision.
