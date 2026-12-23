# Exercise 15.5: Stratified K-Fold

**Chapter:** 15 - Pipelines and Production
**Difficulty:** Hard
**Path:** `topics/ch15_pipelines_production/exercises/ex05_stratified_kfold`

---

## Task Description

Implement stratified k-fold cross-validation. Each fold should keep roughly the same class
balance (the proportion of disease-positive patients) as the full dataset, instead of relying
on random shuffling alone. Stratification helps most on imbalanced datasets.

The data are the 302 different patients in `data/raw/heart.csv` (the file has 1,025 rows,
but most are repeats), with 1 = disease. Chapter 7 explains the label coding. A second,
imbalanced set keeps all 164 healthy patients and only 12 sick ones.

---

## Learning Objectives

- Split each class on its own and combine the parts.
- Measure how much the class balance of plain folds varies.
- Say when stratifying matters and when it hardly does.

---

## Starter Guide

The data, plain k-fold and `fold_shares` are provided. You write:

1. `stratified_k_fold_indices`: check the request, shuffle the rows of each class, deal them
   into the folds like cards, and yield the train and test indices.
2. In `main`: repeat with a rare class and count the plain folds without any sick patient.

### Run Commands

```bash
# Run your attempt
python scripts/run_exercise.py --chapter 15 --exercise 5 --variant starter

# Run the reference solution
python scripts/run_exercise.py --chapter 15 --exercise 5 --variant solution

# Run the tests (add -m "not slow" for the quick ones only)
python -m pytest topics/ch15_pipelines_production/exercises/ex05_stratified_kfold/test_ch15_ex05_stratified_kfold.py -v
```

Over 200 shuffles of the imbalanced set, 28.5% of the plain runs had a fold with no sick
patient. The stratified runs had none.

---

## Acceptance Criteria

The tests check that:

- every row is in exactly one test fold, and never in both parts;
- for k = 2, 5 and 7 the counts of each class, and the fold sizes, differ by at most one;
- with 12 sick patients every stratified fold has at least one, while some plain folds have none;
- the same seed gives the same folds;
- a class with fewer than k rows raises `ValueError`.

---

## Common Pitfalls

- Starting every class at fold 0: the extra rows of all classes then land in the same folds.
- Shuffling the labels separately from the rows.
- Forgetting to shuffle within a class when the file is sorted.

---

## Further Exploration

- Compare the spread of recall over the folds, plain against stratified, on the imbalanced set.
- Compare with `ml_from_scratch.StratifiedKFold` and with scikit-learn's class.
