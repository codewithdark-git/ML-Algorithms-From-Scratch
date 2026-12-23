# Exercise 2: Depth vs Overfitting

**Chapter:** 10 - Decision Trees  
**Difficulty:** Easy  
**Path:** `topics/ch10_decision_trees/exercises/ex02_depth_vs_overfitting`

---

## Task Description

From the book: drop duplicate rows before splitting. Then train trees with `max_depth`
from 1 to 20 on ten different splits (`random_state` from 0 to 9 in
`train_test_split`). Plot the mean training and test accuracy against depth. At what
depth does overfitting begin? Which depth works best on average, and how much does the
best depth move from one split to the next?

The data is `data/raw/heart.csv`, read with `load_heart_disease()` (`y = 1` for
disease). Dropping duplicates leaves 302 of the 1,025 rows; the splits are stratified
80/20.

---

## Learning Objectives

- Run a hyperparameter sweep and record train accuracy, test accuracy and tree size.
- Average a noisy curve over several splits before reading it.
- Separate the best depth on average from the best depth of one split.

---

## Starter Guide

`load_heart_data()` and `count_nodes()` are provided. The TODOs are:

1. `depth_sweep(...)` - fit one tree per depth, return arrays `depths`, `train_acc`,
   `test_acc`, `n_nodes`.
2. `best_depth(sweep)` - smallest depth with the highest test accuracy.
3. `overfitting_onset(sweep, gap=0.1)` - first depth whose train-test gap exceeds `gap`.
4. `repeated_sweep(X, y, seeds)` - one sweep per split, the means, and each split's best depth.
5. `plot_sweep(sweep, path)` - save the curves to `figures/generated/depth_vs_overfitting.png`.

### Run Commands

```bash
# Run starter
python scripts/run_exercise.py --chapter 10 --exercise 2 --variant starter

# Run solution
python scripts/run_exercise.py --chapter 10 --exercise 2 --variant solution

# Run tests
python -m pytest topics/ch10_decision_trees/exercises/ex02_depth_vs_overfitting/test_ch10_ex02_depth_vs_overfitting.py -v
```

---

## Acceptance Criteria

- On one split, training accuracy never decreases as depth grows and reaches at least
  0.99 by depth 12, where the train-test gap is larger than 0.05.
- A depth-1 tree has exactly 3 nodes; node counts are odd and non-decreasing.
- `overfitting_onset` returns the first depth with a gap above the threshold, or `None`.
- `repeated_sweep` returns the mean over the splits and one best depth per split.
- The solution prints depth 3 as the best on average (mean test accuracy 0.802). Deeper
  trees fall to 0.759, so overfitting begins at depth 4. The best depth of a single
  split ranges from 1 to 9.
- The plot file is written.

---

## Common Pitfalls

- Keeping the duplicate rows: test accuracy then rises with depth and no overfitting is visible.
- Picking the depth on the test set and then reporting that same test accuracy as an
  unbiased estimate; use a validation split or cross-validation for that.
- Trusting one split. With 61 test rows, one row is worth 1.6 percentage points.

---

## Further Exploration

- Fix `max_depth=10` and sweep `min_samples_leaf` over 1, 5, 10 and 20 instead.
- Use 5-fold cross-validation on the training rows to choose the depth.
