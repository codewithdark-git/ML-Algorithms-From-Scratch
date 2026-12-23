# Exercise 1: Entropy vs Gini

**Chapter:** 10 - Decision Trees  
**Difficulty:** Easy  
**Path:** `topics/ch10_decision_trees/exercises/ex01_entropy_vs_gini`

---

## Task Description

From the book: train two trees on the heart disease data, one with
`criterion='gini'` and one with `criterion='entropy'`. Compare their test accuracy
and print both tree structures. Do they choose different splits? Is one
consistently better? Why might the two criteria give similar results?

The data is `data/raw/heart.csv`, read with `load_heart_disease()`, which returns
`y = 1` for disease. Repeated rows are dropped (1,025 rows, 302 unique): in the full
file almost every test row also appears in the training set.

---

## Learning Objectives

- Fit `DecisionTreeClassifier` with both impurity criteria under identical settings.
- Read a fitted tree by walking `model.tree_` (`feature`, `threshold`, `left`, `right`, `value`).
- Compare the split lists of two trees and say where they first differ.
- Judge "consistently better" from repeated random splits instead of a single split.

---

## Starter Guide

`load_heart_data()` is provided. The TODOs are:

1. `tree_to_text(node, feature_names)` - recursive text rendering of the tree.
2. `collect_splits(node)` - pre-order list of `(feature, threshold)` pairs.
3. `compare_criteria(...)` - fit one tree per criterion, record test accuracy and splits.
4. `repeated_comparison(X, y, n_repeats, ...)` - repeat over stratified splits seeded `seed + r`.

### Run Commands

```bash
# Run starter
python scripts/run_exercise.py --chapter 10 --exercise 1 --variant starter

# Run solution
python scripts/run_exercise.py --chapter 10 --exercise 1 --variant solution

# Run tests
python -m pytest topics/ch10_decision_trees/exercises/ex01_entropy_vs_gini/test_ch10_ex01_entropy_vs_gini.py -v
```

---

## Acceptance Criteria

- `load_heart_data()` returns 302 unique rows and 13 features, 138 of them with disease.
- The root split of each tree (feature and threshold, `abs=1e-6`) matches scikit-learn's
  `DecisionTreeClassifier` with the same criterion.
- With `max_depth=3` each tree has 1-7 splits, one more leaf than splits, and test
  accuracy of at least 0.6.
- `repeated_comparison` returns one accuracy per repeat for each criterion, all above 0.5.
- The solution prints test accuracy 0.787 for both trees, the same root (`cp <= 0.500`),
  and a mean of 0.774 for both criteria over ten splits.

---

## Common Pitfalls

- Evaluating on the raw 1,025-row file: duplicates leak test rows into training and
  inflate the accuracy of deep trees to about 0.96.
- Drawing a conclusion from one split. The gap between criteria is usually smaller
  than the spread across splits.
- Comparing trees fitted with different `max_depth` or data splits.

---

## Further Exploration

- Plot Gini `2p(1-p)` and entropy `-p log2 p - (1-p) log2(1-p)` (scaled to the same
  maximum) for `p` in [0, 1] to see why they rank splits alike.
- Repeat with `max_depth=None` and see whether deeper trees diverge more.
