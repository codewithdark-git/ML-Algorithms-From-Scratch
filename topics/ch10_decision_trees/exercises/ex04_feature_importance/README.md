# Exercise 4: Feature Importance

**Chapter:** 10 - Decision Trees  
**Difficulty:** Medium  
**Path:** `topics/ch10_decision_trees/exercises/ex04_feature_importance`

---

## Task Description

From the book: implement a `feature_importances_` property. For each feature it
returns the total reduction in impurity across all splits that use that feature,
weighted by the fraction of samples that reach each split. Which feature matters
most for heart disease prediction?

The property goes on `ImportanceTree`, a subclass of `DecisionTreeClassifier`. It
returns the total decrease; scikit-learn and this package divide it by its sum, which
does not change the ranking. A permutation importance on the test set (20 shuffles per
column) is the cross-check.

Data: `data/raw/heart.csv` through `load_heart_disease()` (`y = 1` for disease), duplicate
rows dropped, depth-4 tree, stratified 80/20 split with `random_state=42`.

---

## Learning Objectives

- Derive the weighted impurity decrease `(n_t I_t - n_L I_L - n_R I_R) / N` from a tree's nodes.
- Implement permutation importance with a seeded generator.
- Explain why the two importances can rank features differently.

---

## Starter Guide

`load_heart_data()` is provided. The TODOs are:

1. `ImportanceTree.feature_importances_` - walk the tree and accumulate the decreases.
2. `permutation_importance(model, X, y, n_repeats, seed)` - shuffle one column of a copy at a time.
3. `plot_importances(names, mdi, perm, path)` - save to `figures/generated/feature_importance.png`.

### Run Commands

```bash
# Run starter
python scripts/run_exercise.py --chapter 10 --exercise 4 --variant starter

# Run solution
python scripts/run_exercise.py --chapter 10 --exercise 4 --variant solution

# Run tests
python -m pytest topics/ch10_decision_trees/exercises/ex04_feature_importance/test_ch10_ex04_feature_importance.py -v
```

---

## Acceptance Criteria

- On the heart data with `max_depth=3`, the importances divided by their sum equal
  scikit-learn's `feature_importances_` to `atol=1e-8`.
- The property sums to the root impurity minus the weighted impurity of the leaves, and
  is `None` before `fit`.
- A depth-1 tree gives importance only to its root feature; a tree without splits gives zeros.
- Permutation importance is above 0.2 for the feature a stump uses and exactly 0 for
  features it never splits on.
- The solution prints `cp` (chest pain type) as the most important feature by impurity
  decrease, with 39% of the total. By permutation `oldpeak` comes first (0.091 against
  0.080), a gap of less than one test row.
- The plot file is written.

---

## Common Pitfalls

- Summing node impurity instead of the impurity decrease (parent minus weighted children).
- Weighting by raw sample counts and forgetting to divide by the root count (or normalize).
- Shuffling the column in place in the original array, which corrupts later repeats.
- Shuffling X and y together; only one feature column should move.

---

## Further Exploration

- Add a column of random noise and see which importance ranks it higher.
- Compare importances of a depth-2 and a full-depth tree.
