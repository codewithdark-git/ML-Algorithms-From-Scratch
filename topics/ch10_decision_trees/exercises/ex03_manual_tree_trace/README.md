# Exercise 3: Manual Tree Trace

**Chapter:** 10 - Decision Trees  
**Difficulty:** Medium  
**Path:** `topics/ch10_decision_trees/exercises/ex03_manual_tree_trace`

---

## Task Description

From the book: build a small synthetic dataset of 20-30 points and print the full
tree structure. Pick one test example and trace it through the tree by hand.
Check that your predicted class matches `tree.predict()`.

The solution uses 24 two-feature points (`make_toy_data(seed=3)`), also recomputes
the root split by hand (every midpoint of every feature scored by weighted Gini
gain), and traces the point `x = [3.1, 2.4]`.

---

## Learning Objectives

- Compute Gini impurity, entropy and the weighted Gini gain of a split by hand.
- Reproduce the tree's root split with an exhaustive midpoint search.
- Walk `model.tree_` from the root to a leaf using `feature`, `threshold`, `left`, `right`.
- Verify the hand trace against `predict()`.

---

## Starter Guide

`make_toy_data()` is provided. The TODOs are:

1. `gini(y)` and `entropy(y)`.
2. `split_gain(X, y, feature, threshold)` - parent Gini minus weighted child Gini.
3. `best_split(X, y)` - exhaustive search, returns `(feature, threshold, gain)`.
4. `tree_to_text(node)` - print the full tree.
5. `trace(node, x)` - list the decisions taken and return the leaf class.

### Run Commands

```bash
# Run starter
python scripts/run_exercise.py --chapter 10 --exercise 3 --variant starter

# Run solution
python scripts/run_exercise.py --chapter 10 --exercise 3 --variant solution

# Run tests
python -m pytest topics/ch10_decision_trees/exercises/ex03_manual_tree_trace/test_ch10_ex03_manual_tree_trace.py -v
```

---

## Acceptance Criteria

- `gini([0,0,1,1]) == 0.5`, `entropy([0,0,1,1]) == 1.0`, `entropy([0,0,0,1]) ~= 0.8113` (1e-6).
- The hand-computed best split has the same gain (1e-12) and the same feature and
  threshold as the root of a `max_depth=1` tree.
- `trace` returns the same class as `predict` for all training points and 20 random probes.
- The printed tree has exactly one more leaf than internal nodes.

---

## Common Pitfalls

- Using raw values instead of midpoints between sorted unique values as thresholds.
- Forgetting to weight child impurities by their sample counts.
- Sending `x == threshold` to the right; the tree uses `<=` for the left branch.
- Ties: two splits can have equal gain. The tree checks features in column order and
  thresholds from low to high and keeps the first, so scan in the same order.

---

## Further Exploration

- Repeat the hand search at the root's left child and compare with the tree.
- Redo the trace with `criterion="entropy"` and see whether the path changes.
