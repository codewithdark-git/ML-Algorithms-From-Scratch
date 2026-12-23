# Exercise 6: Nonlinear Boundary

**Chapter:** 10 - Decision Trees  
**Difficulty:** Hard  
**Path:** `topics/ch10_decision_trees/exercises/ex06_nonlinear_boundary`

---

## Task Description

From the book: generate a dataset where a circle separates the classes: class 1 inside,
class 0 outside. Train a decision tree and count how many splits it needs to approximate
the circular boundary. Compare a shallow tree (depth 3) with a deep tree (depth 8). How
does depth change the quality of the approximation?

The solution draws 600 training points in the square [-1.6, 1.6]^2 around the unit
circle. Besides test accuracy it measures the **area error**: the share of the square
that the tree labels differently from the true circle.

---

## Learning Objectives

- Explain why a tree builds a curved boundary from axis-aligned rectangles.
- Count splits and leaves by walking `model.tree_`.
- Measure a boundary against a known truth on a grid.

---

## Starter Guide

`make_circle_data()` and `grid()` are provided. The TODOs are:

1. `count_splits(node)` and `count_leaves(node)`.
2. `area_error(model)` - disagreement with the true circle on a grid.
3. `fit_depths(...)` - one tree per depth with splits, leaves, accuracy and area error.
4. `plot_boundaries(...)` - decision regions with the circle on top.

### Run Commands

```bash
# Run starter
python scripts/run_exercise.py --chapter 10 --exercise 6 --variant starter

# Run solution
python scripts/run_exercise.py --chapter 10 --exercise 6 --variant solution

# Run tests
python -m pytest topics/ch10_decision_trees/exercises/ex06_nonlinear_boundary/test_ch10_ex06_nonlinear_boundary.py -v
```

---

## Acceptance Criteria

- Labels follow `x1^2 + x2^2 < 1`, and about 31% of the points are inside.
- Every tree has one more leaf than splits, and at most `2^depth - 1` splits.
- The depth-8 tree has more splits, a higher test accuracy (at least 0.9) and a lower area error than the depth-3 tree. The solution prints 6 splits and 0.835 for depth 3, 19 splits and 0.958 for depth 8.
- The figure `figures/generated/circle_boundary_depths.png` is written.

---

## Common Pitfalls

- Counting all nodes instead of internal nodes.
- Expecting `2^depth - 1` splits: pure nodes stop early.
- Increasing depth without more data. Once every leaf is pure, extra depth changes nothing.

---

## Further Exploration

- Add the feature `x1^2 + x2^2`. How many splits does the tree need now?
- Plot area error against the number of training points for a tree without a depth limit.
