# Exercise 4: Margin Width vs C

**Chapter:** 9 - Support Vector Machines  
**Difficulty:** Medium  
**Path:** `topics/ch09_svm/exercises/ex04_margin_width_vs_c`

---

## Task Description

From the book: for a linear SVM, write a method that computes the margin width
`2 / ||w||`, recovering `w = sum_i alpha_i y_i x_i` from the dual coefficients. Train
with `C` in {0.01, 0.1, 1, 10, 100} and plot margin width against `C`. Check that a
larger `C` gives a narrower margin.

The data is two overlapping Gaussian clusters (150 points). The solution cross-checks
the widths with `LinearSVM`, which learns `w` directly.

---

## Learning Objectives

- Turn the dual solution of a linear SVM into its weight vector.
- Show by experiment that the margin narrows as `C` grows.
- Compare a dual solver (SMO) with a primal solver (Pegasos).

---

## Starter Guide

`make_overlapping_data()` and the class outline `MarginSVM(KernelSVM)` are provided. The TODOs are:

1. `MarginSVM.weight_vector()` - `w` from `dual_coef_` and `support_vectors_`.
2. `MarginSVM.margin_width()` - `2 / ||w||`.
3. `plot_widths(...)` - width against `C` on a log axis.

### Run Commands

```bash
# Run starter
python scripts/run_exercise.py --chapter 9 --exercise 4 --variant starter

# Run solution
python scripts/run_exercise.py --chapter 9 --exercise 4 --variant solution

# Run tests
python -m pytest topics/ch09_svm/exercises/ex04_margin_width_vs_c/test_ch09_ex04_margin_width_vs_c.py -v
```

---

## Acceptance Criteria

- The width falls at every step from `C = 0.01` to `C = 100` (the solution prints 3.175 down to 0.991).
- The widths match scikit-learn's `SVC` within 1% and `LinearSVM` within 8%.
- `X @ w + b` reproduces `decision_function(X)`.
- `margin_width()` raises `ValueError` for a nonlinear kernel and `RuntimeError` before `fit`.
- The figure `figures/generated/margin_width_vs_C.png` is written.

---

## Common Pitfalls

- Computing `w` for an RBF kernel. Its weight vector lives in the feature space, not in the input space.
- Using separable data only: once no point violates the margin, a larger `C` changes nothing.
- Expecting `LinearSVM` to match exactly. It is stochastic and also shrinks the intercept, and it converges slowly for large `C`.

---

## Further Exploration

- Plot the number of support vectors on the same axis.
- Repeat on separable data and find the `C` above which the width stops changing.
