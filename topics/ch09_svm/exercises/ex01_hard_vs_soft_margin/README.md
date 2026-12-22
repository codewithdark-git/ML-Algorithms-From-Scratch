# Exercise 1: Hard vs Soft Margin

**Chapter:** 9 - Support Vector Machines  
**Difficulty:** Easy  
**Path:** `topics/ch09_svm/exercises/ex01_hard_vs_soft_margin`

---

## Task Description

From the book: generate a linearly separable dataset with no noise. Train a hard
margin SVM (`C = 10^6`) and a soft margin SVM (`C = 1`). Compare the number of
support vectors and the margin width `2 / ||w||`. Which model has the wider margin?
Which has fewer support vectors?

The data is 128 points in a square, labeled by the line `x1 + x2 = 0`, with an empty
band of half-width 0.25 around the line.

---

## Learning Objectives

- Recover `w` from the dual coefficients of a fitted linear-kernel SVM.
- Compute the margin width and check that a hard margin leaves no point inside it.
- Explain why the soft margin is wider and keeps more support vectors.

---

## Starter Guide

`make_separable_data()` is provided. The TODOs are:

1. `weight_vector(model)` - `w` from `dual_coef_` and `support_vectors_`.
2. `margin_width(model)` - `2 / ||w||`.
3. `fit_margins(X, y, C_values)` - one fit per `C` with accuracy, width and support-vector count.
4. A plot with the boundary and the lines `f(x) = -1` and `f(x) = +1`.

### Run Commands

```bash
# Run starter
python scripts/run_exercise.py --chapter 9 --exercise 1 --variant starter

# Run solution
python scripts/run_exercise.py --chapter 9 --exercise 1 --variant solution

# Run tests
python -m pytest topics/ch09_svm/exercises/ex01_hard_vs_soft_margin/test_ch09_ex01_hard_vs_soft_margin.py -v
```

---

## Acceptance Criteria

- The soft margin is wider and the hard margin has fewer support vectors (the solution prints widths 0.575 and 0.797, with 3 and 9 support vectors).
- The hard margin has training accuracy 1.0, no point inside the band, and width at least 0.5.
- Both widths match scikit-learn's `SVC` within 1%.
- Two single points 4 apart give a width of 4 and 2 support vectors.
- The figure `figures/generated/hard_vs_soft_margin.png` is written.

---

## Common Pitfalls

- Expecting the hard margin to be the wider one. It has more constraints, so it can only be narrower.
- Multiplying `dual_coef_` by the labels again. It already stores `alpha_i * y_i`.
- Using `selection="random"` with `C = 1e6`. The random pairing can need very many sweeps there; `"max_violation"` converges quickly.

---

## Further Exploration

- Lower `C` further and watch the margin grow and the training accuracy fall.
- Move one point across the line and fit `C = 1e6` again. What happens to the width?
