# Exercise 2: Gamma Sweep

**Chapter:** 9 - Support Vector Machines  
**Difficulty:** Easy  
**Path:** `topics/ch09_svm/exercises/ex02_gamma_sweep`

---

## Task Description

From the book: on the moons dataset, train RBF SVMs with `gamma` in {0.1, 1, 10} and
`C = 1`. Plot all three decision boundaries. Explain how `gamma` changes the
complexity of the boundary and the number of support vectors.

The training set is the one from the chapter: `make_moons(n_samples=100, noise=0.1,
random_state=42)`. Another 1,000 points from the same generator are the test set.

---

## Learning Objectives

- Fit an RBF `KernelSVM` and read `support_` and `alpha_`.
- Describe the boundary as `gamma` grows, from almost straight to following single points.
- Separate the two reasons for support vectors: margin violations and local coverage.

---

## Starter Guide

`load_moons()` and `grid_points()` are provided. The TODOs are:

1. `gamma_sweep(...)` - one fit per `gamma` with accuracies, support vectors and multipliers at `C`.
2. `plot_sweep(...)` - one panel per `gamma`.

### Run Commands

```bash
# Run starter
python scripts/run_exercise.py --chapter 9 --exercise 2 --variant starter

# Run solution
python scripts/run_exercise.py --chapter 9 --exercise 2 --variant solution

# Run tests
python -m pytest topics/ch09_svm/exercises/ex02_gamma_sweep/test_ch09_ex02_gamma_sweep.py -v
```

---

## Acceptance Criteria

- Training accuracy rises with `gamma`; at `gamma = 1` it is 0.98, the value the chapter prints.
- The support-vector count is not monotone: the solution prints 50, 29 and 39.
- Predictions agree with scikit-learn's `SVC` on more than 99% of the test points.
- With `gamma = 1e5` every training point is a support vector and training accuracy is 1.0, but test accuracy is well below that of `gamma = 10`.
- The figure `figures/generated/gamma_sweep.png` is written.

---

## Common Pitfalls

- Claiming that more `gamma` always means more support vectors. A stiff boundary (`gamma = 0.1`) has many points inside its margin.
- Judging `gamma` by training accuracy.
- Comparing `gamma` values across differently scaled data; its meaning depends on the distances.

---

## Further Exploration

- Repeat with `noise=0.25`. Does `gamma = 10` still have the best test accuracy?
- Add `C` as a second axis and draw a heatmap of test accuracy.
