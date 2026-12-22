# Exercise 5: Polynomial Kernel Comparison

**Chapter:** 9 - Support Vector Machines  
**Difficulty:** Hard  
**Path:** `topics/ch09_svm/exercises/ex05_polynomial_kernel`

---

## Task Description

From the book: build a dataset whose labels follow `y = sign(x1^2 + x2^2 - 1)`. Train
SVMs with polynomial kernels of degree 1, 2 and 4, and plot the decision boundaries.
Which degree matches the true boundary? Does degree 4 overfit?

The labels carry no noise. The solution uses `C = 10`, `gamma = 1`, `coef0 = 1`, and
averages 5 datasets each for 40 and for 200 training points.

---

## Learning Objectives

- Match the degree of a polynomial kernel to the shape of a boundary.
- Explain what `coef0` adds to the kernel.
- Judge overfitting from the gap between training and test accuracy at two sample sizes.

---

## Starter Guide

The function outlines and constants are provided. The TODOs are:

1. `make_circle_labels(n_samples, seed)` - points in a square with labels -1 and +1.
2. `fit_degree(X, y, degree)` - polynomial-kernel SVM.
3. `compare_degrees(n_train, n_repeats)` - mean accuracies and support vectors per degree.
4. `plot_boundaries(X, y)` - one panel per degree with the true circle.

### Run Commands

```bash
# Run starter
python scripts/run_exercise.py --chapter 9 --exercise 5 --variant starter

# Run solution
python scripts/run_exercise.py --chapter 9 --exercise 5 --variant solution

# Run tests
python -m pytest topics/ch09_svm/exercises/ex05_polynomial_kernel/test_ch09_ex05_polynomial_kernel.py -v
```

---

## Acceptance Criteria

- Degree 1 scores no more than 0.03 above the constant answer (about 0.80).
- Degree 2 scores above 0.96 on test data with 200 points, and its boundary lies between radius 0.8 and 1.2 in 16 directions.
- Degree 4 fits the training data at least as well as degree 2 and stays within 0.02 of it on test data. The solution prints 0.940 against 0.950 with 40 points and 0.984 for both with 200: a mild overfit that more data removes.
- Predictions agree with scikit-learn's `SVC` on more than 99% of the points.
- The figure `figures/generated/polynomial_kernel_comparison.png` is written.

---

## Common Pitfalls

- Leaving `coef0` at 0, which drops the lower-order terms.
- Calling degree 4 overfitted because its training accuracy is 1.0. Compare test accuracies.
- Drawing conclusions from one dataset; the differences are about one point of accuracy.

---

## Further Exploration

- Flip 10% of the training labels and compare the degrees again.
- Move the center of the circle to (1, 0) and try `coef0=0` against `coef0=1`.
