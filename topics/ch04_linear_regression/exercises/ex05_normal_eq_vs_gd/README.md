# Exercise 4.5: Normal Equation vs Gradient Descent

**Chapter:** 4 - Linear Regression
**Difficulty:** Medium
**Path:** `topics/ch04_linear_regression/exercises/ex05_normal_eq_vs_gd`

---

## Task Description

Fit the same data with `fit_normal_equation()` instead of `fit()`. Compare the learned
parameters, and time both methods with Python's `time` module. Which gives more accurate
parameters, and which is faster? Then generate a larger data set of 10,000 examples and repeat.
Does the answer change?

---

## Learning Objectives

- Compare an exact and an iterative method on the same data.
- Tell the error of the algorithm (gap to the exact fit) apart from the error caused by noise
  (gap to the true parameters).
- Time code with `time.perf_counter` and repeated runs.

---

## Starter Guide

`starter.py` provides `make_house_data`, the chapter's data for any number of houses. You
write:

1. `fit_exact`: slope and intercept from `fit_normal_equation`.
2. `fit_gd_raw` and `fit_gd_scaled`: the chapter's two gradient descent runs.
3. `timed`: the parameters and the median time of several calls.

### Run Commands

Run these from the repository root.

```bash
# Run your attempt
python scripts/run_exercise.py --chapter 4 --exercise 5 --variant starter

# Run the reference solution
python scripts/run_exercise.py --chapter 4 --exercise 5 --variant solution

# Run the tests (they check solution.py)
python -m pytest topics/ch04_linear_regression/exercises/ex05_normal_eq_vs_gd/test_ch04_ex05_normal_eq_vs_gd.py -v
```

---

## Acceptance Criteria

The tests check that:

- the exact fit reproduces the chapter: slope 195.40, intercept 58,751.75;
- gradient descent on the standardized size matches it to a relative error of `1e-8`, for 100
  and for 10,000 examples;
- gradient descent on the raw size gives the chapter's 220.69 and 10.53;
- the gap to the exact slope shrinks as the iterations grow;
- noise-free data gives back 200 and 50,000;
- on 100 examples the Normal Equation is at least five times faster (in our run about 500
  times).

In our run the Normal Equation took 0.1 ms, 0.4 ms and 9 ms for 100, 10,000 and 100,000
examples, and standardized gradient descent 65 ms, 172 ms and 3.3 s. The answer does not change
with more rows. Your times will differ.

---

## Common Pitfalls

- Judging accuracy by the distance to 200 and 50,000 alone. The exact fit misses them too,
  because the sample is noisy.
- Timing a single call. The first one is often slower; use the median of several.
- Believing that the Normal Equation gets slow with many rows. Its `O(n^3)` counts features,
  not examples. Exercise 4.6 measures this.

---

## Further Exploration

- Use `tol` to stop gradient descent as soon as it has converged, and time it again.
- Replace the maintained `fit_normal_equation`, which calls `np.linalg.lstsq`, by the chapter's
  `np.linalg.solve(X.T @ X, X.T @ y)` and compare the times.
