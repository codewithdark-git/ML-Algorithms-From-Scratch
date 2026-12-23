# Exercise 4.4: Cost History

**Chapter:** 4 - Linear Regression
**Difficulty:** Medium
**Path:** `topics/ch04_linear_regression/exercises/ex04_cost_history`

---

## Task Description

Modify the `fit()` method so that it saves the cost at each iteration in a list stored as
`self.cost_history_`. Keep `return self` as the last line. Plot cost against iteration number.
Check that the curve decreases monotonically when the learning rate is well tuned.

---

## Learning Objectives

- Record a training curve without computing anything twice.
- Test a curve for monotonic decrease in code, not by eye.
- Tell a stable learning rate (the curve falls) from a finished run (the curve is flat).

---

## Starter Guide

`starter.py` contains the chapter's `LinearRegression`, which already trains, and `make_data`,
the chapter's houses with a standardized size. You write:

1. The two missing lines in `fit`: create the list, and append `np.mean(errors**2) / 2` in the
   loop.
2. `increases`: the iterations at which the cost went up, ignoring rounding error.
3. `plot_histories`: the curves for several learning rates, saved to
   `figures/generated/cost_history.png`.

### Run Commands

Run these from the repository root.

```bash
# Run your attempt
python scripts/run_exercise.py --chapter 4 --exercise 4 --variant starter

# Run the reference solution
python scripts/run_exercise.py --chapter 4 --exercise 4 --variant solution

# Run the tests (they check solution.py)
python -m pytest topics/ch04_linear_regression/exercises/ex04_cost_history/test_ch04_ex04_cost_history.py -v
```

---

## Acceptance Criteria

The tests check that:

- `fit` returns `self` and stores one cost per iteration;
- the history equals that of `ml_from_scratch.LinearRegression` shifted by one step, and the
  first entry is the cost at zero weights;
- the cost never rises at rates 0.01, 0.1 and 1.0;
- at 2.05, just above the limit of 2, it rises at every step;
- calling `fit` twice starts a new history instead of extending the old one;
- the class still works with `fit_intercept=False`.

The solution also shows that a falling curve is not enough: after 500 iterations the cost at
rate 0.01 is 3.677e+08, against a minimum of 3.630e+08.

---

## Common Pitfalls

- Creating the list in `__init__`. A second call to `fit` then appends to the first run.
- Returning the history from `fit`. That breaks `model.fit(X, y).predict(X)`.
- Testing `cost[t + 1] <= cost[t]` exactly. After convergence the last digits move by rounding
  alone; allow a tiny relative tolerance.
- Mixing up "before" and "after" the update. The solution records the cost before it, the
  maintained class after it.

---

## Further Exploration

- Add a `tol` argument that stops training when the cost changes by less than `tol`.
- Record the cost on a held-out set as well and plot both curves.
