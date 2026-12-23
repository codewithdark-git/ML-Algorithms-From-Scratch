# Exercise 4.1: Large Learning Rate

**Chapter:** 4 - Linear Regression
**Difficulty:** Easy
**Path:** `topics/ch04_linear_regression/exercises/ex01_large_lr`

---

## Task Description

Set the learning rate to 0.001, which is 10,000 times the rate used in the chapter, and train
the model on the same synthetic house data. Does the cost converge, diverge or oscillate?
Plot the cost curve over 10,000 iterations and explain what you see.

---

## Learning Objectives

- Recognize divergence in a cost history.
- Compute the largest stable learning rate, `2 / lambda_max`, from the data.
- Predict how fast the cost grows above that limit.
- Explain why the same rate is safe once the feature is standardized.

---

## Starter Guide

`starter.py` provides `make_house_data`, which draws the same 100 houses as the chapter's
listing. You write:

1. `cost_curve`: train `ml_from_scratch.LinearRegression` and return the cost before training
   followed by `cost_history_`.
2. `classify`: label a curve `"diverged"`, `"oscillating"` or `"decreasing"`.
3. `stability_limit`: `2 / lambda_max`, where `lambda_max` is the largest eigenvalue of
   `X^T X / m` with the column of ones.
4. `plot_curves`: the cost on a log scale, saved to
   `figures/generated/large_lr_cost_curve.png`.

### Run Commands

Run these from the repository root.

```bash
# Run your attempt
python scripts/run_exercise.py --chapter 4 --exercise 1 --variant starter

# Run the reference solution
python scripts/run_exercise.py --chapter 4 --exercise 1 --variant solution

# Run the tests (they check solution.py)
python -m pytest topics/ch04_linear_regression/exercises/ex01_large_lr/test_ch04_ex01_large_lr.py -v
```

---

## Acceptance Criteria

The tests check that:

- the data equals the book's listing;
- at 0.001 the cost diverges, overflows within 100 iterations and grows by
  `(1 - alpha * lambda_max)^2` per iteration;
- 0.9 times the limit gives a falling cost, and 1.1 times the limit diverges;
- 0.001 is stable on the standardized feature;
- `classify` handles `nan`, a rising curve and a flat curve.

The solution finds a limit of 4.5e-07. At 0.001 the cost grows about 2e7 times per iteration
and overflows after 41 iterations, so the other 9,959 never run.

---

## Common Pitfalls

- Plotting the cost on a linear axis. Only the last point before the overflow is visible.
- Expecting the cost to go up and down. The weights jump from side to side, but the cost of a
  diverging batch run rises at every step.
- Reading "0.001 is too large" as a general rule. The limit depends on the scale of the
  features.
- Being surprised by a `RuntimeWarning`. The maintained class warns and stops when the cost
  is no longer finite.

---

## Further Exploration

- Try a rate between `1 / lambda_max` and `2 / lambda_max` and plot the coefficient: it jumps
  over its best value at every step, yet the cost falls.
- Express the size in thousands of square feet. What is the limit now?
