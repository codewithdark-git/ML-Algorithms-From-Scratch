# Exercise 3.5: Momentum

**Chapter:** 3 - Gradient Descent
**Difficulty:** Hard
**Path:** `topics/ch03_gradient_descent/exercises/ex05_momentum`

---

## Task Description

Add momentum (`v <- beta * v + gradient`, `w <- w - alpha * v`) with `beta = 0.9` to
mini-batch gradient descent. Compare convergence speed with and without momentum on a badly
conditioned problem. To build one, scale a single feature by 10, which stretches the cost
surface into a narrow ellipse. Check whether momentum moves faster along the long, narrow
valley, and by how much.

---

## Learning Objectives

- Implement the velocity update and recover plain mini-batch descent with `beta = 0`.
- Build a badly conditioned problem and measure its condition number.
- Explain why the steep direction limits the learning rate while the shallow one sets the
  training time.
- Compare two optimizers fairly, at the same learning rate and at the best rate for each.

---

## Starter Guide

`starter.py` provides `make_elongated_data` (`y = 1 + 2 x1 - 1.5 x2 + noise`, with `x1` scaled by
10) and `least_squares_weights`. You write:

1. `minibatch_momentum`: the training loop. Return the weights and the path after every
   update.
2. `condition_number`, `excess_cost` (cost above the minimum along a path) and
   `updates_to_reach` (first update within a tolerance).
3. `sweep`: updates needed for `beta` 0 and 0.9 at every rate in `LEARNING_RATES`.
4. `plot_runs`: both paths over the cost contours, saved to
   `figures/generated/momentum_comparison.png`.

### Run Commands

Run these from the repository root.

```bash
# Run your attempt
python scripts/run_exercise.py --chapter 3 --exercise 5 --variant starter

# Run the reference solution
python scripts/run_exercise.py --chapter 3 --exercise 5 --variant solution

# Run the tests (they check solution.py)
python -m pytest topics/ch03_gradient_descent/exercises/ex05_momentum/test_ch03_ex05_momentum.py -v
```

---

## Acceptance Criteria

The tests check that:

- `beta = 0.9` matches `ml_from_scratch.MomentumOptimizer`, and `beta = 0` matches
  `minibatch_gradient_descent`, to within `1e-10` for the same seed;
- the condition number is between 80 and 130 with the stretched feature and below 1.5
  without stretching;
- for three seeds, momentum needs less than a fifth of the updates at rate 0.005, and less
  than half at the best rate for each;
- `updates_to_reach` returns `None` when the tolerance is never met;
- `momentum` outside `[0, 1)` raises `ValueError`.

The solution prints 338 updates without momentum and 35 with it at rate 0.005 (9.7 times
faster). With the best rate for each it is 79 against 35 (2.3 times faster). At rates 0.015
and 0.02 momentum is no faster: the noise of the mini-batches, amplified by the velocity, keeps it
above the tolerance.

---

## Common Pitfalls

- Standardizing the features. That removes the narrow valley, and with it the effect you want
  to see.
- Reporting only the comparison at one learning rate. Momentum multiplies the long-run step
  by `1 / (1 - beta) = 10`, so part of the gain is simply a larger step.
- Resetting the velocity at every batch or epoch.
- Expecting a smooth path. Momentum overshoots along the steep direction and swings across
  the valley before it settles.

---

## Further Exploration

- Try `beta` 0.5, 0.8, 0.95 and 0.99 at the same learning rate.
- Scale the feature by 3 and by 30. How does the speed-up change with the condition number?
- Implement Nesterov momentum, which takes the gradient at the look-ahead point.
