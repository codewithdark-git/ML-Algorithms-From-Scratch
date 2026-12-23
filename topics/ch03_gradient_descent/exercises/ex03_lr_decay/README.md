# Exercise 3.3: Learning Rate Decay

**Chapter:** 3 - Gradient Descent
**Difficulty:** Medium
**Path:** `topics/ch03_gradient_descent/exercises/ex03_lr_decay`

---

## Task Description

Add the 1/t decay schedule `alpha(t) = alpha_0 / (1 + d * t)` to the SGD function. Here
`alpha_0` is the initial learning rate, `d` is the decay rate and `t` counts epochs from 0.
Compare convergence with and without decay, starting from the same initial learning rate.
Plot the weight path in 2D for both runs and check whether the decaying version settles
closer to the minimum.

---

## Learning Objectives

- Add a learning rate schedule to an SGD loop without changing anything else.
- Record and plot a weight path.
- Explain why SGD with a constant rate keeps moving around the minimum.
- Tell the minimum of the cost (least squares) apart from the weights that generated the
  data.

---

## Starter Guide

`starter.py` provides `make_data` (`y = 1 + 2 x1 - x2 + noise`, 200 examples) and
`least_squares_weights`, the exact minimum. You write:

1. `sgd_with_decay`: plain SGD in which epoch `t` uses `alpha_0 / (1 + d * t)`. Return the
   weights, the average cost per epoch and the weight path.
2. `distances`: the distance from every point of a path to a target.
3. `plot_runs`: both paths in the `(w1, w2)` plane, saved to
   `figures/generated/lr_decay_comparison.png`.

### Run Commands

Run these from the repository root.

```bash
# Run your attempt
python scripts/run_exercise.py --chapter 3 --exercise 3 --variant starter

# Run the reference solution
python scripts/run_exercise.py --chapter 3 --exercise 3 --variant solution

# Run the tests (they check solution.py)
python -m pytest topics/ch03_gradient_descent/exercises/ex03_lr_decay/test_ch03_ex03_lr_decay.py -v
```

---

## Acceptance Criteria

The tests check that:

- with `d=0` the weights match `ml_from_scratch.stochastic_gradient_descent` to within
  `1e-10` for the same seed;
- the rate changes once per epoch and follows the formula, on a one-example problem that
  can be solved by hand;
- for three seeds, the mean distance to the minimum over the last 20 of 60 epochs is less
  than a quarter of the constant-rate value with `d=1`;
- the path starts at zero and ends at the returned weights;
- a negative decay rate raises `ValueError`.

The solution (`alpha_0 = 0.1`, 100 epochs) prints a mean distance over the last 20 epochs of
0.185 without decay, 0.029 with `d = 0.1` and 0.002 with `d = 1`.

---

## Common Pitfalls

- Measuring the distance to the true weights `(1, 2, -1)`. The minimum for this sample is
  0.045 away from them because of the noise, so no schedule can bring that distance to
  zero.
- Comparing only the last epoch. A constant-rate run can end close to the minimum by luck;
  average over the last epochs.
- Using a different seed for each run. The row orders then differ too.
- Counting `t` in updates while choosing `d` for epochs: with 200 examples the rate would
  fall 200 times faster.

---

## Further Exploration

- Make `d` very large. When does the run stop short of the minimum?
- Replace the schedule by `"step"` or `"cosine"` from
  `ml_from_scratch.learning_rate_schedule`.
- Average the weights of the last epochs of the constant-rate run and compare.
