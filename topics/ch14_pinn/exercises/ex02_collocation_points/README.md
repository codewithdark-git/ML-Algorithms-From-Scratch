# Exercise 2: Number of Collocation Points

**Chapter:** 14 - Physics-Informed Neural Networks
**Difficulty:** Easy
**Path:** `topics/ch14_pinn/exercises/ex02_collocation_points`

---

## Task Description

Retrain the chapter's PINN for u''(x) = -pi^2 sin(pi x), u(0) = u(1) = 0, with only 5
collocation points, then with 50. Compare how closely each version matches the exact
solution sin(pi x), especially between the collocation points.

---

## Learning Objectives

- Explain that collocation points are the only places the physics is enforced.
- Measure the residual both at the collocation points and on a dense grid, and use
  the ratio to detect "overfitting the physics".
- Compare error against the exact solution for different collocation budgets,
  averaged over several seeds.

---

## Starter Guide

`starter.py` contains the chapter's network, losses and training loop (training uses
backpropagation through the finite-difference loss, which gives the same gradient as
the chapter's `numerical_gradient`, only much faster). The TODOs are:

1. `solve_with_n_collocation`: build the chapter's [1, 8, 1] network, draw `n` uniform collocation points with
   `np.random.default_rng(seed)`, train for 1500 epochs at lr 0.005, and return the
   MSE / max error on 200 evenly spaced points plus the physics loss at the
   collocation points (`physics_loss_train`) and on the dense grid (`physics_loss_dense`).
2. `compare_collocation_counts`: average those numbers over a few seeds.

---

## Acceptance Criteria

With 20 points and seed 42 the solution reproduces the chapter's MSE of 7.1e-5. Averaged
over the seeds 0, 1, 2, 3 and 42 it prints:

| points | MSE | max error | physics loss at the points | physics loss on the dense grid |
|---|---|---|---|---|
| 5 | 2.8e-4 | 0.025 | 0.0036 | 0.26 |
| 50 | 1.2e-4 | 0.020 | 0.034 | 0.051 |

The tests check that:

- 50 points give a lower mean MSE than 5, and both stay below 1e-3;
- with 5 points the physics loss on the dense grid is more than 3x that of 50 points and more
  than 10x the loss at the 5 points themselves: the equation holds only where it was enforced;
- with 50 points the dense physics loss is within 3x of the training physics loss.
- Collocation points are reproducible for a fixed seed and lie in [0, 1].

### Run Commands

```bash
python scripts/run_exercise.py --chapter 14 --exercise 2 --variant starter
python scripts/run_exercise.py --chapter 14 --exercise 2 --variant solution
python -m pytest topics/ch14_pinn/exercises/ex02_collocation_points/test_ch14_ex02_collocation_points.py -v
```

---

## Common Pitfalls

- Judging the 5-point model by its training physics loss: it is often *lower* than
  the 50-point model's, because 5 residuals are easy to drive to zero.
- Evaluating only at the collocation points; always check a dense grid.
- Comparing single runs: with 5 random points the result depends strongly on where
  the points land. With seed 0, 5 points even give the lower MSE. Average over seeds.

---

## Further Exploration

- Use evenly spaced instead of random collocation points and compare the 5-point case.
- Sweep n = 3, 5, 10, 20, 50 and plot dense-grid error against n.
