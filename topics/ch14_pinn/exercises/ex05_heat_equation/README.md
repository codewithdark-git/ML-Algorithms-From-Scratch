# Exercise 5: Heat Equation

**Chapter:** 14 - Physics-Informed Neural Networks
**Difficulty:** Hard
**Path:** `topics/ch14_pinn/exercises/ex05_heat_equation`

---

## Task Description

Add a time dimension to the network, so the input becomes (x, t) instead of x alone,
and implement the residual of the heat equation u_t = alpha u_xx, where alpha is the
thermal diffusivity. Sample collocation points across space and time, and use data
points for the initial temperature at t = 0.

The solution uses alpha = 0.1 on [0, 1] x [0, 1], u(x, 0) = sin(pi x) and
u(0, t) = u(1, t) = 0, whose exact solution is exp(-alpha pi^2 t) sin(pi x).

---

## Learning Objectives

- Build a PINN with a two-dimensional (space-time) input.
- Write finite-difference stencils for u_t and u_xx of a network output, and verify
  them on a known solution.
- Assemble initial-condition and boundary data plus space-time collocation points.
- Compare plain gradient descent with Adam on a harder PINN loss.

---

## Starter Guide

`starter.py` provides `SimpleNN`, `numerical_gradient`, `make_heat_data` (20 initial
points, 10 boundary times per end, 100 uniform collocation points) and an `Adam`
class. The TODOs:

1. `heat_exact` and `heat_residual` (central difference in t, second difference in
   x, step h = 1e-3).
2. `heat_loss_and_gradients`: one forward pass over the data and the five shifted
   copies of the collocation points, then `nn.backward` with the stencil weights.
3. `solve_heat`: train a [2, 16, 16, 1] network for 2000 steps (Adam, lr 0.01) and
   measure the error on a 41 x 21 grid.

---

## Acceptance Criteria

- The residual of the exact solution is below 1e-4 at 50 random points.
- Backpropagated gradients match `numerical_gradient` within 0.1%.
- Adam, 2000 epochs, seed 42: grid MSE below 1e-3 (observed about 4e-6), max error
  below 0.1, u(0.5, 1) within 0.05 of exp(-0.1 pi^2) = 0.373, and lower than u(0.5, 0).
- An unknown optimizer name raises `ValueError`.
- `main()` shows Adam beating plain gradient descent (observed MSE 4e-6 vs 2e-2).

### Run Commands

```bash
python scripts/run_exercise.py --chapter 14 --exercise 5 --variant starter
python scripts/run_exercise.py --chapter 14 --exercise 5 --variant solution
python -m pytest topics/ch14_pinn/exercises/ex05_heat_equation/test_ch14_ex05_heat_equation.py -v
```

---

## Common Pitfalls

- Supplying only the initial condition: without the boundary data at x = 0 and
  x = 1 the problem has no unique solution.
- Shifting both coordinates at once: u_t must shift only t and u_xx only x.
- Using the chapter's plain gradient descent unchanged: at lr 0.01 it is still far off
  after 2000 epochs in this 2-D problem.
- Taking h too small in single precision; the solution uses float64 and h = 1e-3.

---

## Further Exploration

- Make alpha a trainable parameter and recover it from interior measurements (see the
  extra Exercise 7).
- Increase alpha or t_max and watch how many collocation points are needed.
