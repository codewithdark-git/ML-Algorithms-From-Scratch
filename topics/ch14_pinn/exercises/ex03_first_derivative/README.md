# Exercise 3: First Derivative Extension

**Chapter:** 14 - Physics-Informed Neural Networks
**Difficulty:** Medium
**Path:** `topics/ch14_pinn/exercises/ex03_first_derivative`

---

## Task Description

Extend the chapter's `second_derivative` function so it can also compute a first
derivative with the central difference [u(x + h) - u(x - h)] / (2h), and use it to
solve a first-order differential equation of your choice.

The solution solves three linear first-order ODEs u' + a(x) u = b(x) on [0, 1], each
with a single initial value: u' = -u (exp(-x)), u' = -2xu (exp(-x^2)) and
u' = cos x (sin x).

---

## Learning Objectives

- Implement and verify a central-difference first derivative of a network output.
- Write the physics residual for a first-order ODE with a variable coefficient.
- Recognise that a first-order equation needs one condition, not two.
- Derive the backpropagation weights for a new finite-difference stencil.

---

## Starter Guide

`starter.py` provides the chapter's network, second derivative, losses and training
loop. The TODOs are:

1. `first_derivative` and `derivative(order=1|2)` (raise `ValueError` otherwise).
2. `first_order_residual`: u' + a(x) u - b(x).
3. `first_order_loss_and_gradients`: like `loss_and_gradients`, with the stencil
   weights 1/(2h), a(x), -1/(2h) on u(x + h), u(x), u(x - h).
4. `solve_first_order`: one data point u(0) = u0, 20 random collocation points,
   [1, 10, 10, 1] network, lr 0.01, 3000 epochs.

---

## Acceptance Criteria

- `first_derivative(x^3)` equals 3x^2 within 1e-6; `derivative(order=2)` equals 6x
  within 1e-4; `order=3` raises `ValueError`.
- Backpropagated gradients of the first-order loss match `numerical_gradient` within
  0.1% (relative to the largest entry).
- u' = -u, u(0) = 1: MSE against exp(-x) below 1e-3 (observed about 1e-5), max error
  below 0.05, u(0) within 0.02 of 1.
- `main()`: all three ODEs reach MSE below 1e-3.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 14 --exercise 3 --variant starter
python scripts/run_exercise.py --chapter 14 --exercise 3 --variant solution
python -m pytest topics/ch14_pinn/exercises/ex03_first_derivative/test_ch14_ex03_first_derivative.py -v
```

---

## Common Pitfalls

- Using a one-sided difference (u(x + h) - u(x)) / h: it is only first-order accurate.
- Supplying two boundary values for a first-order ODE: the problem becomes
  over-determined and the data and physics losses fight each other.
- Forgetting the a(x) u(x) term's contribution to the gradient (the centre copy of
  the collocation points gets weight a(x), not zero).

---

## Further Exploration

- Use the first derivative for a Neumann boundary condition, e.g. u'(1) = 0, in the
  second-order Poisson problem.
- Try a nonlinear ODE such as the logistic equation u' = u(1 - u); the residual
  gradient then needs the chain rule through u^2.
