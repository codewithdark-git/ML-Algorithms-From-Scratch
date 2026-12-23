# Exercise 1: Different Forcing Function

**Chapter:** 14 - Physics-Informed Neural Networks
**Difficulty:** Easy
**Path:** `topics/ch14_pinn/exercises/ex01_different_forcing`

---

## Task Description

Change the forcing function f(x) and the boundary conditions of the chapter's
Poisson problem u''(x) = f(x) on [0, 1] so they match a different exact solution,
for example f(x) = -2 with u(0) = u(1) = 0, whose solution is u(x) = x(1 - x).
Check that the PINN recovers the new solution accurately.

The solution solves four problems with the same [1, 10, 10, 1] tanh network and 20
collocation points: the chapter's sin(pi x) case, x(1 - x), x^3 - x (f = 6x), and
1 + x (f = 0 with non-zero boundary values u(0) = 1, u(1) = 2).

---

## Learning Objectives

- Pose a new boundary-value problem as data loss (boundary values) plus physics loss
  (residual u'' - f at collocation points).
- Implement the finite-difference second derivative and the residual for any f.
- Measure the PINN's error against an exact solution (MSE and max error on 100 points).
- Explain why the learning rate that suits one forcing function can be too small for
  another.

---

## Starter Guide

`starter.py` provides the `SimpleNN` class (tanh MLP with `forward`,
`forward_with_cache` and `backward`) and the list of forcing cases. The TODOs are:

1. `second_derivative`, `physics_residual`, `data_loss`, `physics_loss` (as in the chapter).
2. `loss_and_gradients`: the gradient of `data + lambda * physics`. Instead of the
   chapter's slow `numerical_gradient`, backpropagate through the finite-difference
   loss: stack the boundary points and the three shifted copies of the collocation
   points, run one forward pass, and feed dLoss/dOutput to `nn.backward`.
3. `numerical_gradient`: the chapter's version, used to check step 2.
4. `train_pinn` and `solve_poisson`.

Seed everything with `np.random.default_rng(seed)`.

---

## Acceptance Criteria

- `second_derivative` of 3x^2 equals 6 within 1e-4.
- Backpropagated gradients match `numerical_gradient` within 1% (relative to the
  largest entry) on a [1, 4, 4, 1] network.
- f = -2, u(0) = u(1) = 0: MSE against x(1 - x) below 1e-3 and max error below 0.05
  (observed MSE about 1e-5), and the total loss decreases.
- f = 0, u(0) = 1, u(1) = 2: predicted boundary values within 0.05 and MSE below 1e-3.
- `main()` solves all four problems with MSE below 1e-2 in well under a minute.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 14 --exercise 1 --variant starter
python scripts/run_exercise.py --chapter 14 --exercise 1 --variant solution
python -m pytest topics/ch14_pinn/exercises/ex01_different_forcing/test_ch14_ex01_different_forcing.py -v
```

---

## Common Pitfalls

- Reusing the chapter's [1, 8, 1] network with 1500 epochs: for f = -2 the gradients are
  smaller than for -pi^2 sin(pi x) and the network is still far from x(1 - x) (MSE about
  5e-3, against 7e-5 in the chapter's problem). The same network with 3000 epochs reaches
  1.5e-4, and the solution's [1, 10, 10, 1] about 1e-5.
- Forgetting to change the boundary data together with f: the physics loss alone
  only fixes u up to a straight line a + b x.
- Writing f as a constant (`lambda x: -2.0`) so it does not broadcast to the
  collocation array shape; use `-2.0 + 0.0 * x`.

---

## Further Exploration

- Try a forcing term with several oscillations, e.g. f = -(3 pi)^2 sin(3 pi x), and
  see how many collocation points and how wide a network it needs.
- Replace the Dirichlet data at x = 1 with a derivative condition (see Exercise 3).
