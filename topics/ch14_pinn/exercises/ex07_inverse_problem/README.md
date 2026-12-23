# Exercise 7: Inverse Problem

**Chapter:** 14 - Physics-Informed Neural Networks
**Difficulty:** Hard (repository extra, not in the book's exercise list)
**Path:** `topics/ch14_pinn/exercises/ex07_inverse_problem`

---

## Task Description

So far the equation was known and the PINN found its solution. Now a coefficient of the
equation is unknown and the solution has been measured at a few points. The data obey
k u''(x) = -pi^2 sin(pi x) on [0, 1] with u(0) = u(1) = 0, so u(x) = sin(pi x) / k.

Given 8 measurements of u inside the interval, train the network weights and k together and
recover k. The true value is 2. Then try noisy measurements, and boundary values alone.

---

## Learning Objectives

- Treat an unknown physical coefficient as one more trainable parameter.
- Derive the gradient of the physics loss with respect to that coefficient.
- Balance a data loss and a physics loss of very different size.
- Recognize when the data cannot determine the coefficient.

---

## Starter Guide

`starter.py` provides `SimpleNN`, `second_derivative`, the exact solution and an `Adam` class.
The TODOs:

1. `make_observations`: evenly spaced measurements with optional noise, plus both boundary
   values.
2. `inverse_loss_and_gradients`: the residual is r = k u'' - f, so dr/dk = u''. The gradient
   for the weights works as in the earlier exercises, with the stencil weights times k.
3. `solve_inverse`: update the weights and k together with Adam (3000 epochs, lr 0.005,
   lambda 0.01).
4. Compare exact data, noisy data and boundary values only.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 14 --exercise 7 --variant starter
python scripts/run_exercise.py --chapter 14 --exercise 7 --variant solution
python -m pytest topics/ch14_pinn/exercises/ex07_inverse_problem/test_ch14_ex07_inverse_problem.py -v
```

---

## Acceptance Criteria

The tests check that:

- the gradients for the weights and for k match central differences;
- from exact measurements, k is within 0.02 of 2, starting from 1 and from 3;
- noise of 0.01 on the measurements moves k by less than 0.08;
- with boundary values only, the two starting values end more than 1 apart;
- a first guess of 0 or below raises `ValueError`.

What the solution prints with seed 42:

| data | first guess | estimate of k | relative error |
|---|---|---|---|
| 8 exact measurements | 1 | 1.9994 | 0.03% |
| 8 exact measurements | 3 | 1.9995 | 0.02% |
| 8 measurements, noise 0.01 | 1 | 2.0202 | 1.01% |
| 8 measurements, noise 0.01 | 3 | 2.0203 | 1.02% |
| boundary values only | 1 | 1.3472 | 32.64% |
| boundary values only | 3 | 3.2639 | 63.19% |

---

## Common Pitfalls

- Using lambda = 1. The residual is about ten times larger than u, its square a hundred
  times, and the measurements hardly count. With plain gradient descent on top, k is still at
  2.93 after 10,000 epochs when it starts from 3.
- Reading a small loss as proof that k is right. With boundary values only, every k gives a
  perfect fit.
- Storing k as a Python float when the optimizer updates its parameters in place.

---

## Further Exploration

- Learn k from 1, 2 and 4 measurements. How many are needed?
- Make alpha in the heat equation of Exercise 5 the unknown.
- Repeat the noisy case with ten seeds and report the spread of k.
