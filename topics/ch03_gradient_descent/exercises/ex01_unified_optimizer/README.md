# Exercise 3.1: Unified Optimizer

**Chapter:** 3 - Gradient Descent
**Difficulty:** Easy
**Path:** `topics/ch03_gradient_descent/exercises/ex01_unified_optimizer`

---

## Task Description

Write one `gradient_descent(X, y, batch_size, ...)` function that covers all three
variants: `batch_size=1` behaves as stochastic gradient descent, `batch_size=n_samples`
as batch gradient descent, and any other value gives mini-batch descent. Check that it
reproduces the three separate functions on the same data and seed: with
`batch_size=len(X)` the weights match `batch_gradient_descent` to within `1e-10` after
the same number of updates, and with `batch_size=1` and the same `random_state` they
match `stochastic_gradient_descent`. Then explain why the full-batch case matches even
though the rows are shuffled.

---

## Learning Objectives

- Write a single update loop in which only the batch size changes the variant.
- Average the gradient over the batch so one learning rate works for every batch size.
- Reproduce the maintained `batch_gradient_descent`, `stochastic_gradient_descent` and
  `minibatch_gradient_descent` to floating-point precision by using the same seed and
  the same shuffling rule.
- Compare how close each variant gets to the exact least-squares weights.

---

## Starter Guide

`starter.py` provides `make_data` (standardized synthetic data) and
`least_squares_weights` (the exact answer). You write:

1. `gradient_descent`: add the bias column, choose the step (`n_samples` for batch
   descent, `batch_size` otherwise), permute the rows each epoch with
   `np.random.default_rng(random_state)`, and update with the batch-averaged gradient `X_b.T @ (X_b @ w - y_b) / len(b)`.
2. `compare_with_maintained`: run your loop and the matching maintained function with
   the same arguments, and return the largest absolute weight difference.

### Run Commands

```bash
# Run your attempt
python topics/ch03_gradient_descent/exercises/ex01_unified_optimizer/starter.py

# Run the reference solution (prints the comparison table)
python topics/ch03_gradient_descent/exercises/ex01_unified_optimizer/solution.py
python scripts/run_exercise.py --chapter 3 --exercise 1 --variant solution

# Run the tests
python -m pytest topics/ch03_gradient_descent/exercises/ex01_unified_optimizer/test_ch03_ex01_unified_optimizer.py -v
```

---

## Acceptance Criteria

The tests check that:

- with `batch_size` 1, 16 and `None`, the weights match the maintained functions to
  within `1e-10` after 5 epochs with the same seed;
- batch descent (`lr=0.1`, 500 iterations) reaches the `np.linalg.lstsq` weights to
  within `1e-6`, and its cost never increases;
- SGD (`lr=0.01`) and mini-batch descent (`batch_size=8`, `lr=0.05`) end within 0.1
  (Euclidean distance) of the least-squares weights after 40 epochs;
- `batch_size=n_samples` and `batch_size > n_samples` give the batch result, shuffled or
  not, to within `1e-10`;
- `batch_size=0` raises `ValueError`;
- the first batch cost equals `mean(y**2) / 2`, the cost at zero weights.

---

## Common Pitfalls

- Summing instead of averaging the batch gradient: the effective step then grows with
  the batch size and batch descent diverges at learning rates that suit SGD.
- Shuffling with `np.random.seed` or a fresh generator each epoch: you will not
  reproduce the maintained functions, which draw one `default_rng(random_state)`
  permutation per epoch.
- Shuffling `X` and `y` with separate permutations; always index both with the same
  `order`.
- Forgetting that `n_iters` means iterations for batch descent but epochs for the
  stochastic variants, so equal `n_iters` is not equal work.

---

## Further Exploration

- Sweep `batch_size` over 1, 4, 16, 64 and n and plot the final distance to the
  least-squares weights at a fixed number of gradient evaluations.
- Add a `drop_last` option that skips the final short batch and compare the noise.
