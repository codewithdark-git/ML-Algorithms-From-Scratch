# Exercise 3.2: Effect of Shuffling

**Chapter:** 3 - Gradient Descent
**Difficulty:** Easy
**Path:** `topics/ch03_gradient_descent/exercises/ex02_shuffling_effect`

---

## Task Description

Build a data set whose examples are sorted by their target value. Train stochastic gradient
descent on it with and without shuffling. After every epoch, compute the cost of the current
weights on all rows. Plot that cost for both runs and explain why shuffling matters. Then plot
the running average that the function returns as well. Why does it hide most of the damage?

The book asks you to add a `shuffle` argument to its SGD function; the maintained
`stochastic_gradient_descent` already has one.

---

## Learning Objectives

- Sort a data set by reordering the rows of `X` and `y` with one shared index.
- Run the maintained `stochastic_gradient_descent` with `shuffle=True` and
  `shuffle=False` under the same seed.
- Tell the running cost reported during an epoch apart from the full-data cost of the
  weights at the end of the epoch, and explain why the first can hide a biased model.
- Explain why sorted order pulls the weights toward the last examples of each epoch.

---

## Starter Guide

`starter.py` provides `make_sorted_data` (`y = 1 + 2 x1 - x2 + noise`, rows sorted by
`y`). You write:

1. `full_cost` and `optimal_cost`: the cost `J = MSE / 2` of given weights, and the
   cost of the least-squares weights.
2. `sgd_cost_curves`: the running and full-data cost curves for both runs. The
   maintained function starts from zero weights every call, so the weights after
   epoch k come from a k-epoch run with the same seed.
3. `plot_cost_curves`: two panels on a log scale, saved to
   `figures/generated/shuffling_effect.png`.

### Run Commands

```bash
python topics/ch03_gradient_descent/exercises/ex02_shuffling_effect/starter.py
python topics/ch03_gradient_descent/exercises/ex02_shuffling_effect/solution.py
python scripts/run_exercise.py --chapter 3 --exercise 2 --variant solution
python -m pytest topics/ch03_gradient_descent/exercises/ex02_shuffling_effect/test_ch03_ex02_shuffling_effect.py -v
```

---

## Acceptance Criteria

On 500 sorted examples, `lr=0.05`, 5 epochs, seed 0, the tests check that:

- the sorted data is non-decreasing in `y` and each row still fits its own relation
  (residual standard deviation below 0.7 for noise 0.5);
- with shuffling, the final full-data cost is below `1.3 * J*`;
- without shuffling, the final full-data cost is more than twice the shuffled one;
- without shuffling, the running cost of the last epoch is less than half the
  full-data cost (the running cost hides the bias);
- for three data seeds and for 200 and 500 examples, the mean excess cost
  (full-data cost minus `J*`) is more than ten times larger without shuffling;
- the figure file is written.

With the defaults (500 examples, 15 epochs) the solution prints a full-data cost about
5.6 times larger without shuffling (0.77 against 0.137, with `J* = 0.129`).

---

## Common Pitfalls

- Sorting `y` alone, or `X` and `y` with different indices: the pairs no longer match
  and no model can fit the data.
- Judging the runs by the running cost alone. In the sorted run it is low, because the
  weights fit the examples they just saw; the full-data cost shows the damage.
- Using a different seed for the two runs or for the k-epoch reruns: the curves are
  then not comparable epoch by epoch.

---

## Further Exploration

- Sort by a feature instead of the target and compare how strong the effect is.
- Shuffle once before training instead of every epoch. Is that enough here?
- Add a 1/t learning-rate decay (Exercise 3.3) to the sorted run and see whether the
  bias at the end of each epoch shrinks.
