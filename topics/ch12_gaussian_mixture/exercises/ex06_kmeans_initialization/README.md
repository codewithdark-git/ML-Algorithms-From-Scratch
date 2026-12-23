# Exercise 6: K-Means Initialization

**Chapter:** 12 - Gaussian Mixture Models  
**Difficulty:** Hard  
**Path:** `topics/ch12_gaussian_mixture/exercises/ex06_kmeans_initialization`

---

## Task Description

Compare the two start methods of the class. Fit the synthetic data with
`init='random'` and with `init='kmeans'`, using `n_init=1` and ten seeds each. Compare
the number of iterations and the final log-likelihoods. Then repeat on the
standardized heart data. How many different log-likelihoods does each method reach?
Last, keep only the five continuous heart columns (`age`, `trestbps`, `chol`,
`thalach`, `oldpeak`) and print the diagonal of each fitted covariance. Does a
variance still collapse to `reg_covar`, and if so, which column and which value cause
it?

The maintained `ml_from_scratch.GaussianMixture` calls the start option `init_params`.
Its two starts are those of the class printed in the chapter, so the K-Means start
reaches the chapter's log-likelihood of -10766.2 on the heart data.

---

## Learning Objectives

- Compare initializations over several seeds instead of one.
- Separate repeatability from quality.
- Trace a collapsed variance back to a column and a value.

---

## Starter Guide

The data loaders are provided. The TODOs are `run_starts`, `distinct_values`,
`collapsed_variances` and `plot_starts`.

`starter.py` runs as it is: it prints what it has loaded and names the first
unfinished TODO.

---

## Acceptance Criteria

The tests check that:

- On the synthetic data every start reaches -1644.27, and the K-Means start needs
  fewer iterations on average.
- On the 13 heart columns random starts reach several log-likelihoods, some of
  them higher than the single one that the K-Means start reaches.
- On the continuous columns exactly one variance collapses: `oldpeak`, at the value
  0, in a component whose weight equals the share of zeros.
- No collapse is reported on the synthetic data.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 12 --exercise 6 --variant starter
python scripts/run_exercise.py --chapter 12 --exercise 6 --variant solution
python -m pytest topics/ch12_gaussian_mixture/exercises/ex06_kmeans_initialization/test_ch12_ex06_kmeans_initialization.py -v
```

---

## What the Solution Finds

Mean iterations over ten seeds, and the different final log-likelihoods:

| Data | Random | K-Means |
|---|---|---|
| synthetic | 70.6; -1644.3 | 32.0; -1644.3 |
| heart, 13 columns | 20.5; -10600.7, -10675.8, -10766.2, -17450.6 | 10.8; -10766.2 |
| heart, continuous | 49.6; -5128.5, -6802.7, -6827.2 | 29.0; -5128.5 |

The K-Means start is fast and gives the same answer for every seed, but on the 13
columns it is not the best answer. `oldpeak` is exactly 0 in 32.1% of the rows, and
one component (weight 0.321) sits on that value with variance 1e-6.

---

## Common Pitfalls

- Judging a start by one seed.
- Counting log-likelihoods that differ only in the decimals as different.
- Assuming that a continuous column cannot collapse. Repeated values are enough.

---

## Further Exploration

- Drop `oldpeak`, or split it into "zero or not" and "amount". What happens?
- Raise `n_init` to 10 for the random start and compare with one K-Means start.

---

## Reference

Chapter 12 of the book.
