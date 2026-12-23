# Exercise 1: BIC vs AIC

**Chapter:** 12 - Gaussian Mixture Models  
**Difficulty:** Easy  
**Path:** `topics/ch12_gaussian_mixture/exercises/ex01_bic_vs_aic`

---

## Task Description

Standardize the heart features and fit them with `n_components` set to each value from
2 to 6, using `random_state=0` and the best of five starts (`n_init=5`). Compute BIC
and AIC for every fit. Plot both curves and find the number of components each
criterion picks. Do the two criteria agree? Repeat with `random_state=1`. What does
the change tell you about the model?

The maintained `ml_from_scratch.GaussianMixture` starts exactly like the class printed
in the chapter. With `tol=1e-4`, the chapter's default, both give the same numbers.

---

## Learning Objectives

- Count the free parameters of a full-covariance mixture.
- Compute BIC and AIC from a log-likelihood.
- Treat a choice that changes with the seed, or sits at the edge of the search
  range, as a warning about the model.

---

## Starter Guide

The standardized heart data is provided. The TODOs are `n_free_parameters`,
`information_criteria`, `criteria_curves` and `plot_criteria`.

`starter.py` runs as it is: it prints what it has loaded and names the first
unfinished TODO.

---

## Acceptance Criteria

The tests check that:

- The features have mean 0 and standard deviation 1, with shape (1025, 13).
- One more component costs 105 parameters, as the chapter states.
- Your formulas reproduce `model.bic(X)` and `model.aic(X)`.
- With one component both criteria match scikit-learn (relative tolerance 1e-6).
- BIC is above AIC everywhere.
- With five starts per fit both criteria pick K = 6 for both seeds, and between the
  seeds BIC changes by more than 1,000 at some K (slow test).

### Run Commands

```bash
python scripts/run_exercise.py --chapter 12 --exercise 1 --variant starter
python scripts/run_exercise.py --chapter 12 --exercise 1 --variant solution
python -m pytest topics/ch12_gaussian_mixture/exercises/ex01_bic_vs_aic/test_ch12_ex01_bic_vs_aic.py -v
```

---

## What the Solution Finds

| K | BIC, seed 0 | AIC, seed 0 | BIC, seed 1 | AIC, seed 1 |
|---|---|---|---|---|
| 2 | 22981 | 21950 | 22981 | 21950 |
| 3 | 20343 | 18794 | 11168 | 9619 |
| 4 | 10292 | 8225 | 10578 | 8511 |
| 5 | 7169 | 4584 | 6508 | 3923 |
| 6 | 2306 | -797 | 2479 | -623 |

The criteria agree on K = 6, but only because 6 is the largest value on offer. At
K = 3 the seed alone moves BIC by about 9,200. Components win by making a yes/no
column constant, so that its variance collapses to `reg_covar`. The Gaussian model
does not suit these columns.

---

## Common Pitfalls

- Forgetting the K - 1 weights, or counting both halves of a symmetric matrix.
- Using the mean log-likelihood (`score`) where the formula needs the total.
- Reporting K = 6 as a finding without noticing that it is the edge of the range.

---

## Further Exploration

- Extend the range to 12. Does BIC ever turn upward?
- Repeat on the chapter's synthetic data, where BIC picks the true value 3.

---

## Reference

Chapter 12 of the book.
