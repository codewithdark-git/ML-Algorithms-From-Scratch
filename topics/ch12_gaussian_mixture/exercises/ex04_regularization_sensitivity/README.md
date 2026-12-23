# Exercise 4: Regularization Sensitivity

**Chapter:** 12 - Gaussian Mixture Models  
**Difficulty:** Medium  
**Path:** `topics/ch12_gaussian_mixture/exercises/ex04_regularization_sensitivity`

---

## Task Description

Run the model with `reg_covar` set to 1e-8, 1e-6, 1e-4 and 1e-2. Watch how each value
affects numerical stability and the final log-likelihood. Pay most attention to data
with few points per expected cluster.

The solution adds 0.1 as an example of a value that is too large.

---

## Learning Objectives

- Diagnose a collapsed component from the eigenvalues of its covariance.
- Explain why a collapse raises the likelihood.
- See why the size of the smallest cluster decides whether `reg_covar` matters.

---

## Starter Guide

`make_clusters` draws points from the chapter's three Gaussians, and `main` builds one
dataset with 150 points per cluster and one with 5. The TODOs are
`covariance_health`, `sweep` and `plot_sweeps`.

`starter.py` runs as it is: it prints what it has loaded and names the first
unfinished TODO.

---

## Acceptance Criteria

The tests check that:

- Smallest eigenvalue and condition number are right on two diagonal matrices.
- With 150 points per cluster the log-likelihood changes by less than 0.5 between
  1e-8 and 1e-2 and nothing collapses.
- With 5 points per cluster a two-point component collapses at 1e-8, 1e-6 and 1e-4
  (smallest eigenvalue within 1% of `reg_covar`) but not at 1e-2.
- Between 1e-8 and 1e-6 the log-likelihood differs by log(100) = 4.61.
- `reg_covar=0` on points along the x-axis raises an error.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 12 --exercise 4 --variant starter
python scripts/run_exercise.py --chapter 12 --exercise 4 --variant solution
python -m pytest topics/ch12_gaussian_mixture/exercises/ex04_regularization_sensitivity/test_ch12_ex04_regularization_sensitivity.py -v
```

---

## What the Solution Finds

Five points per cluster, best of ten random starts:

| `reg_covar` | Log-likelihood | Smallest eigenvalue | Condition number |
|---|---|---|---|
| 1e-8 | -29.65 | 1.0e-08 | 8.1e+08 |
| 1e-6 | -34.26 | 1.0e-06 | 8.1e+06 |
| 1e-4 | -38.85 | 1.0e-04 | 8.1e+04 |
| 1e-2 | -41.22 | 1.5e-02 | 7.6e+01 |
| 1e-1 | -44.45 | 1.7e-01 | 1.0e+01 |

Two points always lie on a line, so the variance across that line is `reg_covar`
alone. A smaller value makes the density at those two points larger, and the
likelihood rises without a better description of the data.

---

## Common Pitfalls

- Choosing `reg_covar` by the highest log-likelihood: that picks the worst collapse.
- Testing only large clusters, where every value looks fine.
- Forgetting that `reg_covar` is in squared feature units. Scale the data first.

---

## Further Exploration

- Repeat the small dataset with `init_params="kmeans"`. Does it still collapse?
- Score held-out points. Which `reg_covar` generalizes best?

---

## Reference

Chapter 12 of the book.
