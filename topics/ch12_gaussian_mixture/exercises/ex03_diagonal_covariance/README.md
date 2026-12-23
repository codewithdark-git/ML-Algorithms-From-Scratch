# Exercise 3: Diagonal Covariance

**Chapter:** 12 - Gaussian Mixture Models  
**Difficulty:** Medium  
**Path:** `topics/ch12_gaussian_mixture/exercises/ex03_diagonal_covariance`

---

## Task Description

Change the M-step so it sets the off-diagonal covariance elements to zero after each
update. This gives each component a diagonal covariance. Compare the cluster shapes
and the log-likelihood with the full-covariance version. What changes?

---

## Learning Objectives

- Change one step of EM and reuse the rest of the class.
- Relate a covariance matrix to the shape and tilt of an ellipse.
- Compare models with different numbers of parameters through BIC.

---

## Starter Guide

`make_overlap_data` returns the chapter's 450 points. The TODOs are the methods
`_m_step` and `_n_parameters` of `GaussianMixtureDiagonal`, and `plot_shapes`.

`starter.py` runs as it is: it prints what it has loaded and names the first
unfinished TODO.

---

## Acceptance Criteria

The tests check that:

- Every off-diagonal element is exactly 0 and every variance is positive.
- The result matches the built-in `covariance_type="diag"` (tolerance 1e-6).
- The log-likelihood is more than 10 below the full model (-1644.27) and still
  rises at every EM iteration.
- With a single feature the two models are identical.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 12 --exercise 3 --variant starter
python scripts/run_exercise.py --chapter 12 --exercise 3 --variant solution
python -m pytest topics/ch12_gaussian_mixture/exercises/ex03_diagonal_covariance/test_ch12_ex03_diagonal_covariance.py -v
```

---

## What the Solution Finds

| Covariance | Log-likelihood | BIC | AIC |
|---|---|---|---|
| full | -1644.27 | 3392.4 | 3322.5 |
| diagonal | -1680.47 | 3446.5 | 3388.9 |

The diagonal ellipses stay parallel to the axes, and 5.8% of the points change
cluster. The full model has 3 more parameters and still wins on BIC, because the
features are correlated inside the clusters (0.58 and -0.56 in two of them).

---

## Common Pitfalls

- Zeroing the covariances once after `fit` instead of after every update.
- Leaving the parameter count of the full model in BIC and AIC.
- Multiplying matrices with `@` instead of zeroing elements.

---

## Further Exploration

- Try `covariance_type="tied"` and `"spherical"`.
- Generate clusters without correlation. Which model does BIC prefer now?

---

## Reference

Chapter 12 of the book.
