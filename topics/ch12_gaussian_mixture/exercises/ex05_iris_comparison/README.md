# Exercise 5: Iris Comparison

**Chapter:** 12 - Gaussian Mixture Models  
**Difficulty:** Hard  
**Path:** `topics/ch12_gaussian_mixture/exercises/ex05_iris_comparison`

---

## Task Description

Fit a GMM with `n_components=3` to the Iris dataset. Score its predicted labels against
the true species with the Adjusted Rand Index, and compare the score with the
K-Means result from Chapter 11. Which method agrees more with the true species
labels? Why might GMM do better (or worse) here?

---

## Learning Objectives

- Compare two clusterings with the Adjusted Rand Index.
- Connect cluster shape to the assumptions of each model.
- Check how each method reacts to feature scaling and to the start.

---

## Starter Guide

Iris is loaded for you. The TODOs are `contingency`, `compare`, `elongation` and
`plot_iris`, and a last step in `main` that repeats the fit on scaled features.

`starter.py` runs as it is: it prints what it has loaded and names the first
unfinished TODO.

---

## Acceptance Criteria

The tests check that:

- K-Means reproduces Chapter 11: ARI 0.730 and clusters of 62, 50 and 38 flowers.
- The mixture reaches an ARI of 0.904 with five flowers in the wrong cluster.
- The mixture gives the same grouping as scikit-learn's.
- Standardizing leaves the mixture unchanged and lowers the K-Means ARI.
- Every species has a longest spread more than 3 times its shortest, and a round
  test cloud has ratio 1.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 12 --exercise 5 --variant starter
python scripts/run_exercise.py --chapter 12 --exercise 5 --variant solution
python -m pytest topics/ch12_gaussian_mixture/exercises/ex05_iris_comparison/test_ch12_ex05_iris_comparison.py -v
```

---

## What the Solution Finds

| Features | K-Means ARI | Mixture ARI |
|---|---|---|
| raw | 0.730 | 0.904 |
| standardized | 0.620 | 0.904 |

Inside each species the longest spread is 4.5 to 7.1 times the shortest. A full
covariance can follow such shapes and K-Means cannot. The mixture can also do worse:
from a random start with seed 0 it stops at a log-likelihood of -186.6 instead of
-180.2, with an ARI of 0.718.

---

## Common Pitfalls

- Comparing cluster numbers with species numbers. The ARI ignores the names.
- Comparing K-Means on scaled data with the chapter's result on raw data.
- Presenting the ARI as something you could tune: it needs the true labels.

---

## Further Exploration

- Try `covariance_type="tied"` and `"diag"`. Which one scores best?
- Which K does BIC pick for K = 1 to 6?

---

## Reference

Chapter 12 of the book.
