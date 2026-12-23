# Exercise 1: K-Means++ vs Random

**Chapter:** 11 - K-Means Clustering
**Difficulty:** Easy
**Path:** `topics/ch11_kmeans_clustering/exercises/ex01_kmeanspp_vs_random`

---

## Task Description

Run `KMeans` with `init='random'` and `n_init=1` twenty times on the four-blob
dataset and record the final inertia of each run. Repeat with K-Means++ and
`n_init=1`, plot both inertia distributions as histograms, and decide which
initialization is more consistent.

---

## Learning Objectives

- Fit `KMeans` repeatedly with controlled seeds (`random_state=seed + run`).
- Read `inertia_` and summarize a distribution (mean, std, min, max).
- Recognize a local minimum: a run whose inertia is far above the best one.
- Explain why spreading the initial centroids (K-Means++) reduces bad runs.

---

## Starter Guide

`starter.py` provides `make_four_blobs`, the chapter's data (`make_blobs` with 300
points, 4 centers, standard deviation 0.60, seed 0). The TODOs are:

1. `run_inertias(X, init, n_runs, n_clusters, seed)`: fit one model per run and
   collect `inertia_`.
2. `summarize(inertias, best_inertia)`: mean, std, min, max and the fraction of
   runs within 1% of the best inertia.
3. `compare_inits(X, n_runs, n_clusters, seed)`: run both methods and summarize.
4. `plot_inertia_histograms(inertias, path)`: overlaid histograms with shared bins,
   saved to `figures/generated/kmeanspp_vs_random.png`.

---

## Acceptance Criteria

The tests check that:

- `inertia_` equals the sum of squared distances to the nearest center
  (relative tolerance 1e-10) and matches scikit-learn's `KMeans` within 0.1%.
- Over 100 runs K-Means++ has a smaller standard deviation, a smaller mean and more
  runs within 1% of the best inertia than random starts.
- Both methods reach the best inertia of 212.01, the value in the chapter.
- Repeating a run with the same seed gives identical inertias.
- The histogram file is written.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 11 --exercise 1 --variant starter
python scripts/run_exercise.py --chapter 11 --exercise 1 --variant solution
python -m pytest topics/ch11_kmeans_clustering/exercises/ex01_kmeanspp_vs_random/test_ch11_ex01_kmeanspp_vs_random.py -v
```

---

## What the Solution Finds

Twenty runs per method, seeds 0 to 19:

| Start | Mean inertia | Standard deviation | Runs at the best solution |
|---|---|---|---|
| random | 290.9 | 136.7 | 15 of 20 |
| K-Means++ | 259.2 | 112.3 | 17 of 20 |

K-Means++ is more consistent, but it does not remove bad runs. Twenty runs are few:
over 200 seeds 20.5% of the random runs and 10.5% of the K-Means++ runs stopped in a
local minimum near 527.

---

## Common Pitfalls

- Leaving `n_init` at its default of 10: the best-of-10 restart hides the
  difference between the two initializations.
- Reusing one `random_state` for every run, which gives twenty identical runs.
- Using different histogram bins for the two methods, which makes the shapes
  impossible to compare.

---

## Further Exploration

- Increase the number of blobs to 8 or 16 and watch the gap between the methods grow.
- Plot the number of iterations (`n_iter_`) to convergence for each method.
