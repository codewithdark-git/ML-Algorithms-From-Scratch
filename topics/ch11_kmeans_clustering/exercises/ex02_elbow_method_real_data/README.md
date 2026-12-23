# Exercise 2: Elbow Method on Real Data

**Chapter:** 11 - K-Means Clustering  
**Difficulty:** Easy  
**Path:** `topics/ch11_kmeans_clustering/exercises/ex02_elbow_method_real_data`

---

## Task Description

Apply the elbow method to the Iris data and to the standardized heart disease
features. For each one, fit K-Means with K from 1 to 10 and plot the inertia. Where
do you see elbows? Do they match the natural groupings you expected?

Iris is used unscaled, as in the chapter: its four features are all lengths in
centimeters. The heart data is `data/raw/heart.csv` with all 1,025 rows (only 302
are unique). The disease label is not used.

---

## Learning Objectives

- Compute an inertia curve and read its elbow.
- Turn "the elbow" into a number: the largest second difference of the curve.
- Cross-check the choice of K with a second criterion, the silhouette score.
- Recognize a curve that has no convincing elbow.

---

## Starter Guide

The two data loaders are provided. The TODOs are `inertia_curve`, `find_elbow`,
`best_silhouette_k`, `analyze_dataset` and `plot_elbow_curves`.

`starter.py` runs as it is: it prints what it has loaded and names the first
unfinished TODO.

---

## Acceptance Criteria

The tests check that:

- At K = 1 the inertia equals the total sum of squares (relative tolerance 1e-10).
- The inertia curve never rises on Iris for K = 1 to 6.
- `find_elbow` returns the right K on two hand-made curves and raises `ValueError`
  when it gets fewer than three values.
- On Iris both criteria pick K = 2. On the heart data the first split removes less
  than 20% of the inertia and every silhouette for K = 2 to 4 is below 0.25.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 11 --exercise 2 --variant starter
python scripts/run_exercise.py --chapter 11 --exercise 2 --variant solution
python -m pytest topics/ch11_kmeans_clustering/exercises/ex02_elbow_method_real_data/test_ch11_ex02_elbow_method_real_data.py -v
```

---

## What the Solution Finds

| Data | Inertia at K = 1, 2, 3 | Elbow rule | Best silhouette |
|---|---|---|---|
| Iris | 681.4, 152.3, 78.9 | K = 2 | K = 2 (0.681) |
| Heart | 13325.0, 11245.1, 10414.3 | K = 2 | K = 2 (0.170) |

Iris has three species, but setosa is so far from the other two that the largest
bend is at K = 2. The bend at K = 3 is smaller and still visible. The heart curve
falls slowly without a sharp bend. The rule always returns some K, so look at the
silhouette (0.17 is weak) before you trust it.

---

## Common Pitfalls

- Clustering the heart features without scaling: cholesterol then decides everything.
- Expecting the elbow to equal the number of classes. K-Means never sees the labels.
- Using `n_init=1`, which lets a bad start put a bump in the curve.

---

## Further Exploration

- Repeat Iris on standardized features. Does the elbow move?
- Drop the duplicate heart rows (`np.unique(X, axis=0)`) and compare the curves.

---

## Reference

Chapter 11 of the book.
