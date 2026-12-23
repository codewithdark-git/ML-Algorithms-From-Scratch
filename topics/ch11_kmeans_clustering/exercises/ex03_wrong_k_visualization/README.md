# Exercise 3: Wrong K Visualization

**Chapter:** 11 - K-Means Clustering  
**Difficulty:** Medium  
**Path:** `topics/ch11_kmeans_clustering/exercises/ex03_wrong_k_visualization`

---

## Task Description

Fit the four-blob dataset with K = 2 and find which true blobs got merged. Then fit
with K = 8 and see how each true blob was split. Plot both cases. Why does K = 8
almost always give lower inertia than K = 4?

---

## Learning Objectives

- Compare clusters with known groups through a contingency table.
- Describe a merge and a split with numbers, not only with a picture.
- Explain why inertia alone cannot choose K.

---

## Starter Guide

`make_four_blobs` returns the chapter's data (`make_blobs` with 300 points, 4
centers, standard deviation 0.60, seed 0). The TODOs are `fit_kmeans`,
`contingency`, `merged_blobs`, `split_counts`, `cluster_purity`, `inertia_by_k` and
`plot_wrong_k`.

`starter.py` runs as it is: it prints what it has loaded and names the first
unfinished TODO.

---

## Acceptance Criteria

The tests check that:

- K = 2 merges blobs 0, 1 and 2 and leaves blob 3 alone (inertia 1190.78).
- K = 4 recovers the four blobs exactly.
- K = 8 splits every blob into two clusters; each cluster is at least 95% pure.
- The contingency table counts every point once.
- Inertia falls from K = 2 to 4 to 8, and the first drop is more than five times
  the second.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 11 --exercise 3 --variant starter
python scripts/run_exercise.py --chapter 11 --exercise 3 --variant solution
python -m pytest topics/ch11_kmeans_clustering/exercises/ex03_wrong_k_visualization/test_ch11_ex03_wrong_k_visualization.py -v
```

---

## What the Solution Finds

The solution prints inertias of 1190.8, 212.0 and 137.8 for K = 2, 4 and 8, the
values in the chapter. An extra centroid can only shorten the distance from a point
to its nearest centroid, so the lowest possible inertia never rises with K. A
single run can still stop in a local minimum, which is why the exercise says
"almost always".

---

## Common Pitfalls

- Comparing cluster numbers with blob numbers directly. Cluster numbers are arbitrary.
- Reading the lower inertia at K = 8 as a better clustering.
- Using `n_init=1` for K = 8, where bad starts are common.

---

## Further Exploration

- Try K = 3 and K = 5. Which blobs merge or split first?
- Compute the silhouette score (Exercise 4) for K = 2, 4 and 8.

---

## Reference

Chapter 11 of the book.
