# Exercise 5: Non-Spherical Failure

**Chapter:** 11 - K-Means Clustering  
**Difficulty:** Hard  
**Path:** `topics/ch11_kmeans_clustering/exercises/ex05_non_spherical_failure`

---

## Task Description

Generate two interleaved crescents with `sklearn.datasets.make_moons`. Apply K-Means
with K = 2 and show that it cannot separate the crescents. Explain, in terms of
geometry, why K-Means fails on this shape.

The solution also runs circles, stretched blobs and a full-covariance Gaussian
mixture (Chapter 12) for comparison.

---

## Learning Objectives

- Show that two K-Means clusters are always split by a straight line.
- Tell a bad start apart from a wrong objective by comparing inertias.
- Score a clustering against known groups when cluster numbers are arbitrary.

---

## Starter Guide

The starter generates the crescents and fits K-Means. The TODOs are
`clustering_accuracy`, `partition_inertia`, `bisector_labels` and `plot_comparison`.

`starter.py` runs as it is: it prints what it has loaded and names the first
unfinished TODO.

---

## Acceptance Criteria

The tests check that:

- K-Means accuracy on the crescents is between 0.60 and 0.85.
- The true crescents have an inertia more than 1.2 times that of the K-Means split.
- The sign of a linear function reproduces the K-Means labels exactly.
- The mixture separates the stretched blobs (accuracy above 0.98) but not the
  crescents or the circles.
- Accuracy does not depend on cluster names and works with an empty cluster.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 11 --exercise 5 --variant starter
python scripts/run_exercise.py --chapter 11 --exercise 5 --variant solution
python -m pytest topics/ch11_kmeans_clustering/exercises/ex05_non_spherical_failure/test_ch11_ex05_non_spherical_failure.py -v
```

---

## What the Solution Finds

| Data | K-Means accuracy | Mixture accuracy | K-Means inertia | Inertia of the true groups |
|---|---|---|---|---|
| Moons | 0.747 | 0.750 | 121.1 | 182.1 |
| Circles | 0.510 | 0.510 | 118.8 | 189.0 |
| Stretched blobs | 0.800 | 1.000 | 348.8 | 490.3 |

A point belongs to the nearer centroid, so the border between two clusters is the
perpendicular bisector of the segment between the centroids. The crescents hook into
each other and no straight line separates them. The correct grouping has the higher
inertia, so K-Means would reject it even if a restart found it.

---

## Common Pitfalls

- Comparing labels with `==` before matching the cluster names.
- Blaming the start. More restarts find the same wrong split.

---

## Further Exploration

- Fit K-Means with K = 10 and merge the small clusters that touch.
- Try `sklearn.cluster.DBSCAN` or `SpectralClustering` on the crescents.

---

## Reference

Chapter 11 of the book.
