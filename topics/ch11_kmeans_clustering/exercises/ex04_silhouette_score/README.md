# Exercise 4: Silhouette Score

**Chapter:** 11 - K-Means Clustering  
**Difficulty:** Medium  
**Path:** `topics/ch11_kmeans_clustering/exercises/ex04_silhouette_score`

---

## Task Description

Implement the silhouette score. For each point i, compute a(i), the mean distance to
the other points in its cluster, and b(i), the mean distance to the points of the
nearest other cluster. The silhouette value of point i is
(b(i) - a(i)) / max(a(i), b(i)). Average it over all points; higher is better. Plot
the average silhouette against K for the Iris dataset. Which K gives the highest
score?

---

## Learning Objectives

- Implement a clustering metric from its definition, with array operations.
- Handle the special case of a cluster with one point.
- Choose K with a score that, unlike inertia, does not improve automatically with K.

---

## Starter Guide

`load_iris_data` and `make_four_blobs` are provided. The TODOs are
`pairwise_distances`, `silhouette_samples`, `silhouette_score`, `silhouette_vs_k`,
`best_k`, `analyze` and `plot_silhouette_analysis`.

`starter.py` runs as it is: it prints what it has loaded and names the first
unfinished TODO.

---

## Acceptance Criteria

The tests check that:

- The values match scikit-learn's `silhouette_samples` (tolerance 1e-10).
- A three-point example worked out by hand gives 0.8, 0.75 and 0.
- One cluster, or one cluster per point, raises `ValueError`.
- All values lie in [-1, 1] and do not depend on how the clusters are numbered.
- K = 4 wins on four separated blobs and K = 2 wins on Iris (about 0.68).

### Run Commands

```bash
python scripts/run_exercise.py --chapter 11 --exercise 4 --variant starter
python scripts/run_exercise.py --chapter 11 --exercise 4 --variant solution
python -m pytest topics/ch11_kmeans_clustering/exercises/ex04_silhouette_score/test_ch11_ex04_silhouette_score.py -v
```

---

## What the Solution Finds

On Iris the average silhouette is 0.681 at K = 2, 0.553 at K = 3 and lower after
that. The best K is 2, although there are three species: versicolor and virginica
lie close together, so splitting them lowers b(i). On the four-blob control the
score peaks at K = 4 (0.809).

---

## Common Pitfalls

- Including the point itself in a(i). Divide by the cluster size minus one.
- Taking b(i) over all other points together instead of over the nearest cluster.
- Taking the square root of a tiny negative number that rounding produced.

---

## Further Exploration

- Compare with the elbow of Exercise 2 on the same data.
- Compute the score for the crescents of Exercise 5. Does it notice the failure?

---

## Reference

Chapter 11 of the book.
