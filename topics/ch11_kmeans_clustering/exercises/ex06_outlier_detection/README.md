# Exercise 6: Outlier Detection

**Chapter:** 11 - K-Means Clustering  
**Difficulty:** Hard  
**Path:** `topics/ch11_kmeans_clustering/exercises/ex06_outlier_detection`

---

## Task Description

Cluster a dataset with K-Means and compute each point's distance to its nearest
centroid. Flag as outliers the points whose distance is more than 3 standard
deviations above the mean. Test the rule on a dataset where you placed some extreme
points on purpose. How well does the rule pick out those points?

---

## Learning Objectives

- Use the distance to the nearest centroid as an outlier score.
- Measure a detector with precision and recall when the truth is known.
- Explain masking: outliers that hide each other by inflating the threshold.

---

## Starter Guide

`make_data_with_outliers` returns the chapter's 300 blob points plus 20 points, each
more than 3 units from every blob point. The TODOs are `nearest_centroid_distance`,
`three_sigma_cutoff`, `detect_outliers`, `score_flags` and `plot_detection`. A last
TODO in `main` asks you to vary the number of outliers.

`starter.py` runs as it is: it prints what it has loaded and names the first
unfinished TODO.

---

## Acceptance Criteria

The tests check that:

- The distances match the definition, and the flags are exactly the points beyond
  mean + 3 std.
- With 5 planted outliers the rule finds all of them and flags nothing else.
- With 2 outliers the recall is 1; with 40 it is below 0.5.
- Precision, recall and F1 are right on a hand-made case and 0 for empty sets.
- Equal distances give no flags.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 11 --exercise 6 --variant starter
python scripts/run_exercise.py --chapter 11 --exercise 6 --variant solution
python -m pytest topics/ch11_kmeans_clustering/exercises/ex06_outlier_detection/test_ch11_ex06_outlier_detection.py -v
```

---

## What the Solution Finds

With 20 outliers among 320 points:

| Rule | Precision | Recall | F1 |
|---|---|---|---|
| mean + 3 std | 1.00 | 0.55 | 0.71 |
| 95th percentile | 1.00 | 0.80 | 0.89 |
| Q3 + 1.5 IQR | 1.00 | 0.85 | 0.92 |
| fixed (2.5) | 0.61 | 0.85 | 0.71 |

The mean recall of the 3-sigma rule over five draws is 1.00, 1.00, 0.98, 0.63 and
0.26 for 2, 5, 10, 20 and 40 outliers. The outliers raise the mean and the standard
deviation that they are judged by, and they pull centroids toward themselves. The
rule is dependable only when outliers are rare. The other cutoffs also depend on the
data; the percentile rule always flags 5% of the points, outliers or not.

---

## Common Pitfalls

- Judging the rule by accuracy: flagging nothing already scores 94% here.
- Forgetting that K-Means is fitted on the outliers too.
- Choosing a cutoff after looking at the true labels.

---

## Further Exploration

- Remove the flagged points, refit, and repeat until nothing is flagged.
- Replace the mean and standard deviation with the median and the median absolute
  deviation.

---

## Reference

Chapter 11 of the book.
