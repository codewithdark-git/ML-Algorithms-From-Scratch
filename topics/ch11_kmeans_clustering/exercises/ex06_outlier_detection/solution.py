"""
Solution for Exercise 6: Outlier Detection
Chapter 11 - K-Means Clustering
Difficulty: Hard

Cluster the four-blob data plus some extreme points placed on purpose, compute
each point's distance to its nearest centroid, and flag the points whose
distance is more than 3 standard deviations above the mean. The rule is scored
against the known outliers, compared with three other cutoffs, and repeated with
more and more outliers to show where it breaks down.
"""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ml_from_scratch import KMeans  # noqa: E402

FIGURE_PATH = Path("figures/generated/outlier_detection.png")
FIXED_CUTOFF = 2.5  # in data units; the blobs have standard deviation 0.6


def make_data_with_outliers(n_outliers=20, min_gap=3.0, pad=6.0, random_state=0):
    """Return ``(X, is_outlier)``: the chapter's four blobs plus ``n_outliers`` far points.

    The outliers are uniform in the bounding box of the blobs widened by ``pad``, and every
    one is more than ``min_gap`` away from every blob point.
    """
    from sklearn.datasets import make_blobs

    X, _ = make_blobs(n_samples=300, centers=4, cluster_std=0.60, random_state=0)
    rng = np.random.default_rng(random_state)
    low, high = X.min(axis=0) - pad, X.max(axis=0) + pad
    outliers = np.empty((0, 2))
    while len(outliers) < n_outliers:
        point = rng.uniform(low, high)
        if np.linalg.norm(X - point, axis=1).min() > min_gap:
            outliers = np.vstack([outliers, point])
    is_outlier = np.r_[np.zeros(len(X), dtype=bool), np.ones(n_outliers, dtype=bool)]
    return np.vstack([X, outliers]), is_outlier


def nearest_centroid_distance(model, X):
    """Euclidean distance from each point to its nearest centroid."""
    return model.transform(X).min(axis=1)


def three_sigma_cutoff(distances):
    """Mean plus three standard deviations of the distances."""
    return float(np.mean(distances) + 3 * np.std(distances))


def cutoffs(distances):
    """The three-sigma rule of the exercise and three alternatives."""
    q1, q3 = np.percentile(distances, [25, 75])
    return {
        "mean + 3 std": three_sigma_cutoff(distances),
        "95th percentile": float(np.percentile(distances, 95)),
        "Q3 + 1.5 IQR": float(q3 + 1.5 * (q3 - q1)),
        f"fixed ({FIXED_CUTOFF})": FIXED_CUTOFF,
    }


def score_flags(flagged, is_outlier):
    """Precision, recall and F1 of the flags; a ratio with an empty denominator is 0."""
    hits = int(np.sum(flagged & is_outlier))
    n_flagged, n_outliers = int(np.sum(flagged)), int(np.sum(is_outlier))
    return {
        "flagged": n_flagged,
        "precision": hits / n_flagged if n_flagged else 0.0,
        "recall": hits / n_outliers if n_outliers else 0.0,
        "f1": 2 * hits / (n_flagged + n_outliers) if n_flagged + n_outliers else 0.0,
    }


def detect_outliers(X, n_clusters=4, random_state=0):
    """Fit K-Means and apply the three-sigma rule; return ``(flagged, distances, model)``."""
    model = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state).fit(X)
    distances = nearest_centroid_distance(model, X)
    return distances > three_sigma_cutoff(distances), distances, model


def recall_by_outlier_count(counts=(2, 5, 10, 20, 40), n_repeats=5):
    """Mean recall of the three-sigma rule for each number of outliers."""
    recalls = {}
    for n in counts:
        values = []
        for seed in range(n_repeats):
            X, is_outlier = make_data_with_outliers(n, random_state=seed)
            values.append(score_flags(detect_outliers(X)[0], is_outlier)["recall"])
        recalls[n] = float(np.mean(values))
    return recalls


def plot_detection(X, is_outlier, flagged, distances, model, path=FIGURE_PATH):
    """Scatter plot of the flags and histogram of the distances; save and return the path."""
    path = Path(path)
    missed = is_outlier & ~flagged
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5))
    left.scatter(*X[~is_outlier].T, s=12, color="gray", label="blob points")
    left.scatter(*X[flagged].T, s=50, color="red", marker="x", label="flagged")
    left.scatter(*X[missed].T, s=50, facecolors="none", edgecolors="blue", label="missed outliers")
    left.scatter(*model.cluster_centers_.T, s=150, color="black", marker="*", label="centroids")
    left.set_title("Three-sigma rule")
    left.legend()
    right.hist(distances, bins=40, color="gray")
    for (name, cutoff), color in zip(cutoffs(distances).items(), ("red", "C0", "C1", "C2")):
        right.axvline(cutoff, color=color, linestyle="--", label=name)
    right.set_xlabel("Distance to the nearest centroid")
    right.set_ylabel("Number of points")
    right.legend()
    fig.tight_layout()
    os.makedirs(path.parent, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main(n_outliers=20):
    print("Exercise 11.6: Outlier detection with K-Means")
    X, is_outlier = make_data_with_outliers(n_outliers)
    flagged, distances, model = detect_outliers(X)
    print(f"Data: 300 blob points and {n_outliers} outliers placed on purpose")

    print(f"\n{'rule':<18} {'cutoff':>7} {'flagged':>8} {'precision':>10} {'recall':>7} {'F1':>6}")
    results = {}
    for name, cutoff in cutoffs(distances).items():
        s = results[name] = score_flags(distances > cutoff, is_outlier)
        print(f"{name:<18} {cutoff:>7.2f} {s['flagged']:>8} {s['precision']:>10.2f} "
              f"{s['recall']:>7.2f} {s['f1']:>6.2f}")

    recalls = recall_by_outlier_count()
    print("\nThree-sigma rule, mean recall over five draws of the outliers:")
    for n, recall in recalls.items():
        print(f"  {n:>2} outliers: {recall:.2f}")
    print(
        "The outliers raise the mean and the standard deviation they are judged by, and they\n"
        "pull centroids toward themselves. A few are easy to find; many hide one another."
    )
    print(f"\nPlot saved to {plot_detection(X, is_outlier, flagged, distances, model)}")
    return {"rules": results, "recalls": recalls}


if __name__ == "__main__":
    main()
