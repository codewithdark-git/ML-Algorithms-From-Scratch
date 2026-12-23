"""
Solution for Exercise 2: Elbow Method on Real Data
Chapter 11 - K-Means Clustering
Difficulty: Easy

Apply the elbow method to Iris and to the standardized heart disease features:
fit ``KMeans`` for K = 1..10, plot inertia against K and locate the elbow
(largest second difference of the inertia curve). The K with the best silhouette
score is reported next to it as a cross-check.

Iris is used unscaled, as in the chapter, because its four features are all
lengths in centimeters. The heart features have different units and are
standardized. All 1,025 heart rows are used, although only 302 are unique.
"""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ml_from_scratch import KMeans, StandardScaler, silhouette_score  # noqa: E402
from ml_from_scratch.datasets import load_heart_disease  # noqa: E402

FIGURE_PATH = Path("figures/generated/elbow_method_real_data.png")
K_VALUES = tuple(range(1, 11))


def load_iris_data():
    """Return the Iris features ``X`` (150 x 4) and species labels ``y``."""
    from sklearn.datasets import load_iris

    data = load_iris()
    return data.data.astype(float), data.target


def load_heart_data():
    """Return the standardized heart features (1,025 x 13), as in the chapter."""
    X, _ = load_heart_disease()  # the labels play no part in the elbow method
    return StandardScaler().fit_transform(X)


def inertia_curve(X, k_values=K_VALUES, n_init=10, random_state=0):
    """Fit ``KMeans`` for each K; return ``(inertias, models)``."""
    inertias, models = [], []
    for k in k_values:
        model = KMeans(n_clusters=k, n_init=n_init, random_state=random_state).fit(X)
        inertias.append(model.inertia_)
        models.append(model)
    return np.array(inertias), models


def find_elbow(inertias, k_values=K_VALUES):
    """Return the K where the inertia curve bends most.

    The bend is measured by the second difference
    ``I(k-1) - 2 I(k) + I(k+1)``: a large positive value means the drop before
    ``k`` is much larger than the drop after it.
    """
    inertias = np.asarray(inertias, dtype=float)
    if len(inertias) < 3:
        raise ValueError("need at least three K values to find an elbow")
    second_diff = inertias[:-2] - 2 * inertias[1:-1] + inertias[2:]
    return int(k_values[int(np.argmax(second_diff)) + 1])


def best_silhouette_k(X, models, k_values=K_VALUES):
    """Return ``(best_k, scores)`` where ``scores[k]`` is the silhouette for K >= 2."""
    scores = {k: float(silhouette_score(X, m.labels_)) for k, m in zip(k_values, models) if k >= 2}
    return max(scores, key=scores.get), scores


def analyze_dataset(X, k_values=K_VALUES, n_init=10, random_state=0):
    """Compute the inertia curve, the elbow and the best silhouette K."""
    inertias, models = inertia_curve(X, k_values, n_init, random_state)
    best_k, sil = best_silhouette_k(X, models, k_values)
    return {
        "inertias": inertias,
        "elbow_k": find_elbow(inertias, k_values),
        "silhouette_k": best_k,
        "silhouette": sil,
    }


def plot_elbow_curves(results, k_values=K_VALUES, path=FIGURE_PATH):
    """One elbow plot per dataset, with the elbow marked; save and return the path."""
    path = Path(path)
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 4.5))
    axes = np.atleast_1d(axes)
    for ax, (name, res) in zip(axes, results.items()):
        ax.plot(k_values, res["inertias"], "o-", linewidth=2)
        ax.axvline(res["elbow_k"], color="red", linestyle="--", label=f"elbow K={res['elbow_k']}")
        ax.set_xlabel("Number of clusters K")
        ax.set_ylabel("Inertia")
        ax.set_title(name)
        ax.set_xticks(list(k_values))
        ax.legend()
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    os.makedirs(path.parent, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main(n_init=10, random_state=0):
    X_iris, y_iris = load_iris_data()
    X_heart = load_heart_data()
    datasets = {
        f"Iris ({len(X_iris)} rows, {len(np.unique(y_iris))} species)": X_iris,
        f"Heart disease ({len(X_heart)} rows, standardized)": X_heart,
    }
    print("Exercise 11.2: Elbow method on real data")
    results = {}
    for name, X in datasets.items():
        res = analyze_dataset(X, n_init=n_init, random_state=random_state)
        results[name] = res
        print(f"\n{name}")
        print(f"{'K':>3} {'inertia':>10} {'silhouette':>11}")
        for k, inertia in zip(K_VALUES, res["inertias"]):
            sil = res["silhouette"].get(k)
            sil_text = f"{sil:>11.3f}" if sil is not None else f"{'-':>11}"
            print(f"{k:>3} {inertia:>10.1f} {sil_text}")
        print(f"Elbow (largest second difference): K = {res['elbow_k']}")
        print(f"Best silhouette:                   K = {res['silhouette_k']}")
    print(f"\nPlot saved to {plot_elbow_curves(results)}")
    return results


if __name__ == "__main__":
    main()
