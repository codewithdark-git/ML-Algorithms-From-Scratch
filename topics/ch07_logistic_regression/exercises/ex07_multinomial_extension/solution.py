"""Solution for Chapter 7, Exercise 7: Multi-Class Extension (Hard).

Extend logistic regression to K >= 3 classes in both ways the exercise describes, and
compare each with scikit-learn on seeded synthetic data:

* ``OvRLogisticRegression``: K binary models, model k separating class k from the rest.
* ``MultinomialLogisticRegression``: one score per class, turned into probabilities by the
  softmax function and trained on the cross-entropy. Its gradient is
  ``X^T (P - Y) / m`` with the one-hot labels ``Y``, the same form as in the binary case.

Both are unregularized, like the class in the chapter.

Run from the repository root:
    python topics/ch07_logistic_regression/exercises/ex07_multinomial_extension/solution.py
"""

from __future__ import annotations

import os

import numpy as np
from sklearn.linear_model import LogisticRegression as SklearnLR
from sklearn.multiclass import OneVsRestClassifier

from ml_from_scratch import LogisticRegression, train_test_split

FIGURE_PATH = "figures/generated/multiclass_logistic_regression.png"
TRIANGLE = ((0.0, 1.5), (-1.5, -1.0), (1.5, -1.0))
ROW = ((-2.5, 0.0), (0.0, 0.0), (2.5, 0.0))


def softmax(z: np.ndarray) -> np.ndarray:
    """Row-wise softmax. Subtracting the row maximum changes nothing and avoids overflow."""
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class MultinomialLogisticRegression:
    """Softmax regression trained by batch gradient descent."""

    def __init__(self, learning_rate: float = 0.5, n_iters: int = 2000):
        self.learning_rate = learning_rate
        self.n_iters = n_iters

    def fit(self, X: np.ndarray, y: np.ndarray) -> MultinomialLogisticRegression:
        self.classes_, codes = np.unique(y, return_inverse=True)
        Y = np.eye(len(self.classes_))[codes]  # one-hot labels, shape (m, K)
        Xb = np.column_stack([np.ones(len(X)), X])
        W = np.zeros((Xb.shape[1], len(self.classes_)))
        self.cost_history_ = []
        for _ in range(self.n_iters):
            P = softmax(Xb @ W)
            self.cost_history_.append(float(-np.mean(np.log(P[np.arange(len(P)), codes]))))
            W -= self.learning_rate * Xb.T @ (P - Y) / len(Xb)
        self.intercept_, self.coef_ = W[0], W[1:].T  # one row of coefficients per class
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Class probabilities, shape (m, K); every row sums to 1."""
        return softmax(X @ self.coef_.T + self.intercept_)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(self.predict(X) == y))


class OvRLogisticRegression:
    """One-vs-rest: one binary ``LogisticRegression`` per class."""

    def __init__(self, learning_rate: float = 0.5, n_iters: int = 2000):
        self.learning_rate = learning_rate
        self.n_iters = n_iters

    def fit(self, X: np.ndarray, y: np.ndarray) -> OvRLogisticRegression:
        self.classes_ = np.unique(y)
        self.models_ = [
            LogisticRegression(
                learning_rate=self.learning_rate, n_iters=self.n_iters, penalty=None
            ).fit(X, (y == c).astype(int))
            for c in self.classes_
        ]
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Column k is P(class k against the rest). The K models are trained separately,
        so a row need not sum to 1."""
        return np.column_stack([m.predict_proba(X)[:, 1] for m in self.models_])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(self.predict(X) == y))


def make_three_classes(
    counts=(200, 200, 200), centers=TRIANGLE, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Three Gaussian clouds with standard deviation 1; ``counts[k]`` points in class k."""
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(3), counts)
    return np.asarray(centers)[y] + rng.standard_normal((len(y), 2)), y


def compare_models(X: np.ndarray, y: np.ndarray) -> dict:
    """Test accuracy and recall of class 1 for both versions and for scikit-learn's."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    # C = 1e10 switches scikit-learn's default penalty off, as in the chapter.
    models = {
        "softmax, ours": MultinomialLogisticRegression(),
        "softmax, scikit-learn": SklearnLR(C=1e10, max_iter=5000),
        "one-vs-rest, ours": OvRLogisticRegression(),
        "one-vs-rest, scikit-learn": OneVsRestClassifier(SklearnLR(C=1e10, max_iter=5000)),
    }
    for model in models.values():
        model.fit(X_train, y_train)
    return {
        "models": models,
        "accuracy": {name: float(m.score(X_test, y_test)) for name, m in models.items()},
        "recall_1": {
            name: float(np.mean(m.predict(X_test[y_test == 1]) == 1)) for name, m in models.items()
        },
        "test": (X_test, y_test),
    }


def plot_regions(models: dict, X: np.ndarray, y: np.ndarray, path: str = FIGURE_PATH) -> str:
    """Predicted class over the plane, one panel per model."""
    import matplotlib.pyplot as plt

    lo, hi = X.min(axis=0) - 0.5, X.max(axis=0) + 0.5
    xx, yy = np.meshgrid(np.linspace(lo[0], hi[0], 200), np.linspace(lo[1], hi[1], 200))
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    colors = ["C0", "C1", "C2"]
    fig, axes = plt.subplots(1, len(models), figsize=(5.5 * len(models), 4.8), squeeze=False)
    for ax, (title, model) in zip(axes[0], models.items()):
        region = model.predict(grid).reshape(xx.shape)
        ax.contourf(xx, yy, region, levels=[-0.5, 0.5, 1.5, 2.5], colors=colors, alpha=0.25)
        for k, marker in enumerate("o^s"):
            points = X[y == k]
            ax.scatter(
                *points.T, c=colors[k], marker=marker, edgecolors="k", s=25, label=f"class {k}"
            )
        ax.set(xlabel="$x_1$", ylabel="$x_2$", title=title)
        ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main() -> dict[str, dict]:
    settings = {
        "in a triangle, 200 points each": {"centers": TRIANGLE},
        "in a row, class 1 small and in the middle": {"centers": ROW, "counts": (1200, 400, 1200)},
    }
    results = {}
    for name, options in settings.items():
        res = compare_models(*make_three_classes(**options))
        results[name] = res
        print(f"Class centers {name} ({len(res['test'][1])} test points)")
        print(f"  {'model':<26} accuracy  recall of class 1")
        for model, accuracy in res["accuracy"].items():
            print(f"  {model:<26} {accuracy:.4f}    {res['recall_1'][model]:.4f}")
        print()
    print("On the triangle all four agree. In the row, no straight line separates the middle")
    print("class from the other two, so its one-vs-rest model gives every point about the same")
    print("low probability and rarely wins. Softmax trains the three scores together, so")
    print("the middle class can win between the other two.")
    row = results["in a row, class 1 small and in the middle"]
    ours = {k: m for k, m in row["models"].items() if k.endswith("ours")}
    print(f"Figure saved to {plot_regions(ours, *row['test'])}")
    return results


if __name__ == "__main__":
    main()
