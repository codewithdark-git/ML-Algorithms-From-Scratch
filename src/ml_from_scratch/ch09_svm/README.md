# Support Vector Machines (Chapter 9)

[`svm.py`](svm.py) holds two NumPy classifiers for two classes. Both minimize the objective
of `sklearn.svm.SVC`, `0.5 * ||w||^2 + C * sum_i max(0, 1 - y_i f(x_i))`.

| Class | Method | Use it for |
|---|---|---|
| `KernelSVM` | simplified SMO on the dual problem | linear, RBF, polynomial or your own kernel |
| `LinearSVM` | Pegasos (stochastic sub-gradient steps) on the primal problem | a linear boundary on many rows |

```python
from sklearn.datasets import make_moons
from ml_from_scratch import KernelSVM

X, y = make_moons(n_samples=100, noise=0.1, random_state=42)
model = KernelSVM(kernel="rbf", C=1.0, gamma=1.0, max_passes=5, max_iter=200, random_state=0)
model.fit(X, y)
print(model.score(X, y), len(model.support_))  # 0.98 29
```

These are the numbers that Chapter 9 prints for its `SVM` class: with the same settings and
seed, `KernelSVM` makes the same updates. The docstring lists how the argument names differ.

## Choosing the second multiplier

- `selection="random"` (default) is the algorithm of the chapter.
- `selection="max_violation"` always takes the pair that breaks the optimality conditions
  most. It uses no random numbers and usually converges much faster on more than a few
  hundred rows.

`fit` issues a `RuntimeWarning` when it stops at `max_iter` before it has converged. Scale the
features first: an unscaled column with large values slows the training and dominates the
kernel.

## Exercises

The seven exercises are in [`topics/ch09_svm/exercises/`](../../../topics/ch09_svm/exercises/).
The images in `outputs/` come from an earlier version of this code, which animated the
training. No current script creates them.
