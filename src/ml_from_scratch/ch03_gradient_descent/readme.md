# Gradient Descent (Chapter 3)

| File | What it holds |
|---|---|
| [`optimization.py`](optimization.py) | The descent functions below, `learning_rate_schedule` and `MomentumOptimizer` |
| [`validation.py`](validation.py) | Input checks that the whole package uses |
| [`randomness.py`](randomness.py) | `set_seed` and `get_rng` |
| [`notebooks/`](notebooks/) | One notebook each for batch, stochastic and mini-batch descent |

The three variants differ only in how many rows they use for each update:

| Function | Rows per update | Updates per pass over `n` rows |
|---|---|---|
| `batch_gradient_descent` | all `n` | 1 |
| `minibatch_gradient_descent` | `batch_size` | about `n / batch_size` |
| `stochastic_gradient_descent` | 1 | `n` |

`gradient_descent` covers all three through its `batch_size` argument. All of them minimize
the half mean squared error `J(w) = ||Xw - y||^2 / (2n)`, and return the weights (intercept
first) and the cost history:

```python
import numpy as np
from ml_from_scratch import gradient_descent

X = np.array([[1.0], [2.0], [3.0]])
y = np.array([3.0, 5.0, 7.0])  # y = 2x + 1

weights, costs = gradient_descent(X, y, learning_rate=0.1, n_iters=2000)
print(weights.round(3))  # [1. 2.]
```

`MomentumOptimizer` keeps a running sum of past gradients: each step computes
`velocity = momentum * velocity + gradient`, then `weights -= learning_rate * velocity`.

Scale the features before you train. A column with large values forces a small learning
rate, and all other weights then move slowly.

The five exercises are in
[`topics/ch03_gradient_descent/exercises/`](../../../topics/ch03_gradient_descent/exercises/).
