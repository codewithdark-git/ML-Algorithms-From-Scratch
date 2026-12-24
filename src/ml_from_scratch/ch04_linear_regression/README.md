# Linear Regression (Chapter 4)

| File | What it holds |
|---|---|
| [`linear_regression.py`](linear_regression.py) | `LinearRegression`: the half mean squared error and its gradient |
| [`base.py`](base.py) | `BaseLinearModel`: the training loop, the closed-form solver and prediction. Chapters 6 and 7 reuse it |
| [`notebooks/`](notebooks/) | Worked examples, some with scikit-learn for comparison |

`fit` uses gradient descent. `fit_normal_equation` solves the same problem in one step:

```python
import numpy as np
from ml_from_scratch import LinearRegression

X = np.array([[1.0], [2.0], [3.0]])
y = np.array([3.0, 5.0, 7.0])  # y = 2x + 1

exact = LinearRegression().fit_normal_equation(X, y)
descent = LinearRegression(learning_rate=0.1, n_iters=2000).fit(X, y)
print(exact.coef_.round(4), round(exact.intercept_, 4))      # [2.] 1.0
print(descent.coef_.round(4), round(descent.intercept_, 4))  # [2.] 1.0
```

The six exercises are in
[`topics/ch04_linear_regression/exercises/`](../../../topics/ch04_linear_regression/exercises/).
