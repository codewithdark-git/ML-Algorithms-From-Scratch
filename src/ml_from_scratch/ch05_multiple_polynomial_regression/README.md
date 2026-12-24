# Multiple and Polynomial Regression (Chapter 5)

| File | What it holds |
|---|---|
| [`preprocessing.py`](preprocessing.py) | `StandardScaler`, `SimpleImputer`, `PolynomialFeatures`, `train_test_split` |
| [`linear_regression.py`](linear_regression.py) | The `LinearRegression` of Chapter 4 under a second name; nothing new |
| [`notebooks/`](notebooks/) | Worked examples, some with scikit-learn for comparison |

Multiple and polynomial regression use the same model as Chapter 4 on a wider feature
matrix. Fit the scaler on the training rows only:

```python
import numpy as np
from ml_from_scratch import LinearRegression, PolynomialFeatures, StandardScaler, train_test_split

rng = np.random.default_rng(0)
X = rng.uniform(-3, 3, size=(100, 1))
y = 1 + 2 * X[:, 0] - X[:, 0] ** 2 + rng.normal(0, 0.1, size=100)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
poly = PolynomialFeatures(degree=2, include_bias=False)
scaler = StandardScaler()
Z_train = scaler.fit_transform(poly.fit_transform(X_train))
Z_test = scaler.transform(poly.transform(X_test))

model = LinearRegression().fit_normal_equation(Z_train, y_train)
print(round(model.score(Z_test, y_test), 4))  # 0.9996
```

The six exercises are in
[`topics/ch05_multiple_polynomial_regression/exercises/`](../../../topics/ch05_multiple_polynomial_regression/exercises/).
