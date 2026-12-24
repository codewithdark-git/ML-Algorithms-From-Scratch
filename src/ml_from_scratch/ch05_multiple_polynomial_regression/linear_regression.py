"""Re-export of :class:`LinearRegression` for Chapter 5 (multiple regression).

The maintained implementation is
:mod:`ml_from_scratch.ch04_linear_regression.linear_regression`; multiple and
polynomial regression use the same estimator on a wider feature matrix.
"""

from ml_from_scratch.ch04_linear_regression.linear_regression import LinearRegression

__all__ = ["LinearRegression"]
