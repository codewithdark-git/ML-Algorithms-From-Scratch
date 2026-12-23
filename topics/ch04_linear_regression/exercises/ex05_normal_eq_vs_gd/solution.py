"""Solution for Chapter 4, Exercise 5: Normal Equation vs Gradient Descent (Medium).

``fit_normal_equation()`` and ``fit()`` run on the same house data, first with 100 and
then with 10,000 examples (100,000 is added to see the trend). Gradient descent runs in
two versions, as in the chapter: on the raw size with learning rate 1e-7, and on the
standardized size with learning rate 0.1.

"Accurate" can mean two things, so the table shows both: the gap to the exact
least-squares solution, which only the algorithm controls, and the parameters
themselves next to the true values (200 and 50,000), which also depend on the noise in
the sample.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from ml_from_scratch import LinearRegression

TRUE_SLOPE = 200.0
TRUE_INTERCEPT = 50_000.0


def make_house_data(
    n_samples: int = 100, noise: float = 30_000.0, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """The chapter's house prices: ``y = 200 x + 50,000 + noise``, x in square feet."""
    # RandomState(42) draws the same numbers as np.random.seed(42) in the book's listing.
    rng = np.random.RandomState(seed)
    X = rng.rand(n_samples, 1) * 3000 + 500
    y = TRUE_INTERCEPT + TRUE_SLOPE * X.ravel() + noise * rng.randn(n_samples)
    return X, y


def fit_exact(X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Slope and intercept from ``fit_normal_equation`` on the raw size."""
    model = LinearRegression().fit_normal_equation(X, y)
    return float(model.coef_[0]), float(model.intercept_)


def fit_gd_raw(X: np.ndarray, y: np.ndarray, n_iters: int = 10_000) -> tuple[float, float]:
    """The chapter's first run: raw size, learning rate 1e-7."""
    model = LinearRegression(learning_rate=1e-7, n_iters=n_iters).fit(X, y)
    return float(model.coef_[0]), float(model.intercept_)


def fit_gd_scaled(X: np.ndarray, y: np.ndarray, n_iters: int = 1000) -> tuple[float, float]:
    """The chapter's second run: standardized size, learning rate 0.1.

    The scaling and the conversion back to dollars per square foot are part of the fit, so
    their time counts too.
    """
    mu, sd = X.mean(), X.std()
    model = LinearRegression(learning_rate=0.1, n_iters=n_iters).fit((X - mu) / sd, y)
    slope = float(model.coef_[0] / sd)
    return slope, float(model.intercept_ - slope * mu)


def timed(
    fit: Callable[[np.ndarray, np.ndarray], tuple[float, float]],
    X: np.ndarray,
    y: np.ndarray,
    repeats: int = 3,
) -> tuple[tuple[float, float], float]:
    """The fitted parameters and the median wall time in seconds."""
    seconds = []
    for _ in range(repeats):
        start = time.perf_counter()
        params = fit(X, y)
        seconds.append(time.perf_counter() - start)
    return params, float(np.median(seconds))


def main() -> None:
    print("Chapter 4, Exercise 5: Normal Equation vs Gradient Descent")
    print(f"price = {TRUE_SLOPE:.0f} * size + {TRUE_INTERCEPT:,.0f} + noise")
    for n in (100, 10_000, 100_000):
        X, y = make_house_data(n)
        methods = {"Normal Equation": fit_exact, "GD, standardized, 1,000 it": fit_gd_scaled}
        if n <= 10_000:  # 10,000 passes over 100,000 rows take long and add nothing new
            methods["GD, raw size, 10,000 it"] = fit_gd_raw
        exact = fit_exact(X, y)
        print(f"\n{n:,} examples")
        print(f"{'method':<28}{'slope':>10}{'intercept':>12}{'slope gap':>12}{'ms':>10}")
        for name, fit in methods.items():
            (slope, intercept), seconds = timed(fit, X, y)
            gap = abs(slope - exact[0])
            print(f"{name:<28}{slope:>10.4f}{intercept:>12,.1f}{gap:>12.1e}{1000 * seconds:>10.2f}")

    X, y = make_house_data(10_000)
    exact = fit_exact(X, y)
    print("\nStandardized gradient descent on 10,000 examples approaches the exact slope:")
    for n_iters in (10, 25, 50, 100, 200):
        gap = abs(fit_gd_scaled(X, y, n_iters)[0] - exact[0])
        print(f"  {n_iters:>4} iterations: gap {gap:.1e}")
    print(
        "\nThe Normal Equation gives the least-squares answer in one step and is the faster method"
        "\nhere at every size, so the larger data set does not change the answer: with one"
        "\nfeature, both methods cost time proportional to the number of rows. Gradient descent"
        "\nreaches the same parameters on the standardized size. On the raw size its intercept is"
        "\nstill near zero after 10,000 iterations. More rows do bring the parameters closer to"
        "\nthe true values 200 and 50,000, but for the exact fit just as much."
    )


if __name__ == "__main__":
    main()
