"""Solution for Chapter 6, Exercise 3: Scale Sensitivity (Medium).

Two features, one in [0, 1] and one in [0, 10000]. Fit Ridge on the raw features
and on standardized features, then compare coefficients and test R^2.

The penalty charges every squared weight the same price, but a feature with a
small range needs a large weight to have any effect. When the features are
uncorrelated, Ridge multiplies the least-squares weight of feature j by

    n var(x_j) / (n var(x_j) + alpha).

On raw data that factor is well below 1 for the [0, 1] feature and almost
exactly 1 for the [0, 10000] one. After standardization every variance is 1, so
both weights shrink by the same share.

``RidgeRegression`` uses scikit-learn's scale, where the book's lambda = 1 is
``alpha = 2 n lambda = 2 n``. The script shows both ``alpha = 1`` and that much
stronger setting. All fits use the closed form; gradient descent on the raw
features would need a learning rate below about 1e-7.
"""

from __future__ import annotations

import numpy as np

from ml_from_scratch import RidgeRegression, StandardScaler, r2_score, train_test_split

TRUE_COEF = np.array([2.0, 0.0003])
TRUE_INTERCEPT = 5.0


def make_two_scale_data(
    n_samples: int = 100, noise: float = 0.3, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """``x1 ~ U[0, 1]``, ``x2 ~ U[0, 10000]``, ``y = 5 + 2 x1 + 0.0003 x2 + noise``.

    Over their ranges the two features move ``y`` by similar amounts, 2 and 3.
    """
    rng = np.random.default_rng(random_state)
    X = np.column_stack((rng.uniform(0, 1, n_samples), rng.uniform(0, 10_000, n_samples)))
    return X, TRUE_INTERCEPT + X @ TRUE_COEF + rng.normal(0.0, noise, n_samples)


def compare_raw_vs_scaled(X_train, X_test, y_train, y_test, alpha: float = 1.0) -> dict:
    """Fit Ridge on raw and on standardized features.

    Coefficients are reported in original units for both fits. ``*_kept`` is the share of
    each least-squares coefficient that survives the penalty.
    """
    ols = RidgeRegression(alpha=0.0).fit_normal_equation(X_train, y_train)
    raw = RidgeRegression(alpha=alpha).fit_normal_equation(X_train, y_train)
    scaler = StandardScaler().fit(X_train)  # training statistics only
    scaled = RidgeRegression(alpha=alpha).fit_normal_equation(scaler.transform(X_train), y_train)
    scaled_coef = scaled.coef_ / scaler.scale_
    return {
        "ols_coef": ols.coef_,
        "raw_coef": raw.coef_,
        "scaled_coef": scaled_coef,
        "raw_kept": raw.coef_ / ols.coef_,
        "scaled_kept": scaled_coef / ols.coef_,
        "ols_test_r2": float(r2_score(y_test, ols.predict(X_test))),
        "raw_test_r2": float(r2_score(y_test, raw.predict(X_test))),
        "scaled_test_r2": float(r2_score(y_test, scaled.predict(scaler.transform(X_test)))),
    }


def main() -> dict:
    X, y = make_two_scale_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)
    results = {}
    for alpha, note in ((1.0, "lambda = 1 on scikit-learn's scale"),
                        (2.0 * len(y_train), "lambda = 1 on the book's scale")):
        res = results[alpha] = compare_raw_vs_scaled(X_train, X_test, y_train, y_test, alpha)
        print(f"alpha = {alpha:g} ({note})")
        print(f"  {'fit':>13} | {'x1 coef':>8} | {'x2 coef':>9} | {'x1 kept':>7} | "
              f"{'x2 kept':>7} | {'test R^2':>8}")
        ols = res["ols_coef"]
        print(f"  {'least squares':>13} | {ols[0]:>8.4f} | {ols[1]:>9.2e} | "
              f"{1:>7.1%} | {1:>7.1%} | {res['ols_test_r2']:>8.4f}")
        for name in ("raw", "scaled"):
            coef, kept = res[f"{name}_coef"], res[f"{name}_kept"]
            print(f"  {name:>13} | {coef[0]:>8.4f} | {coef[1]:>9.2e} | {kept[0]:>7.1%} | "
                  f"{kept[1]:>7.1%} | {res[f'{name}_test_r2']:>8.4f}")
    print("\nOn raw features the penalty falls almost entirely on x1, only because x1 is")
    print("measured in small units. Standardizing makes the penalty treat both alike.")
    print("Scaling does not make a penalty the right size: the book-scale lambda = 1 is far")
    print("too strong for these two useful features whether or not they are scaled.")
    return results


if __name__ == "__main__":
    main()
