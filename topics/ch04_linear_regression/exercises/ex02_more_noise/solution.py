"""Solution for Chapter 4, Exercise 2: More Noise (Easy).

The chapter's house data is generated twice, with noise standard deviations of $30,000
and $100,000. The two data sets use the same houses and the same random draws, only
scaled, so any difference between the fits comes from the noise level alone.

The best possible R^2 is about ``signal variance / (signal variance + noise variance)``.
More noise lowers that ceiling for every model, including the formula that generated
the data. The useful check is therefore the model's R^2 against the R^2 of the true
line on the same data.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ml_from_scratch import LinearRegression, r2_score

FIGURE_PATH = "figures/generated/noise_comparison.png"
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


def fit_line(X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Slope and intercept in dollars, from gradient descent on the standardized size."""
    mu, sd = X.mean(), X.std()
    model = LinearRegression(learning_rate=0.1, n_iters=1000).fit((X - mu) / sd, y)
    slope = float(model.coef_[0] / sd)
    return slope, float(model.intercept_ - slope * mu)


def run(noise: float, n_samples: int = 100, seed: int = 42) -> dict[str, float]:
    """Fit one noise level; report the line, its R^2 and the R^2 of the true line."""
    X, y = make_house_data(n_samples, noise, seed)
    slope, intercept = fit_line(X, y)
    fitted = slope * X.ravel() + intercept
    true_line = TRUE_SLOPE * X.ravel() + TRUE_INTERCEPT
    return {
        "slope": slope,
        "intercept": intercept,
        "r2": float(r2_score(y, fitted)),
        "r2_true_line": float(r2_score(y, true_line)),
        "rmse": float(np.sqrt(np.mean((y - fitted) ** 2))),
    }


def expected_r2(noise: float, low: float = 500.0, high: float = 3500.0) -> float:
    """Population R^2 of the true line; the sizes are uniform on [low, high]."""
    signal_variance = TRUE_SLOPE**2 * (high - low) ** 2 / 12
    return signal_variance / (signal_variance + noise**2)


def plot_fits(results: dict[float, dict[str, float]], path: str = FIGURE_PATH) -> str:
    """Data, fitted line and true line for each noise level."""
    fig, axes = plt.subplots(1, len(results), figsize=(12, 4.5), sharey=True)
    line = np.array([500.0, 3500.0])
    for ax, (noise, r) in zip(axes, results.items()):
        X, y = make_house_data(noise=noise)
        ax.scatter(X, y, s=14, alpha=0.5)
        ax.plot(line, r["slope"] * line + r["intercept"], "tab:blue", label="fitted line")
        ax.plot(line, TRUE_SLOPE * line + TRUE_INTERCEPT, "g--", label="true line")
        ax.set_title(f"Noise {noise:,.0f} dollars: R^2 = {r['r2']:.3f}")
        ax.set_xlabel("size (sq ft)")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("price (dollars)")
    axes[0].legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    print("Chapter 4, Exercise 2: More Noise")
    print(f"100 houses, price = {TRUE_SLOPE:.0f} * size + {TRUE_INTERCEPT:,.0f} + noise\n")
    results = {noise: run(noise) for noise in (30_000.0, 100_000.0)}
    header = ("noise", "slope", "intercept", "RMSE", "R^2", "true line R^2", "expected R^2")
    print("".join(f"{h:>14}" for h in header))
    for noise, r in results.items():
        print(
            f"{noise:>14,.0f}{r['slope']:>14.2f}{r['intercept']:>14,.0f}{r['rmse']:>14,.0f}"
            f"{r['r2']:>14.4f}{r['r2_true_line']:>14.4f}{expected_r2(noise):>14.4f}"
        )
    calm, noisy = results[30_000.0], results[100_000.0]
    print(
        f"\nThe model is not broken. With $100,000 of noise even the true formula scores only"
        f"\n{noisy['r2_true_line']:.4f} on this data. The fitted line scores slightly more because "
        "it was fitted\nto this sample. The RMSE is close to the noise level, the part of the price "
        "that\nsize cannot explain."
        f"\nThe noise does make the parameters less certain: the slope error grows from "
        f"{abs(calm['slope'] - TRUE_SLOPE):.2f}\nto {abs(noisy['slope'] - TRUE_SLOPE):.2f} dollars "
        "per square foot, by the same factor 10/3 as the noise."
    )
    many = run(100_000.0, n_samples=10_000)
    print(
        f"With 10,000 houses at the same noise the slope is {many['slope']:.2f}, but R^2 is still "
        f"{many['r2']:.4f}:\nmore data improves the parameters, not the ceiling set by the noise."
    )
    print(f"Figure saved to {plot_fits(results)}")


if __name__ == "__main__":
    main()
