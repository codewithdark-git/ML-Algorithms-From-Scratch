"""Tests for Chapter 6, Exercise 6: Correlated Features and Elastic Net."""

from pathlib import Path

import numpy as np
import pytest


def test_features_come_in_correlated_pairs(solution) -> None:
    X, _ = solution.make_pair_data()
    corr = np.corrcoef(X.T)
    for j in range(0, 10, 2):
        assert corr[j, j + 1] > 0.99
        others = np.delete(corr[j], [j, j + 1])
        assert np.abs(others).max() < 0.35


@pytest.mark.parametrize("seed", [0, 1, 42])
def test_elastic_net_shares_and_lasso_does_not(solution, seed) -> None:
    coefs = solution.fit_models(*solution.make_pair_data(random_state=seed), l1_ratios=(0.5,))
    enet, lasso = coefs["Elastic Net 0.5"], coefs["Lasso"]
    assert solution.pair_balance(enet)[:3].min() > 0.9
    assert solution.pair_balance(lasso)[:3].min() < 0.1
    # Both keep the pairs that matter; Elastic Net keeps or drops each pair as a whole.
    assert np.all(np.abs(lasso.reshape(-1, 2)).max(axis=1)[:3] > 0.5)
    kept = enet.reshape(-1, 2) != 0
    np.testing.assert_array_equal(kept[:, 0], kept[:, 1])
    assert np.count_nonzero(coefs["Ridge"]) == 10


@pytest.mark.parity
def test_coefficients_match_sklearn(solution) -> None:
    linear_model = pytest.importorskip("sklearn.linear_model")
    X, y = solution.make_pair_data()
    coefs = solution.fit_models(X, y, l1_ratios=(0.5,))
    settings = {"tol": 1e-10, "max_iter": 100_000}
    references = {
        "Ridge": linear_model.Ridge(alpha=20.0),
        "Lasso": linear_model.Lasso(alpha=0.1, **settings),
        "Elastic Net 0.5": linear_model.ElasticNet(alpha=0.2, l1_ratio=0.5, **settings),
    }
    for name, reference in references.items():
        np.testing.assert_allclose(coefs[name], reference.fit(X, y).coef_, atol=0.01)


def test_pair_balance_edge_cases(solution) -> None:
    balance = solution.pair_balance(np.array([2.0, 2.0, -3.0, 0.0, 1.0, -4.0, 0.0, 0.0]))
    np.testing.assert_allclose(balance, [1.0, 0.0, 0.25, np.nan])


def test_share_of_first_member_by_hand(solution, monkeypatch) -> None:
    pair_3 = {"Lasso": [0.0, -2.0], "Elastic Net 0.5": [3.0, 1.0]}
    coefs = {name: np.array([9.0] * 4 + pair + [9.0] * 4) for name, pair in pair_3.items()}
    monkeypatch.setattr(solution, "fit_models", lambda X, y, l1_ratios: coefs)
    shares = solution.share_of_first_member(n_repeats=2)
    np.testing.assert_allclose(shares["Lasso"], [0.0, 0.0])
    np.testing.assert_allclose(shares["Elastic Net 0.5"], [0.75, 0.75])


@pytest.mark.slow
def test_main_runs_end_to_end(solution, monkeypatch) -> None:
    share = solution.share_of_first_member
    monkeypatch.setattr(solution, "share_of_first_member", lambda: share(n_repeats=3))
    coefs = solution.main()
    assert set(coefs) == {"Ridge", "Lasso"} | {f"Elastic Net {r:g}" for r in (0.2, 0.5, 0.8)}
    assert Path(solution.FIGURE_PATH).stat().st_size > 5_000


def test_starter_shows_the_first_todo(starter) -> None:
    with pytest.raises(NotImplementedError, match="TODO 1"):
        starter.main()
