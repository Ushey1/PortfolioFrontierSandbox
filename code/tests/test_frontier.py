"""Correctness checks for the frontier engine. Run: python -m pytest code/tests  (or python code/tests/test_frontier.py)"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import frontier as fr  # noqa: E402
import synthetic as syn  # noqa: E402

MU, COV = syn.true_params()


def test_min_variance_matches_closed_form():
    """Unconstrained optimizer equals inv(S)1 / 1'inv(S)1 within 1e-6."""
    w_opt = fr.min_variance(COV, cap=None)
    w_cf = fr.min_variance_closed_form(COV)
    assert np.max(np.abs(w_opt - w_cf)) < 1e-6


def test_frontier_matches_analytic_unconstrained():
    """Unconstrained frontier vols match Merton's formula within 1e-6."""
    targets = np.linspace(0.05, 0.12, 8)
    vols = [fr.port_stats(fr.target_return_portfolio(MU, COV, t, None), MU, COV)[1] for t in targets]
    assert np.max(np.abs(np.array(vols) - fr.analytic_frontier_vol(MU, COV, targets))) < 1e-6


def test_max_sharpe_unconstrained_closed_form():
    """Constrained-code path with a loose cap equals the closed form tangency when that is long only."""
    w_cf = fr.max_sharpe(MU, COV, cap=None)
    if w_cf.min() >= 0:
        w_lo = fr.max_sharpe(MU, COV, cap=1.0)
        assert np.max(np.abs(w_lo - w_cf)) < 1e-5


def test_hand_computation_three_assets():
    """3-asset diagonal case by hand: min variance weights are proportional to 1/var."""
    cov = np.diag([0.04, 0.09, 0.16])
    expected = np.array([1 / 0.04, 1 / 0.09, 1 / 0.16])
    expected /= expected.sum()   # by hand: 25, 11.11, 6.25 over 42.36 -> 0.5902, 0.2623, 0.1475
    assert np.allclose(expected, [0.5902, 0.2623, 0.1475], atol=1e-4)
    assert np.allclose(fr.min_variance(cov, cap=1.0), expected, atol=1e-6)


def test_weights_respect_rules():
    """Weights sum to 1, are non-negative, and respect the 25% cap on every frontier point."""
    for cap in (1.0, 0.25):
        f = fr.frontier(MU, COV, cap=cap, n_points=15)
        w = f["weights"]
        assert np.allclose(w.sum(axis=1), 1, atol=1e-6)
        assert w.min() >= -1e-9 and w.max() <= cap + 1e-6
        for mw in (fr.min_variance(COV, cap), fr.max_sharpe(MU, COV, cap)):
            assert abs(mw.sum() - 1) < 1e-6 and mw.max() <= cap + 1e-6


def test_capped_frontier_is_inside_long_only():
    """A tighter rule can never beat the looser one: capped max Sharpe <= long only max Sharpe."""
    s_lo = fr.port_stats(fr.max_sharpe(MU, COV, 1.0), MU, COV)[2]
    s_cap = fr.port_stats(fr.max_sharpe(MU, COV, 0.25), MU, COV)[2]
    assert s_cap <= s_lo + 1e-9


def test_direct_return_calculation_matches_plot():
    """Mean and vol of the daily return series built from weights equal port_stats on the sample estimates."""
    r = syn.simulate_returns(n_days=500)
    mu, cov = fr.annualize(r)
    w = fr.max_sharpe(mu, cov, 0.25)
    series = r.values @ w
    assert abs(series.mean() * 252 - fr.port_stats(w, mu, cov)[0]) < 1e-10
    assert abs(series.std(ddof=1) * np.sqrt(252) - fr.port_stats(w, mu, cov)[1]) < 1e-10


def test_estimates_converge_to_truth():
    """Known case: with a long synthetic sample the estimated min variance portfolio is near the true one."""
    r = syn.simulate_returns(n_days=252 * 40)
    _, cov_hat = fr.annualize(r)
    w_true = fr.min_variance(COV, 1.0)
    w_hat = fr.min_variance(cov_hat, 1.0)
    assert np.max(np.abs(w_true - w_hat)) < 0.03


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"{len(tests)} tests passed")
