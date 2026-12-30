"""Sanity checks for the study, data, synthetic, figures, answer key and download functions.

All run on the seeded synthetic market (no download needed). Run: python -m pytest code/tests
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import answer_key  # noqa: E402
import data as dt  # noqa: E402
import download_data  # noqa: E402
import figures  # noqa: E402
import frontier as fr  # noqa: E402
import study  # noqa: E402
import synthetic as syn  # noqa: E402

STOCKS, BENCH, _ = dt.load("sample")


def test_synthetic_params_and_sample():
    """True covariance is symmetric positive definite; samples are seeded and on the 2015 to 2025 calendar."""
    mu, cov = syn.true_params()
    assert cov.shape == (6, 6) and np.allclose(cov, cov.T) and np.linalg.eigvalsh(cov).min() > 0
    a, b = syn.simulate_returns(100), syn.simulate_returns(100)
    assert a.equals(b)                                  # same seed, same draws
    px = syn.sample_prices()
    assert px.index[0] == pd.Timestamp("2015-01-02") and px.index[-1] <= pd.Timestamp("2025-12-31")
    assert "MKT" in px.columns and (px > 0).all().all()


def test_data_load_sample():
    """load() returns aligned stock and benchmark returns with no missing values."""
    assert STOCKS.shape[1] == 10 and STOCKS.index.equals(BENCH.index)
    assert not STOCKS.isna().any().any()
    held, _, _ = dt.load("sample", "heldout")
    assert held.shape[1] == 8


def test_data_load_real_if_present():
    """If the real files are in data/, both load with 2765 daily returns (2766 prices)."""
    if not os.path.exists(os.path.join(dt.DATA, "prices.csv")):
        return
    s, b, _ = dt.load("real", "main")
    h, _, _ = dt.load("real", "heldout")
    assert len(s) == len(b) == len(h) == 2765 and s.shape[1] == 10 and h.shape[1] == 8


def test_annualize_port_stats_max_return():
    """annualize scales by 252; port_stats of a single asset is that asset; max_return fills the cap."""
    r = syn.simulate_returns(300)
    mu, cov = fr.annualize(r)
    assert np.allclose(mu, r.mean().values * 252) and np.allclose(cov, r.cov().values * 252)
    e0 = np.eye(len(mu))[0]
    ret, vol, sh = fr.port_stats(e0, mu, cov)
    assert np.isclose(ret, mu[0]) and np.isclose(vol, np.sqrt(cov[0, 0])) and np.isclose(sh, ret / vol)
    top, w = fr.max_return(mu, 0.25)
    assert np.isclose(w.sum(), 1) and w.max() <= 0.25 + 1e-12 and np.isclose(top, w @ mu)


def test_frontier_is_increasing():
    """Along the frontier, return and volatility both rise from min variance to max return."""
    mu, cov = syn.true_params()
    f = fr.frontier(mu, cov, 0.25, 15)
    assert np.all(np.diff(f["ret"]) > -1e-9) and np.all(np.diff(f["vol"]) > -1e-9)


def test_rebalance_dates():
    """20 rebalances, each the first trading day of Jan, Apr, Jul or Oct in 2021 to 2025."""
    d = study.rebalance_dates(STOCKS.index)
    assert len(d) == 20 and all(x.month in (1, 4, 7, 10) and x.day <= 7 for x in d)
    assert d[0] == STOCKS.index[STOCKS.index >= "2021-01-01"][0]
    assert len(study.rebalance_dates(STOCKS.index, 1)) == 20


def test_hold_period_by_hand():
    """Two assets, two days, worked by hand: drift, turnover and the cost on day one."""
    R = pd.DataFrame([[0.10, 0.0], [0.0, 0.10]])
    gross, net, to, w_end = study.hold_period(R, np.array([.5, .5]), np.zeros(2), 0.001)
    assert np.isclose(gross.iloc[0], 0.05) and np.isclose(gross.iloc[1], 1.10 / 1.05 - 1)
    assert np.isclose(to, 1.0) and np.isclose(net.iloc[0], 0.05 - 0.001) and np.isclose(net.iloc[1], gross.iloc[1])
    assert np.allclose(w_end, [.5, .5])


def test_ann_sharpe():
    """Annualized Sharpe is mean / sd * sqrt(252); a flat series gives NaN."""
    x = pd.Series([0.01, -0.005, 0.002, 0.004])
    assert np.isclose(study.ann_sharpe(x), x.mean() / x.std() * np.sqrt(252))
    assert np.isnan(study.ann_sharpe(pd.Series([0.0, 0.0, 0.0])))


def test_run_has_no_look_ahead():
    """Scrambling every return from the first rebalance on leaves the first quarter's estimates unchanged."""
    q, series = study.run(STOCKS, BENCH, windows=(60,))
    assert len(q) == 4 * 20 and set(series) >= {"1/N", "benchmark"}
    first = study.rebalance_dates(STOCKS.index)[0]
    s2 = STOCKS.copy()
    s2.loc[s2.index >= first] = s2.loc[s2.index >= first].values[::-1]
    q2, _ = study.run(s2, BENCH, windows=(60,))
    a = q[q.quarter == first.date()].is_sharpe.values
    b = q2[q2.quarter == first.date()].is_sharpe.values
    assert np.allclose(a, b)
    summ = study.summarize(q, series)
    assert len(summ) == 4 + 2 and (summ.sharpe_net <= summ.sharpe_gross + 1e-12).all()


def test_verdict_toy():
    """verdict compares medians and counts quarters where capped is smaller."""
    rows = []
    for k in range(10):
        rows.append({"window": 60, "rule": "long only", "portfolio": "max Sharpe", "gap": 2.0 + k / 10})
        rows.append({"window": 60, "rule": "capped", "portfolio": "max Sharpe", "gap": 1.0 + k / 10})
    v = study.verdict(pd.DataFrame(rows))
    assert bool(v.capped_smaller.iloc[0]) and v.quarters_capped_smaller.iloc[0] == 10
    assert v.wilcoxon_p_one_sided.iloc[0] < 0.01


def test_figures_write(tmp_path, monkeypatch):
    """make_all writes the three figure files."""
    monkeypatch.setattr(figures, "FIGS", str(tmp_path))
    q, series = study.run(STOCKS, BENCH)
    figures.make_all(STOCKS, q, series, "_t")
    assert sorted(os.listdir(tmp_path)) == ["fig1_frontier_example_t.png", "fig2_sharpe_gap_t.png",
                                            "fig3_growth_t.png"]


def test_answer_key_numbers():
    """Each scenario lists all five portfolios with in sample and next quarter numbers."""
    for k in (1, 2, 3):
        text = answer_key.scenario_numbers(STOCKS, k)
        assert text.startswith(f"Scenario {k}") and text.count("|") == 6


def test_download_fetch_drops_missing(tmp_path, monkeypatch):
    """fetch() keeps only dates where every ticker has a price, and saves them (no network: fake download)."""
    idx = pd.bdate_range("2015-01-02", periods=4)
    fake = pd.concat({"Close": pd.DataFrame({"AAA": [1, 2, np.nan, 4], "BBB": [1, 2, 3, 4]}, index=idx)}, axis=1)
    monkeypatch.setattr(download_data.yf, "download", lambda *a, **k: fake)
    out = download_data.fetch(["AAA", "BBB"], str(tmp_path / "p.csv"))
    assert len(out) == 3 and os.path.exists(tmp_path / "p.csv")


if __name__ == "__main__":
    import tempfile

    class _MP:
        """Minimal stand in for pytest's monkeypatch when run without pytest."""
        def setattr(self, obj, name, val):
            setattr(obj, name, val)

    import pathlib
    for name, t in [(k, v) for k, v in dict(globals()).items() if k.startswith("test_")]:
        args = []
        if "tmp_path" in t.__code__.co_varnames[:t.__code__.co_argcount]:
            args = [pathlib.Path(tempfile.mkdtemp()), _MP()]
        t(*args)
        print("PASS", name)
