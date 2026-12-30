"""Walk forward study: long only vs. capped frontier portfolios, 2021 to 2025.

Run from the project root:
    python code/study.py                 # real data (needs data/prices.csv, data/prices_heldout.csv)
    python code/study.py --data sample   # seeded synthetic market, no download needed

Writes CSV tables to code/output/ and figures to report/figures/.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import data as dt
import frontier as fr

ROOT = dt.ROOT
OUT = os.path.join(ROOT, "code", "output")
FIGS = os.path.join(ROOT, "report", "figures")
WINDOWS = (60, 120, 252)
RULES = {"long only": 1.0, "capped": 0.25}
COST = 0.0010            # 10 bps per unit of turnover
TEST_START, TEST_END = "2021-01-01", "2025-12-31"


def rebalance_dates(index, offset_months=0):
    """First trading day of each quarter in the test period, shifted by offset_months."""
    months = [1 + offset_months, 4 + offset_months, 7 + offset_months, 10 + offset_months]
    out = []
    for year in range(2021, 2026):
        for m in months:
            t = pd.Timestamp(year=year, month=m, day=1)
            pos = index.searchsorted(t)
            if pos < len(index) and index[pos] <= pd.Timestamp(TEST_END):
                out.append(index[pos])
    return out


def hold_period(R, w, w_prev, cost):
    """Buy and hold weights w over the return block R (drifting, no rebalance inside).

    Returns (gross daily returns, net daily returns, turnover, end-of-period drifted weights).
    Turnover is measured against the drifted weights left from the previous period.
    """
    growth = (1 + R).cumprod()
    value = growth.values * w
    v = value.sum(axis=1)
    gross = pd.Series(np.diff(np.concatenate([[1.0], v])) / np.concatenate([[1.0], v[:-1]]), index=R.index)
    turnover = float(np.abs(w - w_prev).sum())
    net = gross.copy()
    net.iloc[0] -= cost * turnover
    return gross, net, turnover, value[-1] / v[-1]


def ann_sharpe(x):
    """Annualized Sharpe (rf = 0) of a daily return series."""
    s = x.std(ddof=1)
    return float(x.mean() / s * np.sqrt(252)) if s > 0 else np.nan


def run(stocks, bench, windows=WINDOWS, rules=RULES, offset_months=0, cost=COST):
    """Run every (window, rule, portfolio) strategy plus 1/N and the benchmark.

    Returns (per-quarter DataFrame, dict of daily gross and net series per strategy).
    """
    idx = stocks.index
    reb = rebalance_dates(idx, offset_months)
    ends = reb[1:] + [idx[idx <= pd.Timestamp(TEST_END)][-1] + pd.Timedelta(days=1)]
    n = stocks.shape[1]
    rows, series = [], {}

    specs = [(L, rule, port) for L in windows for rule in rules for port in ("max Sharpe", "min variance")]
    for L, rule, port in specs:
        cap = rules[rule]
        w_prev = np.zeros(n)
        g_all, n_all = [], []
        for start, end in zip(reb, ends):
            pos = idx.get_loc(start)
            est = stocks.iloc[pos - L:pos]          # only data before the rebalance day
            mu, cov = fr.annualize(est)
            w = fr.max_sharpe(mu, cov, cap) if port == "max Sharpe" else fr.min_variance(cov, cap)
            is_ret, is_vol, is_sh = fr.port_stats(w, mu, cov)
            block = stocks.loc[(idx >= start) & (idx < end)]
            gross, net, to, w_prev = hold_period(block, w, w_prev, cost)
            g_all.append(gross)
            n_all.append(net)
            rows.append({"window": L, "rule": rule, "portfolio": port, "quarter": start.date(),
                         "is_sharpe": is_sh, "real_sharpe": ann_sharpe(gross),
                         "gap": is_sh - ann_sharpe(gross), "is_return": is_ret, "is_vol": is_vol,
                         "real_return": float((1 + gross).prod() - 1), "turnover": to,
                         "max_weight": float(w.max()), "n_held": int((w > 1e-4).sum())})
        series[(L, rule, port)] = (pd.concat(g_all), pd.concat(n_all))

    # baselines: 1/N rebalanced each quarter with the same costs, benchmark buy and hold
    w_prev, g_all, n_all = np.zeros(n), [], []
    for start, end in zip(reb, ends):
        block = stocks.loc[(idx >= start) & (idx < end)]
        gross, net, _, w_prev = hold_period(block, np.full(n, 1 / n), w_prev, cost)
        g_all.append(gross)
        n_all.append(net)
    series["1/N"] = (pd.concat(g_all), pd.concat(n_all))
    b = bench.loc[(bench.index >= reb[0]) & (bench.index < ends[-1])].copy()
    b_net = b.copy()
    b_net.iloc[0] -= cost
    series["benchmark"] = (b, b_net)
    return pd.DataFrame(rows), series


def summarize(q, series):
    """One row per strategy: median quarterly Sharpe gap and full period performance."""
    out = []
    for key, (g, n) in series.items():
        row = {"strategy": key if isinstance(key, str) else f"{key[2]}, {key[1]}, {key[0]}d"}
        if not isinstance(key, str):
            L, rule, port = key
            s = q[(q.window == L) & (q.rule == rule) & (q.portfolio == port)]
            row.update(window=L, rule=rule, portfolio=port,
                       median_is_sharpe=s.is_sharpe.median(), median_real_sharpe=s.real_sharpe.median(),
                       median_gap=s.gap.median(), gap_q25=s.gap.quantile(.25), gap_q75=s.gap.quantile(.75),
                       share_below_is=(s.real_sharpe < s.is_sharpe).mean(),
                       avg_turnover=s.turnover.mean(), avg_max_weight=s.max_weight.mean())
        row.update(ann_return_gross=g.mean() * 252, ann_vol=g.std() * np.sqrt(252),
                   sharpe_gross=ann_sharpe(g), sharpe_net=ann_sharpe(n),
                   ann_return_net=n.mean() * 252, total_return_net=float((1 + n).prod() - 1))
        out.append(row)
    return pd.DataFrame(out)


def verdict(q, rules=RULES):
    """Hypothesis check per window: capped max Sharpe gap vs. long only gap, paired by quarter."""
    rows = []
    lo, cp = list(rules)[0], list(rules)[1]
    for L in sorted(q.window.unique()):
        a = q[(q.window == L) & (q.rule == lo) & (q.portfolio == "max Sharpe")].gap.values
        b = q[(q.window == L) & (q.rule == cp) & (q.portfolio == "max Sharpe")].gap.values
        d = b - a
        p = wilcoxon(d, alternative="less").pvalue if np.any(d != 0) else np.nan
        rows.append({"window": L, "median_gap_long_only": np.median(a), "median_gap_capped": np.median(b),
                     "capped_smaller": bool(np.median(b) < np.median(a)),
                     "quarters_capped_smaller": int((d < 0).sum()), "quarters": len(d),
                     "wilcoxon_p_one_sided": p})
    return pd.DataFrame(rows)


def main():
    """Run the study, write the CSV tables and figures, print the results."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", choices=["real", "sample"], default="real")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tag = "" if args.data == "real" else "_sample"

    stocks, bench, desc = dt.load(args.data, "main")
    print(f"Data: {desc}, {stocks.shape[1]} stocks, {len(stocks)} days, "
          f"{stocks.index[0].date()} to {stocks.index[-1].date()}")

    q, series = run(stocks, bench)
    summ, ver = summarize(q, series), verdict(q)
    q.to_csv(os.path.join(OUT, f"quarters{tag}.csv"), index=False)
    summ.to_csv(os.path.join(OUT, f"summary{tag}.csv"), index=False)
    ver.to_csv(os.path.join(OUT, f"verdict{tag}.csv"), index=False)

    # robustness: start month, cap level, held out tickers
    rob = []
    for label, kw, uni in [("start month +1", {"offset_months": 1}, "main"),
                           ("start month +2", {"offset_months": 2}, "main"),
                           ("cap 20%", {"rules": {"long only": 1.0, "capped": 0.20}}, "main"),
                           ("cap 35%", {"rules": {"long only": 1.0, "capped": 0.35}}, "main"),
                           ("held out tickers", {}, "heldout")]:
        s2, b2, _ = (stocks, bench, None) if uni == "main" else dt.load(args.data, "heldout")
        q2, _ = run(s2, b2, **kw)
        v2 = verdict(q2, kw.get("rules", RULES))
        v2.insert(0, "check", label)
        rob.append(v2)
    rob = pd.concat(rob)
    rob.to_csv(os.path.join(OUT, f"robustness{tag}.csv"), index=False)

    pd.set_option("display.width", 160)
    print("\nHypothesis check (max Sharpe, Sharpe gap = in sample minus realized, per quarter):")
    print(ver.round(3).to_string(index=False))
    print("\nRobustness:")
    print(rob.round(3).to_string(index=False))
    cols = ["strategy", "median_gap", "sharpe_gross", "sharpe_net", "ann_return_net", "ann_vol", "avg_turnover"]
    print("\nSummary:")
    print(summ[cols].round(3).to_string(index=False))

    if not args.no_figures:
        import figures
        figures.make_all(stocks, q, series, tag)
        print(f"\nFigures written to {FIGS}")


if __name__ == "__main__":
    main()
