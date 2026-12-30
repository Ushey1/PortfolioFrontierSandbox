"""Numbers for the activity's answer key, computed the same way the sandbox computes them.

Run from the project root:  python code/answer_key.py  [--data sample]
Writes teaching/answer_key_numbers.txt.
"""
import argparse
import os

import numpy as np

import data as dt
import frontier as fr
from sandbox import HOLD_DAYS, RULES, SCENARIOS


def scenario_numbers(stocks, k):
    """In sample and next quarter stats for every marked portfolio in scenario k."""
    name, L, date, _ = SCENARIOS[k]
    idx = stocks.index
    end = int(idx.searchsorted(np.datetime64(date), side="right") - 1)
    est = stocks.iloc[end - L + 1:end + 1]
    nxt = stocks.iloc[end + 1:end + 1 + HOLD_DAYS]
    mu, cov = fr.annualize(est)
    mu2, cov2 = fr.annualize(nxt)
    lines = [f"Scenario {k}: {name}. Lookback {L} days, {est.index[0].date()} to {est.index[-1].date()}; "
             f"next quarter {nxt.index[0].date()} to {nxt.index[-1].date()}",
             f"{'portfolio':<26}{'IS ret':>8}{'IS vol':>8}{'IS Sh':>7} |{'NQ ret':>8}{'NQ vol':>8}{'NQ Sh':>7}"
             f"  top weights"]
    ports = [("equal weights", np.full(stocks.shape[1], 1 / stocks.shape[1]))]
    for label, cap, _ in RULES:
        ports += [(f"max Sharpe, {label}", fr.max_sharpe(mu, cov, cap)),
                  (f"min variance, {label}", fr.min_variance(cov, cap))]
    for pname, w in ports:
        r, v, s = fr.port_stats(w, mu, cov)
        r2, v2, s2 = fr.port_stats(w, mu2, cov2)
        top = ", ".join(f"{stocks.columns[i]} {w[i] * 100:.0f}%" for i in np.argsort(w)[::-1][:3])
        lines.append(f"{pname:<26}{r * 100:7.1f}%{v * 100:7.1f}%{s:7.2f} |{r2 * 100:7.1f}%{v2 * 100:7.1f}%"
                     f"{s2:7.2f}  {top}")
    lines.append(f"stocks held (>1%): long only max Sharpe "
                 f"{int((fr.max_sharpe(mu, cov, 1.0) > .01).sum())}, capped max Sharpe "
                 f"{int((fr.max_sharpe(mu, cov, .25) > .01).sum())}")
    return "\n".join(lines)


def main():
    """Write the answer key numbers for all three scenarios."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["real", "sample"], default="real")
    args = ap.parse_args()
    stocks, _, desc = dt.load(args.data, "main")
    text = f"Answer key numbers ({desc}). IS = in sample, NQ = next quarter, all annualized, rf = 0.\n\n"
    text += "\n\n".join(scenario_numbers(stocks, k) for k in SCENARIOS)
    print(text)
    out = os.path.join(dt.ROOT, "teaching",
                       "answer_key_numbers.txt" if args.data == "real" else "answer_key_numbers_sample.txt")
    with open(out, "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
