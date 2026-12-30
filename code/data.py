"""Load the price files (or the synthetic sample) and turn them into daily returns."""
import os

import pandas as pd

import synthetic

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
BENCH = "SPY"


def _read(name):
    """Read one price CSV from data/, sorted by date, dropping rows with any missing price."""
    path = os.path.join(DATA, name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run: python code/download_data.py "
                                "(or use --data sample)")
    return pd.read_csv(path, index_col=0, parse_dates=True).sort_index().dropna()


def load(source="real", universe="main"):
    """Return (stock_returns, benchmark_returns, description).

    source:   'real' reads data/prices.csv (+ prices_heldout.csv); 'sample' uses the seeded generator.
    universe: 'main' is the 10 proposal stocks; 'heldout' is the 8 held out tickers.
    """
    if source == "sample":
        if universe == "main":
            px = synthetic.sample_prices(n=10, seed=7, sample_seed=11)
        else:
            px = synthetic.sample_prices(n=8, seed=8, sample_seed=12)
        r = px.pct_change().dropna()
        return r.drop(columns="MKT"), r["MKT"], f"synthetic sample ({universe})"
    main = _read("prices.csv")
    bench = main[BENCH].pct_change().dropna()
    if universe == "main":
        stocks = main.drop(columns=BENCH)
    else:
        stocks = _read("prices_heldout.csv")
    r = stocks.pct_change().dropna()
    idx = r.index.intersection(bench.index)
    return r.loc[idx], bench.loc[idx], f"Yahoo Finance ({universe})"
