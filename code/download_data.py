"""Download daily adjusted closes for the frontier sandbox and save to data/.

Run once from the project root:  python code/download_data.py
Prints the row count, date range and first rows for the HW 10 proposal.
"""
import os
import yfinance as yf

MAIN = ["AAPL", "MSFT", "JPM", "XOM", "JNJ", "PG", "KO", "WMT", "CAT", "NEE", "SPY"]
HELD_OUT = ["HD", "PFE", "CVX", "BAC", "PEP", "UNH", "LMT", "DUK"]
START, END = "2015-01-01", "2026-01-01"  # end is exclusive, so data runs through 2025-12-31
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def fetch(tickers, path):
    """Download adjusted closes, drop dates with any missing ticker, save to CSV."""
    px = yf.download(tickers, start=START, end=END, auto_adjust=True, progress=False)["Close"]
    px = px.dropna()
    px.to_csv(path)
    return px


if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    main = fetch(MAIN, os.path.join(DATA, "prices.csv"))
    held = fetch(HELD_OUT, os.path.join(DATA, "prices_heldout.csv"))
    for name, df in [("prices.csv", main), ("prices_heldout.csv", held)]:
        print(f"{name}: {df.shape[0]} rows x {df.shape[1]} tickers, "
              f"{df.index[0].date()} to {df.index[-1].date()}")
    print(main.head().round(2))
