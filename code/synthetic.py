"""Seeded synthetic market with a known mean and covariance.

Used for three things: the known-case correctness check, a sample dataset so the
sandbox and the study run with no download, and the classroom activity.

The model is one market factor plus independent noise:
    r_i = a_i + beta_i * f + e_i,  f ~ N(mkt_mu, mkt_vol^2),  e_i ~ N(0, idio_i^2)
so the true covariance is beta beta' mkt_vol^2 + diag(idio^2).
"""
import numpy as np
import pandas as pd

TICKERS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH", "III", "JJJ"]
MKT_MU, MKT_VOL = 0.07, 0.18


def _draw(n, seed):
    """Seeded betas, idiosyncratic vols and expected returns for n assets."""
    rng = np.random.default_rng(seed)
    beta = rng.uniform(0.6, 1.4, n)
    idio = rng.uniform(0.15, 0.35, n)
    mu = 0.02 + 0.06 * beta + rng.normal(0, 0.02, n)
    return beta, idio, mu


def true_params(n=6, seed=7):
    """Known annualized mean vector and covariance for n assets."""
    beta, idio, mu = _draw(n, seed)
    cov = np.outer(beta, beta) * MKT_VOL**2 + np.diag(idio**2)
    return mu, cov


def simulate_returns(n_days=2520, n=6, seed=7, sample_seed=11, start="2015-01-02",
                     with_market=False):
    """Daily simple returns drawn from the known parameters, as a DataFrame.

    with_market=True adds an 'MKT' column (the factor itself), which plays SPY's role.
    """
    beta, idio, mu = _draw(n, seed)
    rng = np.random.default_rng(sample_seed)
    f = rng.normal(MKT_MU / 252, MKT_VOL / np.sqrt(252), n_days)
    e = rng.normal(0, 1, (n_days, n)) * idio / np.sqrt(252)
    alpha = mu / 252 - beta * MKT_MU / 252
    r = alpha + np.outer(f, beta) + e
    df = pd.DataFrame(r, index=pd.bdate_range(start, periods=n_days), columns=TICKERS[:n])
    if with_market:
        df["MKT"] = f
    return df


def sample_prices(n=10, seed=7, sample_seed=11):
    """Synthetic prices on the same calendar as the real data (2015-01-02 to 2025-12-31)."""
    days = len(pd.bdate_range("2015-01-02", "2025-12-31"))
    r = simulate_returns(days, n, seed, sample_seed, with_market=True)
    return 100 * (1 + r).cumprod()


if __name__ == "__main__":
    mu, cov = true_params()
    print("true mu:", np.round(mu, 4))
    print("true vol:", np.round(np.sqrt(np.diag(cov)), 4))
