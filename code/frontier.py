"""Frontier engine for the sandbox: written by hand on top of scipy.optimize.

Two constraint rules are supported everywhere through one argument, cap:
    cap = 1.0   long only (each weight between 0 and 1)
    cap = 0.25  capped (each weight between 0 and 0.25)
    cap = None  unconstrained (shorting allowed), used only for the closed form check

All inputs are annualized: mu is a vector of expected returns, cov a covariance matrix.
"""
import numpy as np
from scipy.optimize import minimize

TRADING_DAYS = 252


def annualize(daily_returns):
    """Return (mu, cov) annualized from a DataFrame or array of daily simple returns."""
    r = np.asarray(daily_returns, dtype=float)
    return r.mean(axis=0) * TRADING_DAYS, np.cov(r, rowvar=False) * TRADING_DAYS


def port_stats(w, mu, cov, rf=0.0):
    """Annualized (return, volatility, Sharpe) of weights w."""
    w = np.asarray(w, dtype=float)
    ret = float(w @ mu)
    vol = float(np.sqrt(max(w @ cov @ w, 0.0)))
    return ret, vol, (ret - rf) / vol if vol > 0 else np.nan


def _bounds(n, cap):
    """Per asset (low, high) bounds for the cap rule; None means unconstrained."""
    if cap is None:
        return None
    if cap * n < 1 - 1e-12:
        raise ValueError(f"cap {cap} is infeasible for {n} assets (need cap >= 1/n)")
    return [(0.0, cap)] * n


def _solve(cov, constraints, n, cap, x0=None):
    """Minimize w' cov w under the given constraints and the cap rule (SLSQP)."""
    x0 = np.full(n, 1.0 / n) if x0 is None else x0
    res = minimize(lambda w: w @ cov @ w, x0, jac=lambda w: 2 * cov @ w,
                   bounds=_bounds(n, cap), constraints=constraints, method="SLSQP",
                   options={"ftol": 1e-14, "maxiter": 1000})
    w = res.x
    ok = all(abs(c["fun"](w)) < 1e-6 for c in constraints if c["type"] == "eq")
    if not (res.success or ok):
        raise RuntimeError(f"optimizer failed: {res.message}")
    if cap is not None:
        w = np.clip(w, 0.0, cap)
    return w


def min_variance(cov, cap=1.0):
    """Minimum variance weights under the cap rule."""
    n = len(cov)
    w = _solve(cov, [{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)}], n, cap)
    return w / w.sum()


def min_variance_closed_form(cov):
    """Unconstrained minimum variance weights: inv(S) 1 / (1' inv(S) 1)."""
    x = np.linalg.solve(cov, np.ones(len(cov)))
    return x / x.sum()


def max_return(mu, cap=1.0):
    """Highest return reachable under the cap rule: fill the best assets up to the cap."""
    w = np.zeros(len(mu))
    left = 1.0
    for i in np.argsort(mu)[::-1]:
        w[i] = min(cap, left)
        left -= w[i]
        if left <= 1e-12:
            break
    return float(w @ mu), w


def target_return_portfolio(mu, cov, target, cap=1.0):
    """Lowest variance weights with return equal to target under the cap rule."""
    n = len(mu)
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)},
            {"type": "eq", "fun": lambda w: w @ mu - target, "jac": lambda w: mu}]
    return _solve(cov, cons, n, cap)


def max_sharpe(mu, cov, cap=1.0, rf=0.0):
    """Tangency (max Sharpe) weights under the cap rule.

    Step 1: scan a coarse frontier and take its best Sharpe point (a safe start).
    Step 2: maximize Sharpe directly from that start with SLSQP. Where the Sharpe ratio is
    positive it is quasi-concave on the feasible set, so the local optimum is the global one.
    Falls back to minimum variance if no asset has an expected return above rf.
    """
    n = len(mu)
    mu = np.asarray(mu, dtype=float)
    ex = mu - rf
    if cap is None:
        x = np.linalg.solve(cov, ex)
        return x / x.sum()
    if ex.max() <= 0:
        return min_variance(cov, cap)
    f = frontier(mu, cov, cap, n_points=25)
    x0 = f["weights"][np.argmax((f["ret"] - rf) / f["vol"])]

    def neg_sharpe(w):
        """Negative Sharpe of w (minimized by SLSQP)."""
        v = np.sqrt(w @ cov @ w)
        return -(w @ ex) / v

    def grad(w):
        """Gradient of neg_sharpe with respect to w."""
        v2 = w @ cov @ w
        v = np.sqrt(v2)
        return -(ex * v - (w @ ex) * (cov @ w) / v) / v2

    res = minimize(neg_sharpe, x0, jac=grad, bounds=_bounds(n, cap), method="SLSQP",
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)}],
                   options={"ftol": 1e-13, "maxiter": 1000})
    w = np.clip(res.x, 0, cap)
    w = w / w.sum()
    # keep whichever is better, in case SLSQP stopped early
    return w if neg_sharpe(w) <= neg_sharpe(x0) else x0


def frontier(mu, cov, cap=1.0, n_points=40):
    """Efficient frontier under the cap rule.

    Returns a dict with arrays ret, vol and weights (n_points x n_assets), from the
    minimum variance portfolio up to the highest reachable return.
    """
    w_mv = min_variance(cov, cap)
    r_lo = float(w_mv @ mu)
    r_hi, w_hi = (max_return(mu, cap) if cap is not None else (float(np.max(mu)) * 1.5, None))
    targets = np.linspace(r_lo, r_hi, n_points)
    ws, x0 = [], w_mv
    for k, t in enumerate(targets):
        if k == 0:
            w = w_mv
        elif cap is not None and k == n_points - 1:
            w = w_hi
        else:
            w = target_return_portfolio(mu, cov, t, cap)
        ws.append(w)
    ws = np.array(ws)
    rets = ws @ mu
    vols = np.sqrt(np.einsum("ij,jk,ik->i", ws, cov, ws))
    return {"ret": rets, "vol": vols, "weights": ws}


def analytic_frontier_vol(mu, cov, targets):
    """Unconstrained frontier volatility at each target return (Merton's closed form)."""
    inv = np.linalg.inv(cov)
    one = np.ones(len(mu))
    a, b, c = one @ inv @ one, one @ inv @ mu, mu @ inv @ mu
    d = a * c - b * b
    t = np.asarray(targets)
    return np.sqrt((a * t * t - 2 * b * t + c) / d)
