"""Report figures for the walk forward study (called by study.py)."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import frontier as fr  # noqa: E402

FIGS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "report", "figures")
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
RULE_COLOR = {"long only": BLUE, "capped": ORANGE}


def _style(ax):
    """Shared light axis style for the report figures."""
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def fig_frontier_example(stocks, when="2022-01-01", L=252, path=None):
    """Both in sample frontiers at one rebalance date, with max Sharpe and the realized next quarter."""
    idx = stocks.index
    pos = idx.searchsorted(np.datetime64(when))
    est, nxt = stocks.iloc[pos - L:pos], stocks.iloc[pos:pos + 63]
    mu, cov = fr.annualize(est)
    mu2, cov2 = fr.annualize(nxt)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    _style(ax)
    vols = np.sqrt(np.diag(cov))
    ax.scatter(vols * 100, mu * 100, s=14, color="#c4c4c4", zorder=2, label="single stocks (in sample)")
    for rule, cap in (("long only", 1.0), ("capped", 0.25)):
        f = fr.frontier(mu, cov, cap, 40)
        c = RULE_COLOR[rule]
        ax.plot(f["vol"] * 100, f["ret"] * 100, color=c, lw=2, label=f"{rule} frontier (in sample)", zorder=3)
        w = fr.max_sharpe(mu, cov, cap)
        r0, v0, _ = fr.port_stats(w, mu, cov)
        r1, v1, _ = fr.port_stats(w, mu2, cov2)
        ax.scatter(v0 * 100, r0 * 100, s=64, color=c, edgecolor="white", lw=2, zorder=5)
        ax.scatter(v1 * 100, r1 * 100, s=64, facecolor="white", edgecolor=c, lw=2, zorder=5)
        ax.annotate("", xy=(v1 * 100, r1 * 100), xytext=(v0 * 100, r0 * 100),
                    arrowprops=dict(arrowstyle="->", color=c, lw=1.2, ls=(0, (3, 2))), zorder=4)
    ax.scatter([], [], s=64, color=INK2, label="max Sharpe, in sample")
    ax.scatter([], [], s=64, facecolor="white", edgecolor=INK2, lw=2, label="same weights, next quarter")
    ax.axhline(0, color="#bdbdbd", lw=0.8)
    ax.set_xlabel("annualized volatility (%)")
    ax.set_ylabel("annualized return (%)")
    ax.set_title(f"Estimated on {L} days before {idx[pos].date()}, then held one quarter",
                 loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="best", labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def fig_gap(q, path):
    """Median Sharpe gap per window with interquartile whiskers, one series per rule, one panel per portfolio."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True)
    windows = sorted(q.window.unique())
    x = np.arange(len(windows))
    for ax, port in zip(axes, ("max Sharpe", "min variance")):
        _style(ax)
        for k, rule in enumerate(("long only", "capped")):
            s = q[(q.portfolio == port) & (q.rule == rule)].groupby("window").gap
            med, lo, hi = s.median(), s.quantile(.25), s.quantile(.75)
            xs = x + (k - 0.5) * 0.22
            ax.errorbar(xs, med.values, yerr=[med.values - lo.values, hi.values - med.values], fmt="o",
                        ms=8, color=RULE_COLOR[rule], mec="white", mew=1.5, elinewidth=2, capsize=0,
                        label=rule)
        ax.axhline(0, color="#9e9e9e", lw=1)
        ax.set_xticks(x, [f"{w} days" for w in windows])
        ax.set_title(port, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("estimation window")
    axes[0].set_ylabel("Sharpe gap (in sample minus realized)")
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK2)
    fig.text(0.01, 0.01, "Dot = median over 20 test quarters; whisker = 25th to 75th percentile.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def fig_growth(series, path, L=252):
    """Growth of $1 after costs for the 252 day max Sharpe portfolios and the two baselines."""
    fig, ax = plt.subplots(figsize=(7, 4))
    _style(ax)
    lines = [((L, "long only", "max Sharpe"), "max Sharpe, long only", BLUE),
             ((L, "capped", "max Sharpe"), "max Sharpe, capped", ORANGE),
             ("1/N", "equal weights (1/N)", AQUA),
             ("benchmark", "benchmark (buy and hold)", GRAY)]
    for key, label, c in lines:
        net = series[key][1]
        g = (1 + net).cumprod()
        ax.plot(g.index, g.values, color=c, lw=1.6, label=f"{label}: ${g.values[-1]:.2f}")
    ax.axhline(1, color="#9e9e9e", lw=1)
    ax.set_xlabel("date")
    ax.set_ylabel("growth of $1, after 10 bps costs")
    ax.set_title(f"Test period, {L} day estimation window, rebalanced quarterly", loc="left",
                 fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def make_all(stocks, q, series, tag=""):
    """Write the three report figures."""
    os.makedirs(FIGS, exist_ok=True)
    fig_frontier_example(stocks, path=os.path.join(FIGS, f"fig1_frontier_example{tag}.png"))
    fig_gap(q, os.path.join(FIGS, f"fig2_sharpe_gap{tag}.png"))
    fig_growth(series, os.path.join(FIGS, f"fig3_growth{tag}.png"))
