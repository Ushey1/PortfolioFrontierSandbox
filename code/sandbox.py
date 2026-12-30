"""Frontier sandbox: an interactive teaching tool (desktop window, matplotlib widgets).

Run from the project root:
    python code/sandbox.py                 # real data in data/prices.csv
    python code/sandbox.py --data sample   # seeded synthetic market, no download needed
    python code/sandbox.py --data sample --save sandbox.png --scenario 2 --reveal
        (no window: renders one state to a PNG, used for testing and slides)

What the learner can do:
    weight sliders       build your own portfolio; its point moves on the chart
    lookback buttons     60, 120 or 252 trading days of history for the estimates
    estimation date      the last day of history used (the frontier is drawn as of that day)
    click the chart      pick any frontier point and see the weights behind it
    Reveal next quarter  show where every marked portfolio actually landed over the next 63 days
    Scenario 1, 2, 3     saved starting points for the classroom activity
    Reset                back to equal weights, 252 days, the default date
"""
import argparse
import os
import sys

import numpy as np

import data as dt
import frontier as fr

RULES = (("long only", 1.0, "#257de0"), ("capped 25%", 0.25, "#f47230"))
USER = "#1f1f1f"
HOLD_DAYS = 63
SCENARIOS = {
    # name: (lookback, estimation end date, user weights or None for equal)
    1: ("Long window, calm market", 252, "2019-12-31", None),
    2: ("Same day, short window", 60, "2019-12-31", None),
    3: ("Into a crash", 120, "2020-02-14", None),
}
DEFAULT = (252, "2019-12-31")


class Sandbox:
    """Holds the data, the current settings, and every artist on the figure."""

    def __init__(self, returns, interactive=True):
        """Build the figure, the widgets and the first frontiers from daily returns."""
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button, RadioButtons, Slider

        self.R = returns
        self.names = list(returns.columns)
        self.n = len(self.names)
        self.dates = returns.index
        self.L = DEFAULT[0]
        self.end_pos = self._pos(DEFAULT[1])
        self.user_w = np.full(self.n, 1.0 / self.n)
        self.revealed = False
        self.picked = None
        self._quiet = False
        self.scenario = None

        self.fig = plt.figure(figsize=(14, 8.2))
        self.fig.canvas.manager.set_window_title("Frontier sandbox") if interactive else None
        self.ax = self.fig.add_axes([0.06, 0.32, 0.50, 0.60])
        self.txt_ax = self.fig.add_axes([0.04, 0.01, 0.54, 0.23])
        self.txt_ax.axis("off")
        self.txt = self.txt_ax.text(0, 1, "", va="top", ha="left", family="monospace", fontsize=8)

        # weight sliders, one per stock
        self.sliders = []
        top, step = 0.90, min(0.045, 0.52 / self.n)
        self.fig.text(0.62, 0.935, "Your portfolio (raw units; weights = units / total)", fontsize=9)
        for i, name in enumerate(self.names):
            a = self.fig.add_axes([0.66, top - i * step, 0.22, step * 0.6])
            s = Slider(a, name, 0, 100, valinit=50, valstep=1, color="#9e9e9e", initcolor="none")
            s.on_changed(self._on_weights)
            self.sliders.append(s)

        # lookback radio, date slider, buttons
        y0 = top - self.n * step - 0.03
        self.fig.text(0.62, y0, "Lookback (trading days)", fontsize=9)
        ra = self.fig.add_axes([0.62, y0 - 0.12, 0.10, 0.11])
        self.radio = RadioButtons(ra, ("60", "120", "252"), active=2)
        self.radio.on_clicked(self._on_lookback)
        da = self.fig.add_axes([0.70, 0.11, 0.18, 0.025])
        self.date_slider = Slider(da, "estimation end date",  max(252, 60), len(self.dates) - HOLD_DAYS - 1,
                                  valinit=self.end_pos, valstep=1, color="#9e9e9e", initcolor="none")
        self.date_slider.valtext.set_text(str(self.dates[self.end_pos].date()))
        self.date_slider.on_changed(self._on_date)

        def button(rect, label, cb):
            """Make one button at rect wired to callback cb."""
            b = Button(self.fig.add_axes(rect), label, color="#f2f2f2", hovercolor="#e0e0e0")
            b.on_clicked(cb)
            return b

        self.buttons = [
            button([0.75, y0 - 0.05, 0.13, 0.04], "Reveal next quarter", self._on_reveal),
            button([0.75, y0 - 0.10, 0.13, 0.04], "Reset", self._on_reset),
            button([0.62, 0.03, 0.08, 0.04], "Scenario 1", lambda e: self.load_scenario(1)),
            button([0.71, 0.03, 0.08, 0.04], "Scenario 2", lambda e: self.load_scenario(2)),
            button([0.80, 0.03, 0.08, 0.04], "Scenario 3", lambda e: self.load_scenario(3)),
        ]
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.recompute()

    # ---------- state ----------
    def _pos(self, date):
        """Row index of the last trading day on or before date (leaving room for a next quarter)."""
        return int(min(self.dates.searchsorted(np.datetime64(date), side="right") - 1,
                       len(self.dates) - HOLD_DAYS - 1))

    def recompute(self):
        """Estimate mu and cov on the window, rebuild both frontiers, then redraw."""
        est = self.R.iloc[self.end_pos - self.L + 1:self.end_pos + 1]
        nxt = self.R.iloc[self.end_pos + 1:self.end_pos + 1 + HOLD_DAYS]
        self.est_span = (est.index[0].date(), est.index[-1].date())
        self.nxt_span = (nxt.index[0].date(), nxt.index[-1].date())
        self.mu, self.cov = fr.annualize(est)
        self.mu2, self.cov2 = fr.annualize(nxt)
        self.front = {}
        for label, cap, color in RULES:
            f = fr.frontier(self.mu, self.cov, cap, 30)
            self.front[label] = dict(f, color=color, cap=cap,
                                     mv=fr.min_variance(self.cov, cap),
                                     ms=fr.max_sharpe(self.mu, self.cov, cap))
        self.picked = None
        self.redraw()

    # ---------- drawing ----------
    def redraw(self):
        """Draw the stocks, both frontiers, the marked portfolios and (after Reveal) the next quarter."""
        ax = self.ax
        ax.clear()
        ax.grid(True, color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        vols = np.sqrt(np.diag(self.cov)) * 100
        ax.scatter(vols, self.mu * 100, s=16, color="#c4c4c4", zorder=2)
        for name, v, m in zip(self.names, vols, self.mu * 100):
            ax.annotate(name, (v, m), xytext=(3, 2), textcoords="offset points", fontsize=7, color="#9e9e9e")
        for label, f in self.front.items():
            c = f["color"]
            ax.plot(f["vol"] * 100, f["ret"] * 100, color=c, lw=2, label=f"{label} frontier", zorder=3)
            for key, marker in (("mv", "D"), ("ms", "o")):
                r, v, _ = fr.port_stats(f[key], self.mu, self.cov)
                ax.scatter(v * 100, r * 100, s=70, marker=marker, color=c, edgecolor="white", lw=1.5, zorder=5)
                if self.revealed:
                    r2, v2, _ = fr.port_stats(f[key], self.mu2, self.cov2)
                    ax.scatter(v2 * 100, r2 * 100, s=70, marker=marker, facecolor="white", edgecolor=c,
                               lw=2, zorder=5)
                    ax.annotate("", xy=(v2 * 100, r2 * 100), xytext=(v * 100, r * 100), zorder=4,
                                arrowprops=dict(arrowstyle="->", color=c, lw=1, ls=(0, (3, 2))))
        r, v, _ = fr.port_stats(self.user_w, self.mu, self.cov)
        ax.scatter(v * 100, r * 100, s=150, marker="*", color=USER, edgecolor="white", lw=1, zorder=6,
                   label="your portfolio")
        if self.revealed:
            r2, v2, _ = fr.port_stats(self.user_w, self.mu2, self.cov2)
            ax.scatter(v2 * 100, r2 * 100, s=150, marker="*", facecolor="white", edgecolor=USER, lw=1.5, zorder=6)
            ax.annotate("", xy=(v2 * 100, r2 * 100), xytext=(v * 100, r * 100), zorder=4,
                        arrowprops=dict(arrowstyle="->", color=USER, lw=1, ls=(0, (3, 2))))
        if self.picked is not None:
            label, k = self.picked
            f = self.front[label]
            ax.scatter(f["vol"][k] * 100, f["ret"][k] * 100, s=160, facecolor="none", edgecolor=USER,
                       lw=1.5, zorder=7)
        ax.scatter([], [], marker="D", color="#6b6b6b", label="min variance")
        ax.scatter([], [], marker="o", color="#6b6b6b", label="max Sharpe")
        if self.revealed:
            ax.scatter([], [], marker="o", facecolor="white", edgecolor="#6b6b6b", lw=2,
                       label="same weights, next quarter")
        ax.axhline(0, color="#bdbdbd", lw=0.8)
        ax.set_xlabel("annualized volatility (%)")
        ax.set_ylabel("annualized return (%)")
        state = "REVEALED: next quarter shown" if self.revealed else "predict first, then press Reveal"
        if self.scenario:
            ax.text(0, 1.06, self.scenario, transform=ax.transAxes, fontsize=11, weight="bold")
        ax.set_title(f"Estimated on {self.L} days, {self.est_span[0]} to {self.est_span[1]}   ({state})",
                     loc="left", fontsize=10)
        ax.legend(frameon=False, fontsize=8, loc="best")
        self.txt.set_text(self.panel_text())
        self.fig.canvas.draw_idle()

    def panel_text(self):
        """The calculation panel: every number on the chart, traceable."""
        def wline(w):
            """Weights formatted five stocks per line."""
            parts = [f"{n} {x * 100:4.1f}%" for n, x in zip(self.names, w)]
            return ["   " + "  ".join(parts[i:i + 5]) for i in range(0, len(parts), 5)]

        def row(name, w):
            """One panel row: in sample stats and, after Reveal, next quarter stats."""
            r, v, s = fr.port_stats(w, self.mu, self.cov)
            line = f"{name:<24}{r * 100:7.1f}% {v * 100:6.1f}% {s:6.2f}"
            if self.revealed:
                r2, v2, s2 = fr.port_stats(w, self.mu2, self.cov2)
                line += f"  | {r2 * 100:7.1f}% {v2 * 100:6.1f}% {s2:6.2f}"
            return line

        head = f"{'':<24} return    vol Sharpe"
        if self.revealed:
            head += f"  | next qtr ({self.nxt_span[0]} to {self.nxt_span[1]})"
        lines = ["return = w . mu, volatility = sqrt(w' S w), Sharpe = return / volatility (rf = 0), annualized",
                 "", head, row("your portfolio", self.user_w)] + wline(self.user_w)
        for label, f in self.front.items():
            lines.append(row(f"max Sharpe, {label}", f["ms"]))
            lines.append(row(f"min variance, {label}", f["mv"]))
        if self.picked is not None:
            label, k = self.picked
            w = self.front[label]["weights"][k]
            lines += ["", row(f"clicked: {label}", w)] + wline(w)
        else:
            lines += ["", "Click any point on a frontier to see its weights."]
        return "\n".join(lines)

    # ---------- callbacks ----------
    def _on_weights(self, _):
        """Weight slider moved: rescale units to weights and redraw."""
        if self._quiet:
            return
        units = np.array([s.val for s in self.sliders], dtype=float)
        self.user_w = units / units.sum() if units.sum() > 0 else np.full(self.n, 1.0 / self.n)
        self.revealed = False
        self.scenario = None
        self.redraw()

    def _on_lookback(self, label):
        """Lookback button clicked: change the window and recompute."""
        if self._quiet:
            return
        self.L = int(label)
        self.revealed = False
        self.recompute()

    def _on_date(self, val):
        """Date slider moved: change the estimation end date and recompute."""
        if self._quiet:
            return
        self.end_pos = int(val)
        self.date_slider.valtext.set_text(str(self.dates[self.end_pos].date()))
        self.revealed = False
        self.recompute()

    def _on_reveal(self, _=None):
        """Reveal button: show the same weights over the next 63 trading days."""
        self.revealed = True
        self.redraw()

    def _on_click(self, event):
        """Chart clicked: select the nearest frontier point within 25 pixels."""
        if event.inaxes is not self.ax:
            return
        best, bestd = None, np.inf
        for label, f in self.front.items():
            pts = self.ax.transData.transform(np.c_[f["vol"] * 100, f["ret"] * 100])
            d = np.hypot(pts[:, 0] - event.x, pts[:, 1] - event.y)
            k = int(np.argmin(d))
            if d[k] < bestd:
                best, bestd = (label, k), d[k]
        if bestd < 25:  # pixels
            self.picked = best
            self.redraw()

    def _set_controls(self, L, date, w=None):
        """Set lookback, date and weights without firing callbacks, then recompute."""
        self._quiet = True
        self.radio.set_active(("60", "120", "252").index(str(L)))
        self.end_pos = self._pos(date)
        self.date_slider.set_val(self.end_pos)
        self.date_slider.valtext.set_text(str(self.dates[self.end_pos].date()))
        w = np.full(self.n, 1.0 / self.n) if w is None else np.asarray(w)
        for s, x in zip(self.sliders, w / w.max() * 50):
            s.set_val(round(float(x)))
        self._quiet = False
        self.scenario = None
        self.L = L
        self.user_w = w / w.sum()
        self.revealed = False
        self.recompute()

    def _on_reset(self, _=None):
        """Reset button: equal weights, 252 days, the default date."""
        self._set_controls(*DEFAULT)

    def load_scenario(self, k):
        """Load one of the saved classroom scenarios."""
        name, L, date, w = SCENARIOS[k]
        self._set_controls(L, date, w)
        self.scenario = f"Scenario {k}: {name}"
        self.redraw()

    def pick(self, label, k):
        """Select frontier point k of rule label, as a click would."""
        self.picked = (label, k)
        self.redraw()


def main():
    """Open the sandbox window, or render one state to a PNG with --save."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", choices=["real", "sample"], default="real")
    ap.add_argument("--save", help="render to this PNG instead of opening a window")
    ap.add_argument("--scenario", type=int, choices=[1, 2, 3])
    ap.add_argument("--reveal", action="store_true")
    ap.add_argument("--pick", type=int, help="with --save: show the weights of frontier point k (long only)")
    args = ap.parse_args()

    import matplotlib
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stocks, _, desc = dt.load(args.data, "main")
    print(f"Frontier sandbox on {desc}: {', '.join(stocks.columns)}")
    sb = Sandbox(stocks, interactive=not args.save)
    if args.scenario:
        sb.load_scenario(args.scenario)
    if args.pick is not None:
        sb.pick("long only", args.pick)
    if args.reveal:
        sb._on_reveal()
    if args.save:
        sb.fig.savefig(args.save, dpi=110)
        print("saved", args.save)
        print(sb.panel_text())
    else:
        plt.show()


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
