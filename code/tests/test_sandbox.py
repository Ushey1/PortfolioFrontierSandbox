"""Smoke test: build the sandbox off screen and drive every control once."""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib.backend_bases import MouseEvent  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import data as dt  # noqa: E402
from sandbox import Sandbox  # noqa: E402


def test_every_control():
    stocks, _, _ = dt.load("sample")
    sb = Sandbox(stocks, interactive=False)
    sb.sliders[0].set_val(100)                        # weight slider moves your portfolio
    assert abs(sb.user_w.sum() - 1) < 1e-12 and sb.user_w[0] > sb.user_w[1]
    sb.radio.set_active(0)                            # lookback 60
    assert sb.L == 60
    sb.date_slider.set_val(sb.end_pos + 63)           # move the estimation date
    sb._on_reveal()
    assert sb.revealed and "next qtr" in sb.panel_text()
    f = sb.front["long only"]                         # click on a frontier point
    sb.fig.canvas.draw()
    x, y = sb.ax.transData.transform((f["vol"][5] * 100, f["ret"][5] * 100))
    sb._on_click(MouseEvent("button_press_event", sb.fig.canvas, x, y))
    assert sb.picked is not None and "clicked" in sb.panel_text()
    for k in (1, 2, 3):                               # saved scenarios
        sb.load_scenario(k)
        assert not sb.revealed and sb.scenario.startswith(f"Scenario {k}")
    sb._on_reset()
    assert sb.L == 252 and np.allclose(sb.user_w, 1 / sb.n)


if __name__ == "__main__":
    test_every_control()
    print("PASS test_every_control")
