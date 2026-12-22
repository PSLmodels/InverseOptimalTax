"""Checks for the earnings plots and fitted percentile reference."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from examples.paper_figures import _stack, earnings_panels
from iot.iot_user import gz_at_pctile, income_at_pctile, iot_comparison


def test_earnings_panels():
    fit = SimpleNamespace(
        data_original=pd.DataFrame(
            {"z": [-10, 0, 100, 310000], "weight": [2, 3, 1, 4]}
        ),
        z=np.array([100, 1000, 310000]),
        f=np.array([0.001, 0.0005, 0.000001]),
    )
    levels, logs = earnings_panels(fit, "z", "weight")
    # The level plot excludes the top observation only from the display.
    for fig, area in [(levels, 0.2), (logs, 1.0)]:
        bars = fig.data[0]
        assert np.dot(bars.y, bars.width) == pytest.approx(area)
    np.testing.assert_allclose(logs.data[1].x, np.log(fit.z))
    np.testing.assert_allclose(logs.data[1].y, fit.z * fit.f)


def test_percentile_markers_and_zoom():
    grid = np.array([1, 2, 3, 4, 5])
    data = pd.DataFrame({"z": grid, "g_z": grid * 2, "mtr": grid / 10})
    fit = SimpleNamespace(
        z=grid,
        F=np.array([0, 0.4, 0.6, 0.95, 1]),
        g_z=data.g_z,
        df=lambda: data,
    )
    assert income_at_pctile(fit, 50) == pytest.approx(2.5)
    assert gz_at_pctile(fit, 50) == pytest.approx(5)
    comparison = iot_comparison(labels=["A", "B"])
    comparison.iot = [fit, fit]
    ref = SimpleNamespace(z=grid, F=np.array([0, 0.5, 0.8, 0.95, 1]))
    opts = dict(pctiles=(50, 90, 99), reference=ref)
    full = comparison.plot(**opts)
    assert [a.text for a in full.layout.annotations] == ["P50", "P90", "P99"]
    panels = []
    for var in ("mtr", "g_z"):
        zoom = comparison.plot(var, upper_pctile=90, **opts)
        assert zoom.layout.xaxis.range == pytest.approx([0, 3 + 2 / 3])
        assert [s.x0 for s in zoom.layout.shapes] == pytest.approx(
            [2, 3 + 2 / 3]
        )
        assert all(trace.x[-1] == 4 for trace in zoom.data)
        panels.append(zoom)
    both = _stack(*panels, shared=True)
    assert both.layout.yaxis.domain[0] > both.layout.yaxis2.domain[1]
    assert both.layout.xaxis.range == both.layout.xaxis2.range
    assert len(both.layout.shapes) == 4
