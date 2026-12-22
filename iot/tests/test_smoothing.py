"""Checks for the narrower marginal tax rate smoothing."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from examples.paper_figures import NARROW, _elections, gap_table, refit
from iot.inverse_optimal_tax import (
    IOT,
    bandwidth,
    bin_mtrs,
    local_linear_mtr,
)
from iot.iot_user import iot_comparison


def kinked(z):
    """Credit phase-in, phase-out and a higher rate on top earnings."""
    return np.select(
        [z < 10_000, z < 30_000, z < 300_000], [-0.1, 0.35, 0.25], 0.4
    )


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    z = rng.lognormal(10.5, 1.0, 40_000)
    return pd.DataFrame(
        {"e00200": z, "s006": rng.uniform(1, 3, len(z)), "mtr": kinked(z)}
    )


def test_bin_mtrs(data):
    extra = pd.DataFrame(
        {"e00200": [0, 0, 500], "s006": [50, 50, 0], "mtr": [0.9, 0.9, 0.9]}
    )
    means = bin_mtrs(data, bins=2_500)
    # Zero earners and zero-weight records do not enter any bin.
    pd.testing.assert_frame_equal(
        means, bin_mtrs(pd.concat([data, extra]), bins=2_500)
    )
    assert means.n.sum() == len(data)
    assert means.weight.sum() == pytest.approx(data.s006.sum())
    assert means.mtr[1] == pytest.approx(-0.1)
    assert means.se[1] == pytest.approx(0, abs=1e-12)
    # Dollar edges give the same bins as the equivalent width.
    edges = np.arange(0, data.e00200.max() + 2_500, 2_500)
    pd.testing.assert_frame_equal(means, bin_mtrs(data, bins=edges))
    # A record with twice the weight counts as two records.
    doubled = data.assign(s006=np.where(data.index < 5, 2, 1) * data.s006)
    repeated = pd.concat([data, data.iloc[:5]])
    np.testing.assert_allclose(
        bin_mtrs(doubled, bins=2_500).mtr, bin_mtrs(repeated, bins=2_500).mtr
    )


def test_bandwidth():
    z = np.linspace(0, 2_000_000, 2_001)
    np.testing.assert_array_equal(bandwidth(z, [5_000]), 5_000)
    h = bandwidth(z, NARROW["kreg_bw"])
    assert h[0] == pytest.approx(2_500, rel=1e-6)
    assert np.all(np.diff(h) > 0) and h[-1] < 120_000
    assert bandwidth(100_000, NARROW["kreg_bw"]) == pytest.approx(
        15_000, rel=0.1
    )
    assert h[-1] == pytest.approx(120_000, rel=0.05)


def test_local_linear_mtr(data):
    grid = np.linspace(100, 1_000_000, 10_000)
    fit = local_linear_mtr(data, grid, NARROW["kreg_bw"])
    at = lambda z: np.interp(z, grid, fit)
    # The trough, the rise and the plateau beyond the credit all survive.
    assert at(4_000) == pytest.approx(-0.1, abs=0.02)
    assert at(20_000) == pytest.approx(0.35, abs=0.02)
    assert at(100_000) == pytest.approx(0.25, abs=0.02)
    assert at(900_000) == pytest.approx(0.4, abs=0.03)
    # The $120,000 bandwidth erases the credit range.
    wide = local_linear_mtr(data, grid, 120_000)
    assert np.interp(4_000, grid, wide) > 0.15
    # Zero earners leave the fit unchanged.
    zeros = pd.DataFrame({"e00200": 0.0, "s006": 1e3, "mtr": [0.9] * 100})
    np.testing.assert_allclose(
        fit,
        local_linear_mtr(pd.concat([data, zeros]), grid, NARROW["kreg_bw"]),
    )
    # A local-linear fit reproduces a linear schedule at any bandwidth.
    linear = data.assign(mtr=0.1 + 2e-7 * data.e00200)
    for bins in (500, 1_000):
        np.testing.assert_allclose(
            local_linear_mtr(linear, grid, NARROW["kreg_bw"], bins=bins),
            0.1 + 2e-7 * grid,
            atol=1e-6,
        )


def test_refit(data):
    base = IOT(data.copy())
    comparison = iot_comparison(labels=["A"])
    comparison.iot = [base]
    narrow = refit(base, comparison, **NARROW)
    direct = IOT(data.copy(), **NARROW)
    # Only the rate schedule and weights change, and they match a new fit.
    np.testing.assert_array_equal(narrow.f, base.f)
    np.testing.assert_allclose(narrow.mtr, direct.mtr)
    np.testing.assert_allclose(narrow.g_z, direct.g_z)
    assert np.trapz(narrow.g_z * narrow.f, narrow.z) == pytest.approx(1)
    assert np.interp(4_000, base.z, base.mtr) > 0.15
    assert np.interp(4_000, narrow.z, narrow.mtr) == pytest.approx(
        -0.1, abs=0.02
    )


def test_gap_table():
    labels = ["Obama 2015", "Romney 2012", "Trump 2024", "Harris 2024"]
    assert _elections(labels) == {"2012": [0, 1], "2024": [3, 2]}
    z = np.linspace(0, 100, 101)
    ref = SimpleNamespace(z=z, F=z / 100, f=np.full(101, 0.01))
    fit = lambda mtr, g: SimpleNamespace(mtr=mtr + 0 * z, g_z=g + 0 * z)
    flat = [fit(0.3, 1), fit(0.2, 1), fit(0.2, 1), fit(0.3, 1)]
    tilt = [fit(0.3, 1), fit(0.2, 1), fit(0.2, 1), fit(0.3, 1 + z / 100)]
    table = gap_table(tilt, flat, labels, ref)
    assert table.loc[("2012", "Narrow"), "rate gap P25"] == pytest.approx(0.1)
    assert table.loc[("2024", "$120,000"), "weight gap max"] == pytest.approx(
        0
    )
    row = table.loc[("2024", "Narrow")]
    assert row["weight gap P25"] == pytest.approx(0.25)
    assert row["weight gap max"] == pytest.approx(0.5)
    assert row["weight gap mean"] == pytest.approx(0.25)


def test_local_quadratic(data):
    grid = np.linspace(100, 1_000_000, 10_000)
    # A local-quadratic fit reproduces a quadratic schedule.
    curve = lambda z: 0.1 + 4e-7 * z - 2e-13 * z**2
    quadratic = data.assign(mtr=curve(data.e00200))
    np.testing.assert_allclose(
        local_linear_mtr(quadratic, grid, NARROW["kreg_bw"], degree=2),
        curve(grid),
        atol=1e-6,
    )
    # It flattens the trough of the credit phase-in less than the
    # local-linear fit at the same bandwidth.
    low = np.linspace(100, 60_000, 600)
    dip = data.assign(
        mtr=0.3 - 0.25 * np.exp(-0.5 * ((data.e00200 - 8_000) / 3_000) ** 2)
    )
    miss = [
        np.interp(8_000, low, local_linear_mtr(dip, low, 2_000, degree=d))
        - 0.05
        for d in (1, 2)
    ]
    assert 0 < miss[1] < 0.5 * miss[0]
    with pytest.raises(ValueError):
        local_linear_mtr(data, low, 2_000, degree=3)
    # The option reaches the class, and the defaults are unchanged.
    fit = IOT(data.copy(), **dict(NARROW, mtr_smoother="local_quadratic"))
    np.testing.assert_allclose(
        fit.mtr, local_linear_mtr(data, fit.z, NARROW["kreg_bw"], degree=2)
    )
    np.testing.assert_allclose(
        fit.mtr_prime, np.gradient(fit.mtr, fit.z, edge_order=2)
    )
