"""Checks for utility-based weights and the elasticities they require."""

import numpy as np
import pandas as pd
import pytest

from examples.paper_figures import MIN_RATE, belief_table, implied_eti
from iot.inverse_optimal_tax import IOT, find_eti, utility_weights
from iot.iot_user import iot_comparison


@pytest.fixture(scope="module")
def fit():
    """Log-normal earnings, a smooth progressive schedule, c = 0.7 z."""
    rng = np.random.default_rng(0)
    z = np.exp(rng.normal(10.8, 0.85, 20_000))
    data = pd.DataFrame(
        {
            "e00200": z,
            "s006": 1.0,
            "mtr": 1 - 3.5 * 0.85 * z**-0.15,
            "aftertax_income": 0.7 * z,
        }
    )
    return IOT(data, eti=0.25, dist_type="log_normal", mtr_smoother="HSV")


def test_find_eti_tail(fit):
    raw = fit.g_z * fit.weight_integrals["g_z"]
    distortion = fit.eti * fit.z * fit.f * fit.mtr / (1 - fit.mtr)
    # With the mass beyond the grid, a platform's own weights return the
    # elasticity behind them at every earnings level, the top included.
    # (Near the bottom of the grid the ratio is 0/0 and quadrature
    # error dominates.)
    own = find_eti(fit, raw, boundary="inf", tail=distortion[-1])
    body = fit.z >= 2_000
    np.testing.assert_allclose(own[body], 0.25, atol=1e-3)
    assert own[-1] == pytest.approx(0.25, abs=1e-9)
    # Without it the answer falls to zero at the top of the grid.
    dropped = find_eti(fit, raw, boundary="inf")
    assert dropped[-1] == 0 and dropped[-2000] < 0.2
    # Equal weights require an elasticity of exactly zero.
    equal = find_eti(fit, np.ones_like(fit.z), boundary="inf")
    np.testing.assert_array_equal(equal, 0)
    # The other boundary condition is unchanged by the new argument.
    np.testing.assert_array_equal(
        find_eti(fit, raw), find_eti(fit, raw, tail=0.5)
    )


def test_utility_weights(fit):
    g, tail = utility_weights(fit)
    # Above the consumption floor the weights fall with earnings. They
    # average one over the whole density: the integral of 1 - g over the
    # grid and beyond it cancels the mass below the grid.
    assert np.all(np.diff(g[fit.z > 15_000]) < 0)
    assert g[0] > 1 > g[-1] > 0
    total = np.trapz((1 - g) * fit.f, fit.z) + tail
    assert total == pytest.approx(-fit.F[0] * (1 - g[0]), abs=1e-4)
    # Log utility: half the consumption, twice the weight. Earnings are
    # proportional to consumption here.
    at = lambda z: np.interp(z, fit.z, g)
    assert at(40_000) / at(80_000) == pytest.approx(2, rel=0.02)
    assert at(20_000) / at(80_000) == pytest.approx(4, rel=0.04)
    # Curvature of zero is equal weights with nothing beyond the grid.
    flat, flat_tail = utility_weights(fit, gamma=0)
    np.testing.assert_array_equal(flat, 1)
    assert flat_tail == 0
    # More curvature tilts the weights further toward low earners.
    assert utility_weights(fit, gamma=2)[0][0] > g[0]
    # A floor caps marginal utility at the bottom, which lowers the
    # weights there and raises them everywhere above the floor.
    floored = utility_weights(fit, floor=20_000)[0]
    assert floored[0] < g[0] and floored[-1] > g[-1]
    low = fit.z < 20_000 / 0.7 - 6_000  # clear of the smoothing window
    assert np.ptp(floored[low]) < 0.02 * floored[0]
    # Other data can be passed in place of the data behind the fit.
    # Scaling consumption and the floor together leaves log-utility
    # weights unchanged.
    richer = fit.data_original.assign(aftertax_income=lambda d: 7 * d.e00200)
    np.testing.assert_allclose(
        utility_weights(fit, data=richer, floor=50_000)[0], g
    )


def test_implied_eti(fit):
    eti = implied_eti(fit)
    # Redistributive weights require a positive elasticity wherever the
    # marginal rate is positive. Rates near or below zero (the bottom of
    # this schedule) are not reported.
    shown = fit.mtr >= MIN_RATE
    assert shown.mean() > 0.95 and not shown.all()
    assert np.all(eti[shown] > 0) and np.isnan(eti[~shown]).all()
    # Near the top the weights are close to zero, so the requirement
    # approaches (1 - T') / (T' a) with a the local Pareto index.
    pareto = fit.z * fit.f / (1 - fit.F)
    edge = (1 - fit.mtr) / (fit.mtr * pareto)
    assert eti[-1] == pytest.approx(edge[-1], rel=0.05)
    assert eti[-1] < edge[-1]
    # Scaling the weights down, as when they average one over a larger
    # population, raises the requirement; no scaling changes nothing.
    np.testing.assert_allclose(implied_eti(fit, scale=1.0), eti)
    assert np.all(implied_eti(fit, scale=0.9)[shown] > eti[shown])


def test_belief_table(fit):
    comparison = iot_comparison(labels=["A", "B"])
    comparison.iot = [fit, fit]
    inside = np.full_like(fit.z, 0.25)
    partly = np.where(fit.z < 500_000, 0.9, 0.3)
    table = belief_table(comparison, [(fit, inside), (fit, partly)])
    assert table.loc["A", "P50"] == pytest.approx(0.25)
    assert table.loc["A", "share of earners in range"] == pytest.approx(
        fit.F[-1] - fit.F[0], abs=1e-3
    )
    assert table.loc["A", "in range from ($)"] == fit.z[0]
    assert table.loc["B", "P90"] == pytest.approx(0.9)
    assert table.loc["B", "$1,000,000"] == pytest.approx(0.3)
    assert table.loc["B", "in range from ($)"] == pytest.approx(
        500_000, abs=20
    )
    assert table.loc["B", "share of earners in range"] == pytest.approx(
        fit.F[-1] - np.interp(500_000, fit.z, fit.F), abs=1e-3
    )
    # Above the range, and below it (equal weights require zero).
    never = belief_table(comparison, [(fit, 2 * inside), (fit, 0 * inside)])
    assert never["in range from ($)"].isna().all()
    assert (never["share of earners in range"] == 0).all()
