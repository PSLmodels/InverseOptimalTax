"""Checks for the double-Pareto log-normal density and band weights."""

import numpy as np
import pandas as pd
import pytest
import scipy.integrate

from iot.inverse_optimal_tax import IOT, band_weights, dpln_dist, fit_dpln
from iot.iot_user import empirical_pctile, iot_comparison

PARAMS = dict(mu=10.8, sigma=0.6, alpha=2.0, beta=1.0)


def draw(n, seed=0, mu=10.8, sigma=0.6, alpha=2.0, beta=1.0):
    """Log earnings are a normal plus an exponential minus another."""
    rng = np.random.default_rng(seed)
    y = rng.normal(mu, sigma, n)
    y += rng.exponential(1 / alpha, n) - rng.exponential(1 / beta, n)
    return np.exp(y)


def test_dpln_dist():
    z = np.exp(np.linspace(np.log(1), np.log(1e9), 200_001))
    F, f, f_prime = dpln_dist(z, **PARAMS)
    # The density integrates to the distribution function, and to one.
    area = scipy.integrate.cumulative_trapezoid(f, z, initial=0)
    np.testing.assert_allclose(F - F[0], area, atol=1e-6)
    assert F[0] == pytest.approx(0, abs=1e-4)
    assert F[-1] == pytest.approx(1, abs=1e-6)
    # The analytic slope matches a numerical one where the density is
    # not negligible.
    body = (z > 1e3) & (z < 1e7)
    gap = np.abs(f_prime - np.gradient(f, z))[body]
    assert gap.max() < 1e-3 * np.abs(f_prime[body]).max()
    # Power-law tails: theta tends to beta at the bottom, -alpha on top.
    theta = 1 + z * f_prime / f
    assert theta[0] == pytest.approx(PARAMS["beta"], abs=1e-3)
    assert theta[-1] == pytest.approx(-PARAMS["alpha"], abs=1e-3)
    # A very large beta removes the lower tail: the Pareto log-normal.
    pln = IOT(
        pd.DataFrame({"e00200": draw(2_000), "s006": 1.0, "mtr": 0.3}),
        dist_type="Pln",
    )
    grid = np.array([1e4, 5e4, 2e5, 9e5])
    F_wide, f_wide, _ = dpln_dist(grid, 10.5, 0.8, 2.5, 1e6)
    x = (np.log(grid) - 10.5) / 0.8
    mills = lambda t: scipy.stats.norm.sf(t) / scipy.stats.norm.pdf(t)
    expected = 2.5 / grid * scipy.stats.norm.pdf(x) * mills(2.5 * 0.8 - x)
    np.testing.assert_allclose(f_wide, expected, rtol=1e-4)
    assert np.all(np.diff(pln.F) > 0)


def test_fit_dpln():
    z = draw(200_000)
    w = np.ones_like(z)
    mu, sigma, alpha, beta = fit_dpln(z, w)
    assert (mu, sigma) == pytest.approx((10.8, 0.6), abs=0.05)
    assert (alpha, beta) == pytest.approx((2.0, 1.0), rel=0.08)
    # An imposed tail index is returned unchanged; the rest is estimated.
    fixed = fit_dpln(z, w, alpha=2.0)
    assert fixed[2] == 2.0
    assert fixed == pytest.approx((10.8, 0.6, 2.0, 1.0), rel=0.05)
    # A record with twice the weight counts as two records.
    np.testing.assert_allclose(
        fit_dpln(z[:5_000], 1 + (np.arange(5_000) < 100), alpha=2.0),
        fit_dpln(np.r_[z[:5_000], z[:100]], np.ones(5_100), alpha=2.0),
        rtol=1e-3,
    )


def test_dpln_in_class():
    # A thin, truncated upper tail, as in top-coded survey data.
    z = np.minimum(draw(40_000, alpha=4.0), 600_000)
    data = pd.DataFrame({"e00200": z, "s006": 1.0, "mtr": 0.3})
    free = IOT(data.copy(), dist_type="dPln")
    fixed = IOT(data.copy(), dist_type="dPln", pareto_alpha=2.0)
    assert free.dist_params["alpha"] > 3
    assert fixed.dist_params["alpha"] == 2.0
    # theta_z settles at minus the imposed index.
    assert fixed.theta_z[-1] == pytest.approx(-2.0, abs=0.02)
    assert free.theta_z[-1] < -3
    # With a flat rate the top weight is 1 - eti * alpha * T' / (1 - T').
    raw = 1 - 0.25 * fixed.dist_params["alpha"] * 0.3 / 0.7
    scale = np.trapz(fixed.g_z * fixed.f, fixed.z)
    assert scale == pytest.approx(1)
    assert fixed.g_z[-1] / fixed.g_z[0] < 1
    assert fixed.g_z[-1] == pytest.approx(raw, rel=0.02)
    comparison = iot_comparison(labels=["A"], pareto_alpha=2.0)
    assert comparison.iot == []


def test_band_weights():
    z = draw(40_000, seed=1)
    rng = np.random.default_rng(2)
    rate = 0.15 + 0.25 / (1 + np.exp(-(np.log(z) - 10.5)))
    data = pd.DataFrame(
        {"e00200": z, "s006": rng.uniform(1, 3, len(z)), "mtr": rate}
    )
    fit = IOT(
        data.copy(),
        dist_type="dPln",
        pareto_alpha=2.0,
        mtr_smoother="local_quadratic",
        kreg_bw=dict(floor=2_500, slope=0.15, cap=120_000),
    )
    comparison = iot_comparison(labels=["A"])
    comparison.iot = [fit]
    pctiles = (10, 25, 50, 80, 95, 99)
    cuts = empirical_pctile(fit, pctiles)
    assert np.all(np.diff(cuts) > 0)
    # Percentiles come from the data, whatever the fitted density.
    order = np.argsort(z)
    share = np.cumsum(data.s006.to_numpy()[order]) / data.s006.sum()
    median = z[order][np.searchsorted(share, 0.5)]
    assert cuts[2] == pytest.approx(median, rel=1e-3)
    weights, mass = band_weights(fit, cuts)
    assert len(weights) == len(pctiles) + 1
    # The table reports either, band by band.
    assert np.allclose(comparison.band_table(pctiles).loc["A"], weights)
    shares = comparison.band_table(pctiles, mass=True).loc["A"]
    assert np.allclose(shares, mass)
    # The population average is exactly one.
    assert mass.sum() == pytest.approx(1)
    assert np.dot(weights, mass) == pytest.approx(1)
    # Each interior band equals the integral of the pointwise weights,
    # before they are rescaled over the truncated grid.
    raw = fit.g_z * np.trapz(
        (
            1
            + fit.theta_z * fit.eti * fit.mtr / (1 - fit.mtr)
            + fit.eti * fit.z * fit.mtr_prime / (1 - fit.mtr) ** 2
        )
        * fit.f,
        fit.z,
    )
    for k in range(1, len(cuts)):
        inside = (fit.z >= cuts[k - 1]) & (fit.z <= cuts[k])
        direct = np.trapz((raw * fit.f)[inside], fit.z[inside]) / mass[k]
        assert weights[k] == pytest.approx(direct, abs=2e-3)
    # The top band is the Saez top-rate formula, inverted.
    top = 1 - fit.eti * cuts[-1] * np.interp(
        cuts[-1], fit.z, fit.f * fit.mtr / (1 - fit.mtr)
    ) / (1 - np.interp(cuts[-1], fit.z, fit.F))
    assert weights[-1] == pytest.approx(top)
    table = comparison.band_table(pctiles)
    assert list(table.columns)[:2] == ["P0-P10", "P10-P25"]
    assert table.columns[-1] == "P99-P100"
    np.testing.assert_allclose(table.loc["A"], weights)
