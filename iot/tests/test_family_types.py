"""Checks for the family-type split of rates and weights."""

import numpy as np
import pandas as pd
import pytest

from examples.paper_figures import (
    FAMILY_CUTS,
    FAMILY_MIN_RECORDS,
    FAMILY_TYPES,
    NARROW,
    _band_names,
    family_bands,
    family_cells,
    family_fits,
    family_gaps,
    family_type,
)
from iot.inverse_optimal_tax import IOT
from iot.iot_user import iot_comparison

SPEC = dict(NARROW, dist_type="log_normal")


def test_family_type():
    units = pd.DataFrame(
        {
            #       single  HoH  joint joint dep  sep  teen  18yo
            "MARS": [1, 4, 2, 2, 1, 3, 1, 4],
            "DSI": [0, 0, 0, 0, 1, 0, 1, 0],
            "EIC": [0, 2, 0, 1, 0, 1, 0, 1],
            "n24": [0, 2, 0, 1, 0, 1, 0, 0],
            "nu18": [0, 2, 0, 1, 0, 1, 1, 0],
        },
        index=list("abcdefgh"),
    )
    kind = family_type(units)
    assert list(kind.index) == list(units.index)
    assert list(kind) == [
        "single",
        "single_parent",
        "couple",
        "couple_parent",
        "other",  # dependent filer
        "other",  # married filing separately
        "other",  # a minor filing as a dependent is not a parent
        "single_parent",  # an 18-year-old qualifies for the EITC only
    ]
    assert set(kind) - {"other"} == set(FAMILY_TYPES)
    assert family_type(units, "EIC")["h"] == "single_parent"
    assert family_type(units, "n24")["h"] == "single"
    assert family_type(units, "nu18")["h"] == "single"
    with pytest.raises(KeyError):
        family_type(units, "children")


def test_band_names():
    assert _band_names((10_000, 20_000, 150_000)) == [
        "<10",
        "10-20",
        "20-150",
        "150+",
    ]
    assert len(_band_names(FAMILY_CUTS)) == len(FAMILY_CUTS) + 1


@pytest.fixture(scope="module")
def platforms():
    """
    Two platforms on one sample. Parents get a credit that phases in
    under both; platform B also taxes single parents more heavily.
    """
    rng = np.random.default_rng(1)
    n = 24_000
    data = pd.DataFrame(
        {
            "e00200": rng.lognormal(10.6, 0.8, n),
            "s006": rng.uniform(1, 3, n),
            "MARS": rng.choice([1, 2, 4], n, p=[0.5, 0.35, 0.15]),
            "DSI": 0,
        }
    )
    data.loc[data.index < 300, "e00200"] = 0  # some units without earnings
    child = (data.MARS == 4) | ((data.MARS == 2) & (rng.random(n) < 0.5))
    data["EIC"] = data["n24"] = data["nu18"] = child.astype(int)
    rate = 0.25 + np.where(child & (data.e00200 < 15_000), -0.4, 0.0)
    frames = [
        data.assign(mtr=rate),
        data.assign(mtr=rate + 0.1 * (data.MARS == 4)),
    ]
    comparison = iot_comparison(labels=["Clinton 2016", "Trump 2016"])
    comparison.iot = [IOT(frame.copy(), **SPEC) for frame in frames]
    years = [2016, 2016]
    return comparison, years, family_fits(comparison, years, SPEC)


def test_family_fits(platforms):
    comparison, years, fits = platforms
    assert set(fits) == {
        (a, b) for a in comparison.labels for b in FAMILY_TYPES
    }
    data = comparison.iot[1].data_original
    kind = family_type(data)
    for name in FAMILY_TYPES:
        first, second = (fits[label, name] for label in comparison.labels)
        # Same-year platforms share the type's density, and the second
        # platform's fit matches one estimated from scratch.
        np.testing.assert_array_equal(first.f, second.f)
        direct = IOT(data[kind == name].copy(), **SPEC)
        np.testing.assert_allclose(second.f, direct.f)
        np.testing.assert_allclose(second.mtr, direct.mtr)
        np.testing.assert_allclose(second.g_z, direct.g_z)
        # Each type's weights are rescaled to average one.
        assert np.trapz(second.g_z * second.f, second.z) == pytest.approx(1)
        assert second.weight_integrals["g_z"] == pytest.approx(1, abs=0.02)
    at = lambda fit, z: np.interp(z, fit.z, fit.mtr)
    # The split recovers what pooling blurs: the credit phase-in ...
    assert at(fits["Clinton 2016", "single_parent"], 5_000) == pytest.approx(
        -0.15, abs=0.02
    )
    assert at(fits["Clinton 2016", "single"], 5_000) == pytest.approx(0.25)
    assert at(comparison.iot[0], 5_000) > 0.1
    # ... and a difference between platforms confined to one type.
    for name, gap in [("single_parent", 0.1), ("single", 0), ("couple", 0)]:
        a, b = (fits[label, name] for label in comparison.labels)
        np.testing.assert_allclose(b.mtr - a.mtr, gap, atol=1e-8)


def test_family_tables(platforms):
    comparison, years, fits = platforms
    cells = family_cells(comparison, years)
    data = comparison.iot[0].data_original
    earners = data[data.e00200 > 0]
    kind = family_type(earners)
    title = FAMILY_TYPES["single_parent"]
    assert (
        cells.loc[(2016, title), "records"] == (kind == "single_parent").sum()
    )
    assert cells["share of earners"].sum() == pytest.approx(1)
    assert cells.loc[(2016, "Not classified"), "records"] == 0
    names = _band_names(FAMILY_CUTS)
    counts = cells[[f"records {b}" for b in names]].sum(axis=1)
    np.testing.assert_array_equal(counts, cells.records)

    bands = family_bands(comparison, fits)
    mass = family_bands(comparison, fits, mass=True)
    assert list(bands.columns) == names
    assert set(bands.index.unique(0)) == {
        "All tax units",
        *FAMILY_TYPES.values(),
    }
    # Bands hold the whole fitted density and average to a weight of one.
    np.testing.assert_allclose(mass.sum(axis=1), 1)
    np.testing.assert_allclose((bands * mass).sum(axis=1), 1)

    gaps = family_gaps(bands, cells, comparison.labels, years)
    assert list(gaps.index.unique(0)) == ["2016"]
    # Platforms that tax a type identically imply identical weights.
    for name in ("single", "couple", "couple_parent"):
        np.testing.assert_allclose(
            gaps.loc[("2016", FAMILY_TYPES[name])].dropna(), 0, atol=1e-10
        )
    # Higher rates on single parents show up in their weights, and only
    # faintly in the pooled weights.
    parents = gaps.loc[("2016", title)].abs().max()
    pooled = gaps.loc[("2016", "All tax units")].abs().max()
    assert parents > 0.02 and pooled < 0.5 * parents
    # Thin bands are blank for the type and kept for the pooled row.
    thin = cells.loc[(2016, title), [f"records {b}" for b in names]]
    blank = gaps.loc[("2016", title)].isna().to_numpy()
    np.testing.assert_array_equal(blank, thin.to_numpy() < FAMILY_MIN_RECORDS)
    assert blank.any() and not gaps.loc[("2016", "All tax units")].isna().any()
