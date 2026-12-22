"""Baseline figures shared by the policy notebook and script."""

import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from iot.inverse_optimal_tax import (
    IOT,
    band_weights,
    bin_mtrs,
    find_eti,
    utility_weights,
)
from iot.iot_user import empirical_pctile, income_at_pctile

# Narrower smoothing of the marginal tax rate schedule.
# The bandwidth is 15% of earnings, at least $2,500 and at most the
# $120,000 of the baseline fit, on $1,000 bins of positive earners.
NARROW = dict(
    mtr_smoother="local_linear",
    mtr_smooth_param=1_000,
    kreg_bw=dict(floor=2_500, slope=0.15, cap=120_000),
)

# Specification tried after comparing estimators (export_recommended).
# Density: a double-Pareto log-normal whose upper tail index is imposed.
# The CPS file is top-coded and thin above $500,000: its own points sit
# near an index of 3, and the Pareto log-normal's estimate is 36 or
# more, which is a log-normal.
# Rates: the NARROW bandwidth with a local-quadratic fit, which flattens
# the EITC phase-in trough less. TAIL_INDICES is the sensitivity range.
RECOMMENDED = dict(
    dist_type="dPln",
    pareto_alpha=2.0,
    mtr_smoother="local_quadratic",
    mtr_smooth_param=NARROW["mtr_smooth_param"],
    kreg_bw=NARROW["kreg_bw"],
)
TAIL_INDICES = (1.6, 2.0, 3.0)
# Band cuts for average weights. P90 is left out: it sits at the Social
# Security taxable maximum in every simulation year.
BAND_PCTILES = (10, 25, 50, 80, 95, 99)
PARTY_COLORS = {False: "#1558ad", True: "#bf3527"}  # Democratic, Republican
YEAR_DASHES = {
    "2012": "dot",
    "2016": "dash",
    "2020": "dashdot",
    "2024": "solid",
}
# Family types. Couples file jointly; parents have
# a child who qualifies for the EITC or the child credit. Dependent
# filers and married people filing separately are left out.
FAMILY_TYPES = {
    "single": "Single adults, no children",
    "single_parent": "Single parents",
    "couple": "Couples, no children",
    "couple_parent": "Couples with children",
}
FAMILY_COLORS = ["#6a4ce2", "#f47230", "#00b894", "#1558ad"]
# Dollar bands for average weights by family type, and the fewest records
# with positive earnings a band needs before its gap is reported.
FAMILY_CUTS = (10_000, 20_000, 30_000, 50_000, 75_000, 100_000, 150_000)
FAMILY_MIN_RECORDS = 400
# Elasticities supported by the evidence (Saez, Slemrod and Giertz 2012).
CREDIBLE_ETI = (0.12, 0.4)
# Lowest after-tax income used as consumption in utility-based weights,
# with the alternatives tried, and the smoothed marginal rate below which
# the required elasticity is not reported (it divides by the rate).
CONSUMPTION_FLOOR = 5_000
CONSUMPTION_FLOORS = (1_000, 10_000)
MIN_RATE = 0.05
PROXIES = {"Obama 2015": "Obama 2012*", "Trump 2020": "Trump 2020*"}
PROXY_NOTE = (
    "* Obama 2012 uses the 2015 State of the Union proposal. "
    "Trump 2020 uses the TCJA."
)


def _caption(fig, text, shift=72):
    extra = shift - 72 + 22 * max(0, text.count("<br>") - 1)
    fig.update_layout(
        margin_b=120 + extra, height=fig.layout.height + 55 + extra
    )
    fig.add_annotation(
        xref="paper",
        yref="paper",
        x=0,
        y=0,
        xanchor="left",
        yanchor="top",
        yshift=-shift,
        showarrow=False,
        text=text,
        align="left",
        font=dict(size=15, color="#364758"),
    )


def _stack(top, bottom, shared=False):
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=shared,
        vertical_spacing=0.10 if shared else 0.18,
    )
    for row, panel in enumerate((top, bottom), 1):
        for trace in panel.data:
            fig.add_trace(trace, row=row, col=1)
            fig.data[-1].showlegend = row == 1
        for axis, update in [
            (panel.layout.xaxis, fig.update_xaxes),
            (panel.layout.yaxis, fig.update_yaxes),
        ]:
            style = axis.to_plotly_json()
            # Keep subplot domains and anchors assigned by make_subplots.
            style.pop("domain", None)
            style.pop("anchor", None)
            update(style, row=row, col=1)
        for line in panel.layout.shapes:
            fig.add_vline(
                x=line.x0, line=line.line, layer="below", row=row, col=1
            )
    if shared:
        fig.update_xaxes(title_text=None, row=1, col=1)
        fig.update_layout(annotations=top.layout.annotations)
    fig.update_layout(
        template="plotly_white",
        width=800,
        height=690,
        font=dict(size=18),
        margin=top.layout.margin,
        legend=top.layout.legend,
    )
    return fig


def earnings_panels(reference, income_measure, weight_var):
    """Compare the same positive-earnings sample and fit on two scales."""
    data = reference.data_original
    positive = data[income_measure] > 0
    earnings = data.loc[positive, income_measure].to_numpy()
    weights = data.loc[positive, weight_var].to_numpy()
    z, f = reference.z, reference.f

    def panel(values, bins, x, y, title):
        counts, edges = np.histogram(values, bins=bins, weights=weights)
        widths = np.diff(edges)
        # Retain the full denominator even when only the first $300k is shown.
        density = counts / weights.sum() / widths
        fig = go.Figure()
        fig.add_bar(
            x=edges[:-1] + widths / 2,
            y=density,
            width=widths,
            name="CPS tax units",
            marker_color="#9bbfd6",
        )
        fig.add_scatter(
            x=x,
            y=y,
            mode="lines",
            name="Pareto log-normal fit",
            line=dict(color="#a63822", width=3),
        )
        fig.update_layout(
            template="plotly_white",
            width=800,
            height=345,
            font=dict(size=18),
            margin=dict(l=95, r=35, t=12, b=65),
            legend=dict(x=0.99, xanchor="right", y=1),
            xaxis_title=title,
            yaxis_title="Density",
        )
        fig.update_xaxes(range=[edges[0], edges[-1]])
        return fig

    edges = np.linspace(0, 300_000, 31)
    visible = z <= edges[-1]
    levels = panel(
        earnings, edges, z[visible], f[visible], "Annual earnings ($)"
    )
    levels.update_xaxes(tickformat=",d", dtick=50_000)
    levels.update_yaxes(exponentformat="power", showexponent="last")
    logs = panel(np.log(earnings), 40, np.log(z), z * f, "Log annual earnings")
    logs.update_layout(legend=dict(x=0.01, xanchor="left"))
    return levels, logs


def export_earnings(comparison, reference, path):
    levels, logs = earnings_panels(
        reference, comparison.income_measure, comparison.weight_var
    )
    levels.write_image(Path(path) / "income_dist_histogram.png", scale=3)
    logs.write_image(Path(path) / "income_dist_histogram_log.png", scale=3)
    fig = _stack(levels, logs)
    _caption(
        fig,
        "Both panels use weighted CPS tax units with positive earnings simulated for 2016.<br>"
        "The fitted curves show f(z) for earnings up to $300,000 and zf(z) for log earnings.",
    )
    fig.write_image(Path(path) / "income_dist_panels.png", scale=3)


def export_comparisons(comparison, reference, path, tag=""):
    """
    Export full and bottom-90% views of the same fitted schedules.

    ``tag`` is appended to each file name, to keep an alternative
    specification beside the main one.
    """
    dashes = {
        "2012": "dot",
        "2016": "dash",
        "2020": "dashdot",
        "2024": "solid",
    }
    proxies = {"Obama 2015": "Obama 2012*", "Trump 2020": "Trump 2020*"}
    zoom = []
    for var, stem, title in [
        ("mtr", "mtr_all", "Marginal tax rate"),
        ("g_z", "gz_all", "Political weight"),
    ]:
        for upper, suffix in [(None, ""), (90, "_bottom90")]:
            fig = comparison.plot(
                var,
                pctiles=(50, 90, 99),
                reference=reference,
                upper_pctile=upper,
            )
            for trace in fig.data:
                trace.name = proxies.get(trace.name, trace.name)
                name, year = trace.name.rstrip("*").split()
                republican = name in {"Romney", "Trump"}
                trace.line.update(
                    color="#bf3527" if republican else "#1558ad",
                    dash=dashes[year],
                    width=2.6,
                )
            fig.update_layout(
                template="plotly_white",
                font=dict(size=18),
                width=800,
                height=420 if upper is None else 360,
                margin=dict(l=85, r=30, t=36, b=65),
                xaxis_title="Annual earnings ($)",
                yaxis_title=title,
                legend=dict(title_text="", font_size=16, x=1.02, y=1),
            )
            fig.update_annotations(font_size=16)
            if upper is None:
                fig.update_xaxes(range=[0, reference.z[-1]])
            fig.update_xaxes(
                tickformat=",d", dtick=200_000 if not upper else 25_000
            )
            fig.update_yaxes(tickformat=".0%" if var == "mtr" else ".2f")
            if upper is not None:
                zoom.append(fig)
            else:
                _caption(fig, _percentile_note(reference, (50, 90, 99)))
            fig.write_image(Path(path) / f"{stem}{suffix}{tag}.png", scale=3)
    fig = _stack(*zoom, shared=True)
    _caption(fig, _percentile_note(reference, (50, 90)))
    fig.write_image(Path(path) / f"rates_weights_bottom90{tag}.png", scale=3)


def _percentile_note(reference, pctiles):
    # An empirical reference reports the data's own percentiles exactly.
    at = getattr(reference, "pctile", lambda p: income_at_pctile(reference, p))
    cutoffs = ", ".join(f"P{p} = {at(p):,.0f}" for p in pctiles)
    # An empirical reference (see empirical_reference) names its source.
    source = getattr(
        reference, "note", "2016 CPS fit for positive earnings (USD)"
    )
    return (
        f"{source} · {cutoffs}.<br>"
        "* Obama 2012 uses the 2015 State of the Union proposal. Trump 2020 uses the TCJA."
    )


def refit(
    fit,
    comparison,
    mtr_smoother=None,
    mtr_smooth_param=None,
    kreg_bw=None,
    dist_type=None,
    pareto_alpha=None,
):
    """
    Copy a fit, replacing the smoothed rates, the earnings density, or
    both, and the implied weights. Whatever is not named is kept.
    """
    new = copy.copy(fit)
    if dist_type is not None:
        new.z, new.F, new.f, new.f_prime = new.compute_income_dist(
            fit.data_original.copy(),
            comparison.income_measure,
            comparison.weight_var,
            dist_type,
            pareto_alpha=pareto_alpha,
        )
        new.theta_z = 1 + new.z * new.f_prime / new.f
    if mtr_smoother is not None:
        new.mtr, new.mtr_prime = new.compute_mtr_dist(
            fit.data_original.copy(),
            comparison.weight_var,
            comparison.income_measure,
            mtr_smoother,
            mtr_smooth_param,
            kreg_bw,
        )
    new.g_z, new.g_z_numerical = new.sw_weights()
    return new


def _elections(labels):
    """Map each election year to its (Democratic, Republican) positions."""
    years = {"Obama": "2012", "Romney": "2012"}
    pairs = {}
    for i, label in enumerate(labels):
        name, year = label.split()
        pair = pairs.setdefault(years.get(name, year), [None, None])
        pair[name in {"Romney", "Trump"}] = i
    return pairs


def smoothing_panels(
    comparison,
    fits,
    upper,
    bin_edges,
    weight_range=None,
    legend_title="Bandwidth",
):
    """Rates against bin averages, and implied weights, up to ``upper``."""
    styles = [  # the narrower fit is drawn last, on top
        dict(color="#f47230", dash="dash", width=2),
        dict(color="#00b894", dash="dot", width=2.4),
        dict(color="#6a4ce2", dash="dashdot", width=1.6),
        dict(color="#1558ad", dash="solid", width=3),
    ]
    step = slice(None, None, 10)  # $100 spacing is ample for plotting
    panels = []
    for var, title in [
        ("mtr", "Marginal tax rate"),
        ("g_z", "Political weights"),
    ]:
        fig = go.Figure()
        for (name, fit), line in zip(fits.items(), styles[-len(fits) :]):
            show = fit.z <= upper
            fig.add_scatter(
                x=fit.z[show][step],
                y=getattr(fit, var)[show][step],
                mode="lines",
                name=name,
                line=line,
            )
        fig.update_layout(
            template="plotly_white",
            width=800,
            height=345,
            font=dict(size=18),
            margin=dict(l=85, r=30, t=12, b=65),
            legend=dict(title_text=legend_title, font_size=16, x=1.02, y=1),
            xaxis_title="Annual earnings ($)",
            yaxis_title=title,
        )
        fig.update_xaxes(range=[0, upper], tickformat=",d")
        panels.append(fig)
    rates, weights = panels
    means = bin_mtrs(
        next(iter(fits.values())).data_original,
        comparison.income_measure,
        comparison.weight_var,
        bin_edges,
    )
    means = means[means.z <= upper]
    rates.add_scatter(
        x=means.z,
        y=means.mtr,
        mode="markers",
        name="Bin averages",
        marker=dict(color="#364758", size=7),
    )
    rates.update_yaxes(tickformat=".0%")
    weights.update_yaxes(tickformat=".1f", range=weight_range)
    return rates, weights


def gap_table(narrow, baseline, labels, reference, pctiles=(10, 25, 50)):
    """Democratic minus Republican rates and weights in the bottom half."""
    z = reference.z
    cutoffs = [income_at_pctile(reference, p) for p in pctiles]
    below = z <= income_at_pctile(reference, 50)
    rows = []
    for year, (dem, rep) in _elections(labels).items():
        for spec, fits in [("$120,000", baseline), ("Narrow", narrow)]:
            row = {"Election": year, "Bandwidth": spec}
            gaps = {
                "rate": fits[dem].mtr - fits[rep].mtr,
                "weight": fits[dem].g_z - fits[rep].g_z,
            }
            for var, gap in gaps.items():
                for p, cutoff in zip(pctiles, cutoffs):
                    row[f"{var} gap P{p}"] = np.interp(cutoff, z, gap)
                # Largest and density-weighted average gap below the median.
                row[f"{var} gap max"] = np.abs(gap[below]).max()
                row[f"{var} gap mean"] = np.average(
                    np.abs(gap[below]), weights=reference.f[below]
                )
            rows.append(row)
    return pd.DataFrame(rows).set_index(["Election", "Bandwidth"])


def smoothing_checks(comparison, narrow, reference):
    """
    Fit and stability of the narrower smoothing, by platform.

    Rate misses compare each fit, averaged over $2,500 bins, with the
    bin-average rates below $50,000. Weight shifts are the largest
    change in the weights when one setting of ``NARROW`` moves. The
    last two columns show why one small bandwidth cannot be used
    throughout.
    """
    z, low = reference.z, reference.z < 50_000
    bins = np.floor_divide(z[low], 2_500).astype(int)
    variants = {
        "floor $1,500": dict(kreg_bw=dict(NARROW["kreg_bw"], floor=1_500)),
        "floor $4,000": dict(kreg_bw=dict(NARROW["kreg_bw"], floor=4_000)),
        "slope 10%": dict(kreg_bw=dict(NARROW["kreg_bw"], slope=0.10)),
        "slope 20%": dict(kreg_bw=dict(NARROW["kreg_bw"], slope=0.20)),
        "$500 bins": dict(mtr_smooth_param=500),
    }
    rows = []
    for label, base, fit in zip(comparison.labels, comparison.iot, narrow):
        means = bin_mtrs(
            base.data_original,
            comparison.income_measure,
            comparison.weight_var,
            2_500,
        ).iloc[: bins.max() + 1]
        row = {"Candidate": label}
        for name, f in [("$120,000", base), ("narrow", fit)]:
            # Average the fit over each bin using the earnings density.
            fitted = np.bincount(bins, f.mtr[low] * f.f[low])
            miss = np.abs(fitted / np.bincount(bins, f.f[low]) - means.mtr)
            row[f"mean rate miss, {name}"] = np.average(
                miss, weights=means.weight
            )
            row[f"max rate miss, {name}"] = miss.max()
        for name, change in variants.items():
            other = refit(base, comparison, **{**NARROW, **change})
            shift = np.abs(other.g_z - fit.g_z)
            row[f"weight shift below $50k, {name}"] = shift[low].max()
            row[f"weight shift above $50k, {name}"] = shift[~low].max()
        fixed = refit(base, comparison, "local_linear", 1_000, 5_000)
        top = fixed.g_z[z > 200_000]
        row["min weight above $200k, $5,000"] = top.min()
        row["max weight above $200k, $5,000"] = top.max()
        rows.append(row)
    return pd.DataFrame(rows).set_index("Candidate")


def gap_panels(narrow, baseline, labels, reference, upper=60_000):
    """Within-election gaps under the baseline and narrower smoothing."""
    styles = {
        "2012": dict(color="#6a4ce2", dash="dot"),
        "2016": dict(color="#00b894", dash="dash"),
        "2020": dict(color="#f47230", dash="dashdot"),
        "2024": dict(color="#1558ad", dash="solid"),
    }
    titles = [
        "Bandwidth $120,000 (baseline)",
        "Bandwidth rising with earnings",
    ]
    fig = make_subplots(
        rows=2,
        cols=2,
        shared_xaxes=True,
        shared_yaxes="rows",
        vertical_spacing=0.09,
        horizontal_spacing=0.06,
        column_titles=titles,
    )
    z = reference.z
    show = z <= upper
    step = slice(None, None, 10)
    limits = [0, 0]
    for col, fits in enumerate((baseline, narrow), 1):
        for year, (dem, rep) in _elections(labels).items():
            gaps = [
                100 * (fits[dem].mtr - fits[rep].mtr),
                fits[dem].g_z - fits[rep].g_z,
            ]
            for row, gap in enumerate(gaps, 1):
                limits[row - 1] = max(limits[row - 1], np.abs(gap[show]).max())
                fig.add_scatter(
                    x=z[show][step],
                    y=gap[show][step],
                    mode="lines",
                    name=year,
                    line=dict(width=2.6, **styles[year]),
                    showlegend=row == 1 and col == 1,
                    row=row,
                    col=col,
                )
    median = income_at_pctile(reference, 50)
    fig.add_vline(
        x=median, line_color="#636b74", line_dash="dash", line_width=1.3
    )
    fig.update_layout(
        template="plotly_white",
        width=800,
        height=690,
        font=dict(size=18),
        margin=dict(l=95, r=30, t=40, b=65),
        legend=dict(title_text="Election", font_size=16, x=1.02, y=1),
    )
    fig.update_annotations(font_size=16)
    fig.update_xaxes(range=[0, upper], tickformat=",d", dtick=25_000)
    fig.update_xaxes(title_text="Annual earnings ($)", row=2)
    fig.update_yaxes(title_text="Rate gap (pct. points)", row=1, col=1)
    fig.update_yaxes(title_text="Political weights (D − R)", row=2, col=1)
    # Symmetric ranges keep zero at the same height in both columns.
    for row, limit in enumerate(limits, 1):
        fig.update_yaxes(range=[-1.1 * limit, 1.1 * limit], row=row)
    fig.update_yaxes(zeroline=True, zerolinecolor="#364758", zerolinewidth=1)
    return fig


def export_smoothing(comparison, reference, path, label="Obama 2015"):
    """
    Compare bandwidths against bin averages for one platform, then show
    how the narrower smoothing changes the gaps within each election.

    Returns a copy of the comparison refit with the narrower smoothing,
    the table of gaps below the median, and the fit and stability checks.
    """
    baseline = comparison.iot
    narrow = [refit(fit, comparison, **NARROW) for fit in baseline]
    k = comparison.labels.index(label)
    fits = {"$120,000": baseline[k]}
    for bw in (20_000, 5_000):
        fits[f"${bw:,}"] = refit(
            baseline[k], comparison, "local_linear", 1_000, bw
        )
    fits["Rises with<br>earnings"] = narrow[k]
    name = {"Obama 2015": "Obama 2012 proxy"}.get(label, label)
    note = (
        f"{name}. Points average the rates of tax units with positive earnings."
        "<br>The rising bandwidth is 15% of earnings, between 2,500 and 120,000 dollars."
    )
    views = [
        ("low", 60_000, 2_500, None),
        # A $5,000 bandwidth sends the upper-tail weights far outside this range.
        (
            "full",
            reference.z[-1],
            np.r_[0:300_000:10_000, 300_000:1_050_000:50_000],
            [0, 1.5],
        ),
    ]
    for suffix, upper, edges, weight_range in views:
        fig = _stack(
            *smoothing_panels(comparison, fits, upper, edges, weight_range),
            shared=True,
        )
        _caption(fig, note)
        fig.write_image(Path(path) / f"smoothing_{suffix}.png", scale=3)
    fig = gap_panels(narrow, baseline, comparison.labels, reference)
    _caption(
        fig,
        "Democratic minus Republican candidate. The vertical line marks median positive earnings"
        "<br>(2016 fit). The 2020 platforms coincide here. Only the 2024 gap is robust to the bandwidth.",
    )
    fig.write_image(Path(path) / "smoothing_gaps.png", scale=3)
    table = gap_table(narrow, baseline, comparison.labels, reference)
    refitted = copy.copy(comparison)
    refitted.iot = narrow
    return refitted, table, smoothing_checks(comparison, narrow, reference)


def empirical_reference(fit, comparison, year=2016):
    """
    Percentile cutoffs taken from the micro data, not from a fitted
    density, so that markers and zoomed ranges sit at the same earnings
    under every specification. Use it wherever a fit is accepted as
    ``reference``.
    """
    pctiles = np.linspace(0, 100, 100_001)
    cutoffs = empirical_pctile(
        fit, pctiles, comparison.income_measure, comparison.weight_var
    )
    return SimpleNamespace(
        z=fit.z,
        F=np.interp(fit.z, cutoffs, pctiles / 100),
        note=f"{year} CPS data, positive earnings (USD)",
        pctile=lambda p: float(
            empirical_pctile(
                fit, p, comparison.income_measure, comparison.weight_var
            )
        ),
    )


def _with_density(rates, density):
    """The rates of one fit with the earnings density of another."""
    new = copy.copy(rates)
    for name in ("z", "F", "f", "f_prime", "theta_z"):
        setattr(new, name, getattr(density, name))
    new.dist_params = getattr(density, "dist_params", None)
    new.g_z, new.g_z_numerical = new.sw_weights()
    return new


def _span(arrays, pad=0.06):
    """A common axis range covering every array, with a margin."""
    low = min(np.min(a) for a in arrays)
    high = max(np.max(a) for a in arrays)
    return [low - pad * (high - low), high + pad * (high - low)]


def _candidate_line(label, **extra):
    name, year = PROXIES.get(label, label).rstrip("*").split()
    return dict(
        color=PARTY_COLORS[name in {"Romney", "Trump"}],
        dash=YEAR_DASHES[year],
        width=2.4,
        **extra,
    )


def _pctile_values(comparison, fits, pctiles=(10, 25, 50, 90, 99)):
    """Pointwise weights at percentiles of each platform's own data."""
    rows = {}
    for label, fit in zip(comparison.labels, fits):
        cuts = empirical_pctile(
            fit, pctiles, comparison.income_measure, comparison.weight_var
        )
        rows[label] = np.interp(cuts, fit.z, fit.g_z)
    return pd.DataFrame.from_dict(
        rows, orient="index", columns=[f"P{p}" for p in pctiles]
    ).rename_axis("Candidate")


def density_figure(comparison, fits, thin=()):
    """
    Earnings histogram with fitted densities, and the same on log-log
    axes, where a Pareto tail is a straight line. ``fits`` maps a legend
    name to (fit, color); names in ``thin`` are drawn only in the tail
    panel, as dotted lines.
    """
    first = next(iter(fits.values()))[0]
    data = first.data_original
    keep = (data[comparison.income_measure] > 0) & (
        data[comparison.weight_var] > 0
    )
    earnings = data.loc[keep, comparison.income_measure].to_numpy()
    weights = data.loc[keep, comparison.weight_var].to_numpy()
    fig = make_subplots(rows=2, cols=1, vertical_spacing=0.17)
    edges = np.linspace(0, 300_000, 31)
    counts, _ = np.histogram(earnings, bins=edges, weights=weights)
    fig.add_bar(
        x=edges[:-1] + 5_000,
        y=counts / weights.sum() / 10_000 * 1e5,
        width=10_000,
        name="CPS tax units",
        marker_color="#9bbfd6",
        row=1,
        col=1,
    )
    log_edges = np.arange(np.log(1_000), np.log(2.6e6), 0.15)
    counts, _ = np.histogram(np.log(earnings), bins=log_edges, weights=weights)
    density = counts / weights.sum() / 0.15
    mid = np.exp(log_edges[:-1] + 0.075)
    fig.add_scatter(
        x=mid[density > 0],
        y=density[density > 0],
        mode="markers",
        marker=dict(color="#5d7f99", size=8),
        name="CPS tax units",
        showlegend=False,
        row=2,
        col=1,
    )
    step = slice(None, None, 10)
    for name, (fit, color) in fits.items():
        line = dict(color=color, width=3)
        if name in thin:
            line = dict(color=color, width=2, dash="dot")
        else:
            show = fit.z <= edges[-1]
            fig.add_scatter(
                x=fit.z[show][step],
                y=fit.f[show][step] * 1e5,
                mode="lines",
                name=name,
                line=line,
                row=1,
                col=1,
            )
        fig.add_scatter(
            x=fit.z[step],
            y=(fit.z * fit.f)[step],
            mode="lines",
            name=name,
            line=line,
            showlegend=name in thin,
            row=2,
            col=1,
        )
    fig.update_layout(
        template="plotly_white",
        width=800,
        height=760,
        font=dict(size=18),
        margin=dict(l=95, r=35, t=20, b=65),
        legend=dict(x=0.99, xanchor="right", y=1, font_size=15),
        bargap=0,
    )
    fig.update_xaxes(
        title_text="Annual earnings ($)",
        range=[0, 300_000],
        tickformat=",d",
        dtick=50_000,
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title_text="Density (per $100,000)", tickformat=".1f", row=1, col=1
    )
    fig.update_xaxes(
        title_text="Annual earnings ($, log scale)",
        type="log",
        range=[3, np.log10(2.5e6)],
        tickvals=[1e3, 1e4, 1e5, 1e6],
        ticktext=["1,000", "10,000", "100,000", "1,000,000"],
        row=2,
        col=1,
    )
    fig.update_yaxes(
        title_text="Density of log earnings",
        type="log",
        range=[np.log10(2e-4), np.log10(0.7)],
        tickvals=[1e-3, 1e-2, 1e-1],
        ticktext=["0.001", "0.01", "0.1"],
        row=2,
        col=1,
    )
    return fig


def sequence_figure(steps, labels, reference):
    """
    Weights under successive specifications, one change per row, over
    the full range (left) and the bottom 90% (right).
    """
    upper = income_at_pctile(reference, 90)
    titles = []
    for i, name in enumerate(steps, 1):
        titles += [f"{i}. {name}", f"{i}. Bottom 90%"]
    fig = make_subplots(
        rows=len(steps),
        cols=2,
        shared_xaxes="columns",
        shared_yaxes="columns",
        vertical_spacing=0.07,
        horizontal_spacing=0.09,
        subplot_titles=titles,
    )
    step = slice(None, None, 10)
    shown = {1: [], 2: []}
    for row, fits in enumerate(steps.values(), 1):
        for label, fit in zip(labels, fits):
            for col, stop in [(1, fit.z[-1]), (2, upper)]:
                show = fit.z <= stop
                shown[col].append(fit.g_z[show])
                fig.add_scatter(
                    x=fit.z[show][step],
                    y=fit.g_z[show][step],
                    mode="lines",
                    name=PROXIES.get(label, label),
                    line=_candidate_line(label),
                    showlegend=row == 1 and col == 1,
                    row=row,
                    col=col,
                )
    for p in (50, 90, 99):
        cutoff = income_at_pctile(reference, p)
        for col in (1, 2):
            if cutoff < (reference.z[-1] if col == 1 else upper):
                fig.add_vline(
                    x=cutoff,
                    line_color="#636b74",
                    line_dash="dash",
                    line_width=1.2,
                    layer="below",
                    col=col,
                )
    fig.update_layout(
        template="plotly_white",
        width=1000,
        height=330 * len(steps) + 60,
        font=dict(size=16),
        margin=dict(l=80, r=30, t=40, b=65),
        legend=dict(title_text="", font_size=15, x=1.02, y=1),
    )
    fig.update_annotations(font_size=15, xanchor="left", x=0, xref="x domain")
    for i in range(len(steps)):  # right-hand titles sit over their own panel
        fig.layout.annotations[2 * i + 1].update(xref="x2 domain")
    fig.update_xaxes(tickformat=",d", tickangle=0)
    fig.update_xaxes(range=[0, reference.z[-1]], dtick=250_000, col=1)
    fig.update_xaxes(range=[0, upper], dtick=50_000, col=2)
    fig.update_xaxes(title_text="Annual earnings ($)", row=len(steps))
    # The same scale in every row, so the rows can be compared directly.
    fig.update_yaxes(
        title_text="Political weight",
        tickformat=".1f",
        range=_span(shown[1]),
        col=1,
    )
    fig.update_yaxes(tickformat=".2f", range=_span(shown[2]), col=2)
    return fig


def _election_grid(labels, **kwargs):
    """A two-by-two grid with one panel per election."""
    pairs = _elections(labels)
    short = lambda label: label.split()[0] + "*" * (label in PROXIES)
    titles = [
        f"{year}: " + " and ".join(short(labels[i]) for i in pair)
        for year, pair in pairs.items()
    ]
    fig = make_subplots(
        rows=2,
        cols=2,
        shared_yaxes=True,
        vertical_spacing=0.16,
        horizontal_spacing=0.05,
        subplot_titles=titles,
        **kwargs,
    )
    fig.update_layout(
        template="plotly_white",
        width=1000,
        height=760,
        font=dict(size=16),
        margin=dict(l=80, r=30, t=40, b=65),
        legend=dict(title_text="", font_size=15, x=1.02, y=1),
    )
    fig.update_annotations(font_size=16)
    cells = [(1, 1), (1, 2), (2, 1), (2, 2)]
    return fig, list(zip(pairs.values(), cells))


def tail_figure(variants, labels, reference):
    """
    Weights by election under each imposed tail index. ``variants`` maps
    a tail index to the list of fits.
    """
    dashes = dict(zip(sorted(variants), ("dot", "solid", "dash")))
    fig, panels = _election_grid(labels, shared_xaxes=True)
    step = slice(None, None, 10)
    shown = []
    for pair, (row, col) in panels:
        for republican, i in enumerate(pair):
            for alpha, fits in variants.items():
                shown.append(fits[i].g_z)
                fig.add_scatter(
                    x=fits[i].z[step],
                    y=fits[i].g_z[step],
                    mode="lines",
                    line=dict(
                        color=PARTY_COLORS[bool(republican)],
                        dash=dashes[alpha],
                        width=3 if dashes[alpha] == "solid" else 2,
                    ),
                    showlegend=False,
                    row=row,
                    col=col,
                )
    for republican, name in enumerate(["Democratic", "Republican"]):
        fig.add_scatter(
            x=[None],
            y=[None],
            mode="lines",
            name=f"{name} candidate",
            line=dict(color=PARTY_COLORS[bool(republican)], width=3),
        )
    for alpha, dash in dashes.items():
        fig.add_scatter(
            x=[None],
            y=[None],
            mode="lines",
            name=f"Tail index {alpha:g}",
            line=dict(color="#636b74", dash=dash, width=2.4),
        )
    for p in (50, 90, 99):
        fig.add_vline(
            x=income_at_pctile(reference, p),
            line_color="#636b74",
            line_dash="dash",
            line_width=1.2,
            layer="below",
        )
    fig.update_xaxes(
        range=[0, reference.z[-1]],
        tickvals=[0, 250_000, 500_000, 750_000, 1_000_000],
        ticktext=["0", "250,000", "500,000", "750,000", "1m"],
        tickangle=0,
    )
    fig.update_xaxes(title_text="Annual earnings ($)", row=2)
    fig.update_yaxes(tickformat=".1f", range=_span(shown))
    fig.update_yaxes(title_text="Political weight", col=1)
    return fig


def band_figure(tables, labels, central):
    """
    Band-average weights by election. ``tables`` maps a tail index to a
    band table; markers show the central index and bars the range
    across the others.
    """
    stack = np.stack([tables[a].loc[labels].to_numpy() for a in tables])
    mid = tables[central].loc[labels].to_numpy()
    low, high = stack.min(0), stack.max(0)
    names = [c.replace("-P", "–").lstrip("P") for c in tables[central].columns]
    names[-1] = names[-1].replace("–100", "+")
    x = np.arange(len(names))
    fig, panels = _election_grid(labels)
    symbols = ["circle", "diamond"]
    for n, (pair, (row, col)) in enumerate(panels):
        for republican, i in enumerate(pair):
            color = PARTY_COLORS[bool(republican)]
            fig.add_scatter(
                x=x + (0.13 if republican else -0.13),
                y=mid[i],
                mode="lines+markers",
                name=["Democratic", "Republican"][republican] + " candidate",
                line=dict(color=color, width=1.2),
                marker=dict(color=color, size=10, symbol=symbols[republican]),
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=high[i] - mid[i],
                    arrayminus=mid[i] - low[i],
                    width=4,
                    thickness=2,
                    color=color,
                ),
                showlegend=n == 0,
                row=row,
                col=col,
            )
    fig.add_hline(y=1, line_color="#636b74", line_width=1, layer="below")
    fig.update_xaxes(
        tickvals=x,
        ticktext=names,
        tickangle=0,
        tickfont_size=13,
        range=[-0.5, len(x) - 0.5],
    )
    fig.update_xaxes(title_text="Percentile band", row=2)
    fig.update_yaxes(tickformat=".1f", range=_span([low, high]))
    fig.update_yaxes(title_text="Average political weight", col=1)
    return fig


def export_recommended(comparison, years, path):
    """
    Try the recommended specification beside the current one.

    Starting from the NARROW rates, change one thing at a time: the
    earnings density (double-Pareto log-normal with the tail index
    imposed), then the rate fit (local quadratic). Percentile markers
    and bands use the micro data, so they sit at the same earnings in
    every specification. Every file name ends in ``_rec``.

    Returns the comparison refit with ``RECOMMENDED`` and a dict of
    tables: band-average and pointwise weights by specification, and
    the percentile cutoffs under the data and under each density.
    """
    path = Path(path)
    labels = comparison.labels
    central = RECOMMENDED["pareto_alpha"]
    quadratic = {k: RECOMMENDED[k] for k in NARROW}
    narrow = [refit(fit, comparison, **NARROW) for fit in comparison.iot]
    curved = [refit(fit, comparison, **quadratic) for fit in comparison.iot]
    # Platforms simulated for the same year share one earnings sample.
    densities = {}
    for alpha in TAIL_INDICES:
        for year, fit in zip(years, narrow):
            if (year, alpha) not in densities:
                densities[year, alpha] = refit(
                    fit, comparison, dist_type="dPln", pareto_alpha=alpha
                )
    tails = {
        alpha: {
            "linear": [
                _with_density(fit, densities[year, alpha])
                for year, fit in zip(years, narrow)
            ],
            "quadratic": [
                _with_density(fit, densities[year, alpha])
                for year, fit in zip(years, curved)
            ],
        }
        for alpha in TAIL_INDICES
    }
    recommended = copy.copy(comparison)
    recommended.iot = tails[central]["quadratic"]
    k = years.index(2016)
    reference = empirical_reference(comparison.iot[k], comparison)

    # Figure 1 analogue, with a view of the upper tail.
    fig = density_figure(
        comparison,
        {
            "Pareto log-normal (current)": (comparison.iot[k], "#a63822"),
            f"Double-Pareto log-normal, tail index {central:g}": (
                densities[2016, central],
                "#1558ad",
            ),
            "Tail index "
            + " and ".join(f"{a:g}" for a in TAIL_INDICES if a != central): (
                densities[2016, min(TAIL_INDICES)],
                "#1558ad",
            ),
            "": (densities[2016, max(TAIL_INDICES)], "#1558ad"),
        },
        thin=(
            "",
            "Tail index "
            + " and ".join(f"{a:g}" for a in TAIL_INDICES if a != central),
        ),
    )
    fig.data[-1].showlegend = False  # the two dotted lines share an entry
    _caption(
        fig,
        "Weighted CPS tax units with positive earnings simulated for 2016. In the lower panel a"
        "<br>Pareto tail is a straight line. Tail index 2 is imposed; the top-coded CPS points sit nearer 3.",
    )
    fig.write_image(path / "income_dist_rec.png", scale=3)

    # The usual rate and weight figures for the recommended specification.
    export_comparisons(recommended, reference, path, tag="_rec")

    # One change at a time.
    steps = {
        "Narrow rates, current density": narrow,
        f"Tail index {central:g} imposed": tails[central]["linear"],
        "Local-quadratic rates (recommended)": tails[central]["quadratic"],
    }
    fig = sequence_figure(steps, labels, reference)
    _caption(fig, _percentile_note(reference, (50, 90, 99)))
    fig.write_image(path / "weights_sequence_rec.png", scale=3)

    # Sensitivity to the imposed tail index.
    fig = tail_figure(
        {a: tails[a]["quadratic"] for a in TAIL_INDICES}, labels, reference
    )
    _caption(
        fig,
        "Local-quadratic rates; only the imposed Pareto index of the earnings density changes."
        "<br>Dashed vertical lines mark P50, P90 and P99 of 2016 positive earnings.<br>"
        + PROXY_NOTE,
    )
    fig.write_image(path / "tail_index_rec.png", scale=3)

    # Band averages: the derivative-free replacement for Table 2.
    def bands(fits, mass=False):
        other = copy.copy(comparison)
        other.iot = fits
        return other.band_table(BAND_PCTILES, mass=mass)

    by_alpha = {a: bands(tails[a]["quadratic"]) for a in TAIL_INDICES}
    fig = band_figure(by_alpha, labels, central)
    span = f"{min(TAIL_INDICES):g} to {max(TAIL_INDICES):g}"
    _caption(
        fig,
        "Average weight within each percentile band of positive earnings, from the integrated formula."
        f"<br>Markers: tail index {central:g}. Bars: range for tail indices {span}. Bands use each platform's own-year earnings."
        "<br>" + PROXY_NOTE,
        shift=84,
    )
    fig.write_image(path / "band_weights_rec.png", scale=3)

    # Local linear against local quadratic where the EITC bites.
    for label in ("Obama 2015", "Harris 2024"):
        i = labels.index(label)
        fits = {
            "Local linear": tails[central]["linear"][i],
            "Local quadratic": tails[central]["quadratic"][i],
        }
        rates, weights = smoothing_panels(
            comparison, fits, 60_000, 2_500, legend_title="Rate fit"
        )
        weights.update_yaxes(tickformat=".2f")
        fig = _stack(rates, weights, shared=True)
        name = {"Obama 2015": "Obama 2012 proxy"}.get(label, label)
        _caption(
            fig,
            f"{name}. Points average the rates of tax units with positive earnings."
            f"<br>Both fits use the bandwidth that rises with earnings and tail index {central:g}.",
        )
        stem = label.split()[0].lower()
        fig.write_image(path / f"smoothing_low_rec_{stem}.png", scale=3)

    specs = {"Narrow rates, current density": narrow}
    for alpha in TAIL_INDICES:
        specs[f"Tail index {alpha:g}, local linear"] = tails[alpha]["linear"]
        specs[f"Tail index {alpha:g}, local quadratic"] = tails[alpha][
            "quadratic"
        ]
    names = ["Specification", "Candidate"]
    pcts = (50, 90, 99)
    cutoffs = {}
    for year, fit in dict(zip(years, comparison.iot)).items():
        cutoffs["Data", year] = empirical_pctile(
            fit, pcts, comparison.income_measure, comparison.weight_var
        )
        cutoffs["Pareto log-normal (current)", year] = [
            income_at_pctile(fit, p) for p in pcts
        ]
        for alpha in TAIL_INDICES:
            cutoffs[f"Tail index {alpha:g}", year] = [
                income_at_pctile(densities[year, alpha], p) for p in pcts
            ]

    def keyed(rows, names, **kwargs):
        index = pd.MultiIndex.from_tuples(list(rows), names=names)
        return pd.DataFrame(list(rows.values()), index=index, **kwargs)

    tables = {
        "band_table": pd.concat(
            {name: bands(fits) for name, fits in specs.items()}, names=names
        ),
        # Share of the fitted density in each band (the cuts are data
        # percentiles, so these differ from the nominal shares).
        "band_mass": pd.concat(
            {name: bands(fits, mass=True) for name, fits in specs.items()},
            names=names,
        ),
        "pctile_table": pd.concat(
            {n: _pctile_values(comparison, f) for n, f in specs.items()},
            names=names,
        ),
        "pctile_cutoffs": keyed(
            cutoffs,
            ["Source", "Simulation year"],
            columns=[f"P{p}" for p in pcts],
        ).sort_index(level=1, sort_remaining=False),
        "density_params": keyed(
            {key: fit.dist_params for key, fit in densities.items()},
            ["Simulation year", "Imposed tail index"],
        ).sort_index(),
    }
    return recommended, tables


def export_rebate(recommended, variant, path):
    """
    Labeled variant: the 2020 platforms with and without the one-time
    2021 recovery rebate that the 2021 simulation year brings in. Its
    phase-outs ($75,000-$80,000 single, $150,000-$160,000 joint) raise
    marginal rates in both platforms. ``variant`` holds the two 2020
    platforms simulated without the rebate under ``RECOMMENDED``.

    Returns band-average weights with and without the rebate.
    """
    upper = 300_000
    step = slice(None, None, 5)
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10
    )
    sets = [("as simulated", recommended, 3), ("no 2021 rebate", variant, 1.6)]
    rows = {}
    for label in variant.labels:
        republican = label.split()[0] in {"Romney", "Trump"}
        for suffix, source, width in sets:
            fit = source.iot[source.labels.index(label)]
            show = fit.z <= upper
            name = f"{PROXIES.get(label, label)}, {suffix}"
            for row, y in enumerate((fit.mtr, fit.g_z), 1):
                fig.add_scatter(
                    x=fit.z[show][step],
                    y=y[show][step],
                    mode="lines",
                    name=name,
                    line=dict(
                        color=PARTY_COLORS[republican],
                        width=width,
                        dash="dash" if republican else "solid",
                    ),
                    opacity=0.55 if width == 3 else 1,
                    showlegend=row == 1,
                    row=row,
                    col=1,
                )
            other = copy.copy(source)
            other.labels, other.iot = [label], [fit]
            rows[name] = other.band_table(BAND_PCTILES).iloc[0]
    fig.update_layout(
        template="plotly_white",
        width=900,
        height=690,
        font=dict(size=18),
        margin=dict(l=85, r=30, t=20, b=65),
        legend=dict(title_text="", font_size=15, x=1.02, y=1),
    )
    fig.update_xaxes(range=[0, upper], tickformat=",d", dtick=50_000)
    fig.update_xaxes(title_text="Annual earnings ($)", row=2, col=1)
    fig.update_yaxes(
        title_text="Marginal tax rate", tickformat=".0%", row=1, col=1
    )
    fig.update_yaxes(
        title_text="Political weights", tickformat=".1f", row=2, col=1
    )
    _caption(
        fig,
        "Recommended specification. Thick lines: both 2020 platforms as simulated for 2021. Thin lines: the same"
        "<br>without the 2021 recovery rebate ($1,400 a person, phased out by income). "
        + PROXY_NOTE.split(". ")[1],
    )
    fig.write_image(Path(path) / "rebate_2020_rec.png", scale=3)
    return pd.DataFrame(rows).T.rename_axis("Platform")


def _keyed(rows, names, **kwargs):
    """A table from a dict whose keys are tuples, one index level each."""
    index = pd.MultiIndex.from_tuples(list(rows), names=names)
    return pd.DataFrame(list(rows.values()), index=index, **kwargs)


def family_type(data, children="any"):
    """
    Assign each tax unit to one of ``FAMILY_TYPES``, or to "other".

    Couples are joint filers. A unit has children when it has a child
    who qualifies for the EITC or for the child credit (``children=
    "any"``). The other options use one count alone: "EIC", "n24", or
    "nu18" for anyone under 18 in the unit. Dependent filers, most of
    them teenagers with small earnings, and married people filing
    separately are "other".
    """
    flags = {
        "any": lambda d: (d.EIC > 0) | (d.n24 > 0),
        "EIC": lambda d: d.EIC > 0,
        "n24": lambda d: d.n24 > 0,
        "nu18": lambda d: d.nu18 > 0,
    }
    child = flags[children](data).to_numpy()
    couple = (data.MARS == 2).to_numpy()
    kind = np.select(
        [couple & child, couple, child],
        ["couple_parent", "couple", "single_parent"],
        "single",
    )
    kind[((data.DSI == 1) | (data.MARS == 3)).to_numpy()] = "other"
    return pd.Series(kind, index=data.index)


def family_fits(comparison, years, spec, children="any"):
    """
    One fit per platform and family type, each with its own earnings
    density and rate schedule. Platforms simulated for the same year
    share a type's earnings sample, so its density is fitted once.

    Returns a dict keyed by (label, family type).
    """
    rates = {k: spec[k] for k in NARROW}
    fits, first = {}, {}
    for label, year, pooled in zip(comparison.labels, years, comparison.iot):
        data = pooled.data_original
        kind = family_type(data, children)
        for name in FAMILY_TYPES:
            sub = data[kind == name]
            if (year, name) not in first:
                first[year, name] = fits[label, name] = IOT(
                    sub.copy(),
                    income_measure=comparison.income_measure,
                    weight_var=comparison.weight_var,
                    eti=pooled.eti,
                    **spec,
                )
                continue
            other = copy.copy(first[year, name])
            other.data_original = sub
            fits[label, name] = refit(other, comparison, **rates)
    return fits


def family_cells(comparison, years, children="any"):
    """Size and earnings of each family type, by simulation year."""
    income, weight = comparison.income_measure, comparison.weight_var
    rows = {}
    for year, fit in dict(zip(years, comparison.iot)).items():
        data = fit.data_original
        data = data[(data[income] > 0) & (data[weight] > 0)]
        kind = family_type(data, children)
        for name in [*FAMILY_TYPES, "other"]:
            sub = data[kind == name]
            cuts = [np.nan, np.nan]  # a type can be empty in small samples
            if len(sub):
                cuts = empirical_pctile(
                    SimpleNamespace(data_original=sub),
                    (50, 90),
                    income,
                    weight,
                )
            rows[year, FAMILY_TYPES.get(name, "Not classified")] = {
                "records": len(sub),
                "share of earners": sub[weight].sum() / data[weight].sum(),
                "P50": cuts[0],
                "P90": cuts[1],
                **{
                    f"records {band}": n
                    for band, n in zip(
                        _band_names(FAMILY_CUTS),
                        np.histogram(sub[income], [0, *FAMILY_CUTS, np.inf])[
                            0
                        ],
                    )
                },
            }
    return _keyed(rows, ["Simulation year", "Family type"])


def _band_names(cuts):
    """Labels in thousands of dollars: <10, 10-20, ..., 150+."""
    k = [f"{c / 1000:g}" for c in cuts]
    middle = [f"{a}-{b}" for a, b in zip(k[:-1], k[1:])]
    return [f"<{k[0]}", *middle, f"{k[-1]}+"]


def family_bands(comparison, fits, mass=False):
    """
    Average weight within dollar bands (``FAMILY_CUTS``) for every
    platform, pooled and by family type, from the integrated formula
    (``band_weights``). ``mass=True`` returns each band's share of the
    fitted density in place of its weight.
    """
    rows = {}
    for label, pooled in zip(comparison.labels, comparison.iot):
        rows["All tax units", label] = band_weights(pooled, FAMILY_CUTS)
        for name, title in FAMILY_TYPES.items():
            rows[title, label] = band_weights(fits[label, name], FAMILY_CUTS)
    return _keyed(
        {k: v[int(mass)] for k, v in rows.items()},
        ["Family type", "Candidate"],
        columns=_band_names(FAMILY_CUTS),
    )


def family_gaps(bands, cells, labels, years):
    """
    Democratic minus Republican band-average weights within each
    election, pooled and by family type. Bands holding fewer than
    ``FAMILY_MIN_RECORDS`` records of a type are left blank.
    """
    names = _band_names(FAMILY_CUTS)
    rows = {}
    for election, (dem, rep) in _elections(labels).items():
        for title in bands.index.unique(0):
            gap = bands.loc[title, labels[dem]] - bands.loc[title, labels[rep]]
            if title in set(FAMILY_TYPES.values()):
                records = cells.loc[
                    (years[dem], title), [f"records {b}" for b in names]
                ]
                gap = gap.where(records.to_numpy() >= FAMILY_MIN_RECORDS)
            rows[election, title] = gap.to_numpy(dtype=float)
    return _keyed(rows, ["Election", "Family type"], columns=names)


def family_figure(fits, labels, cells, var):
    """
    Marginal rates or weights by family type for every platform, up to
    the 90th percentile of each type's 2016 earnings. A dashed line
    marks each type's median.
    """
    fig = make_subplots(
        rows=2,
        cols=2,
        shared_yaxes=True,
        vertical_spacing=0.16,
        horizontal_spacing=0.05,
        subplot_titles=list(FAMILY_TYPES.values()),
    )
    step = slice(None, None, 10)
    for n, (name, title) in enumerate(FAMILY_TYPES.items()):
        row, col = n // 2 + 1, n % 2 + 1
        median, upper = cells.loc[(2016, title), ["P50", "P90"]]
        for label in labels:
            fit = fits[label, name]
            show = fit.z <= upper
            fig.add_scatter(
                x=fit.z[show][step],
                y=getattr(fit, var)[show][step],
                mode="lines",
                name=PROXIES.get(label, label),
                line=_candidate_line(label),
                showlegend=n == 0,
                row=row,
                col=col,
            )
        fig.add_vline(
            x=median,
            line_color="#636b74",
            line_dash="dash",
            line_width=1.2,
            layer="below",
            row=row,
            col=col,
        )
        fig.update_xaxes(range=[0, upper], row=row, col=col)
    fig.update_layout(
        template="plotly_white",
        width=1000,
        height=760,
        font=dict(size=16),
        margin=dict(l=80, r=30, t=40, b=65),
        legend=dict(title_text="", font_size=15, x=1.02, y=1),
    )
    fig.update_annotations(font_size=16)
    fig.update_xaxes(tickformat=",d", tickangle=0, nticks=6)
    fig.update_xaxes(title_text="Annual earnings ($)", row=2)
    rate = var == "mtr"
    fig.update_yaxes(tickformat=".0%" if rate else ".1f")
    fig.update_yaxes(
        title_text="Marginal tax rate" if rate else "Political weight", col=1
    )
    if rate:
        fig.add_hline(y=0, line_color="#364758", line_width=1, layer="below")
    return fig


def family_gap_figure(gaps, labels):
    """
    Democratic minus Republican band-average weights by election, for
    all tax units and for each family type.
    """
    names = list(gaps.columns)
    x = np.arange(len(names))
    fig, panels = _election_grid(labels)
    lines = {"All tax units": dict(color="#22303c", width=4)}
    for title, color in zip(FAMILY_TYPES.values(), FAMILY_COLORS):
        lines[title] = dict(color=color, width=2)
    symbols = ["circle", "diamond", "square", "triangle-up", "x"]
    shown = []
    for n, (election, (_, (row, col))) in enumerate(
        zip(_elections(labels), panels)
    ):
        for (title, line), symbol in zip(lines.items(), symbols):
            gap = gaps.loc[(election, title)].to_numpy(dtype=float)
            shown.append(gap[np.isfinite(gap)])
            fig.add_scatter(
                x=x,
                y=gap,
                mode="lines+markers",
                name=title,
                line=line,
                marker=dict(size=8, symbol=symbol),
                showlegend=n == 0,
                row=row,
                col=col,
            )
    fig.add_hline(y=0, line_color="#636b74", line_width=1, layer="below")
    fig.update_xaxes(
        tickvals=x,
        ticktext=names,
        tickangle=-45,
        tickfont_size=13,
        range=[-0.5, len(x) - 0.5],
    )
    fig.update_xaxes(title_text="Annual earnings ($ thousands)", row=2)
    limit = 1.1 * max(np.abs(g).max() for g in shown if len(g))
    fig.update_yaxes(tickformat=".2f", range=[-limit, limit])
    fig.update_yaxes(title_text="Weight gap (Dem. minus Rep.)", col=1)
    return fig


def export_family_types(
    comparison, years, path, spec=RECOMMENDED, checks=True
):
    """
    Rates and weights by family type.

    ``comparison`` holds the pooled fits under ``spec``. Each type gets
    its own density and rate schedule under the same ``spec``, so the
    weights of every type average one: the curves compare candidates
    within a type and say nothing about how a candidate ranks one type
    against another. Every file name starts with ``family_``.

    Returns a dict of tables: cell sizes, band-average weights and
    fitted band shares, within-election gaps, and the integral of each
    type's weights before rescaling. With ``checks`` it also returns
    how far the gaps move under other child definitions and estimators.
    Each of those five variants refits every type, so the checks take
    about five times as long as everything else.
    """
    path = Path(path)
    labels = comparison.labels
    fits = family_fits(comparison, years, spec)
    cells = family_cells(comparison, years)
    bands = family_bands(comparison, fits)
    gaps = family_gaps(bands, cells, labels, years)

    note = (
        "Each family type has its own earnings density and rate schedule, and weights that average one."
        "<br>Axes end at the type's 90th percentile of 2016 positive earnings; dashed lines mark its median."
        "<br>" + PROXY_NOTE
    )
    for var, stem in [("mtr", "rates"), ("g_z", "weights")]:
        fig = family_figure(fits, labels, cells, var)
        _caption(fig, note, shift=84)
        fig.write_image(path / f"family_{stem}.png", scale=3)
    fig = family_gap_figure(gaps, labels)
    _caption(
        fig,
        "Democratic minus Republican average weight within each earnings band, from the integrated formula."
        f"<br>Bands with fewer than {FAMILY_MIN_RECORDS} records of a family type are not shown. Dollars of each platform's"
        "<br>simulation year. " + PROXY_NOTE,
        shift=102,  # below the slanted band labels
    )
    fig.write_image(path / "family_gaps.png", scale=3)

    integrals = {
        (title, label): {
            "weight integral before rescaling": fits[
                label, name
            ].weight_integrals["g_z"],
            "fitted share on the grid": fits[label, name].F[-1]
            - fits[label, name].F[0],
        }
        for name, title in FAMILY_TYPES.items()
        for label in labels
    }
    tables = {
        "cells": cells,
        "band_table": bands,
        "band_mass": family_bands(comparison, fits, mass=True),
        "gaps": gaps,
        "checks": _keyed(integrals, ["Family type", "Candidate"]),
    }
    if not checks:
        return tables

    # How far the gaps move under other child definitions and estimators.
    linear = dict(spec, mtr_smoother="local_linear")
    variants = {
        "children: EITC-qualifying": dict(children="EIC"),
        "children: credit-eligible": dict(children="n24"),
        "children: under 18": dict(children="nu18"),
        "local-linear rates": dict(spec=linear),
        "tail index estimated": dict(spec=dict(spec, pareto_alpha=None)),
    }
    typed = gaps.drop("All tax units", level=1)
    shifts = {"largest gap": typed.abs().max(axis=1)}
    for name, change in variants.items():
        children = change.get("children", "any")
        other = family_fits(
            comparison, years, change.get("spec", spec), children
        )
        other_gaps = family_gaps(
            family_bands(comparison, other),
            family_cells(comparison, years, children),
            labels,
            years,
        )
        shifts[f"largest change, {name}"] = (
            (other_gaps.loc[typed.index] - typed).abs().max(axis=1)
        )
    tables["gap_checks"] = pd.DataFrame(shifts)
    return tables


def implied_eti(fit, gamma=1.0, floor=CONSUMPTION_FLOOR, scale=1.0):
    """
    The elasticity a platform requires at each earnings level if its
    weights are the utility-based weights of ``utility_weights``, from
    the optimality condition with the upper tail included. Not reported
    (NaN) where the smoothed marginal rate is below ``MIN_RATE``.

    ``scale`` multiplies the weights. A value other than one stands for
    a different normalization, such as weights that average one over
    all tax units and not only over those with earnings.
    """
    g, tail = utility_weights(fit, gamma=gamma, floor=floor)
    tail = (1 - fit.F[-1]) * (1 - scale) + scale * tail
    eti = find_eti(fit, scale * g, boundary="inf", tail=tail)
    return np.where(fit.mtr >= MIN_RATE, eti, np.nan)


def belief_figure(etis, labels, reference, upper_pctile=None, y_max=2.5):
    """
    Required elasticities by platform against the range supported by
    the evidence, which is shaded and named in the legend. ``etis``
    maps a label to (fit, elasticity). The zero line is the answer
    under equal weights.
    """
    lower = income_at_pctile(reference, 5)  # below this the ratio is 0/0
    upper = reference.z[-1]
    if upper_pctile is not None:
        upper = income_at_pctile(reference, upper_pctile)
    step = slice(None, None, 10)
    fig = go.Figure()
    fig.add_hrect(
        y0=CREDIBLE_ETI[0],
        y1=CREDIBLE_ETI[1],
        fillcolor="#9bbfd6",
        opacity=0.45,
        line_width=0,
        layer="below",
    )
    fig.add_scatter(
        x=[None],
        y=[None],
        mode="markers",
        name=f"Evidence:<br>{CREDIBLE_ETI[0]:g} to {CREDIBLE_ETI[1]:g}",
        marker=dict(symbol="square", size=16, color="rgba(155,191,214,0.45)"),
    )
    fig.add_scatter(
        x=[lower, upper],
        y=[0, 0],
        mode="lines",
        name="Equal weights,<br>every platform",
        line=dict(color="#22303c", width=3),
    )
    for label in labels:
        fit, eti = etis[label]
        show = (fit.z >= lower) & (fit.z <= upper)
        fig.add_scatter(
            x=fit.z[show][step],
            y=eti[show][step],
            mode="lines",
            name=PROXIES.get(label, label),
            line=_candidate_line(label),
        )
    for p in (50, 90, 99):
        cutoff = income_at_pctile(reference, p)
        if cutoff > upper:
            continue
        fig.add_vline(
            x=cutoff,
            line_color="#636b74",
            line_dash="dash",
            line_width=1.3,
            layer="below",
        )
        fig.add_annotation(
            x=cutoff,
            y=1,
            yref="paper",
            text=f"P{p:g}",
            xanchor="right" if p == upper_pctile else "center",
            yanchor="bottom",
            showarrow=False,
            font_size=16,
        )
    fig.update_layout(
        template="plotly_white",
        font=dict(size=18),
        width=800,
        height=440 if upper_pctile is None else 400,
        margin=dict(l=85, r=30, t=36, b=65),
        xaxis_title="Annual earnings ($)",
        yaxis_title="Required elasticity",
        legend=dict(title_text="", font_size=16, x=1.02, y=1),
    )
    fig.update_xaxes(
        range=[0, upper],
        tickformat=",d",
        dtick=200_000 if upper_pctile is None else 25_000,
    )
    fig.update_yaxes(range=[-0.08 * y_max, y_max], tickformat=".1f")
    return fig


def belief_tail_figure(variants, labels, reference, y_max=2.5):
    """
    Required elasticities by election under each imposed tail index.
    ``variants`` maps a tail index to a list of (fit, elasticity).
    """
    dashes = dict(zip(sorted(variants), ("dot", "solid", "dash")))
    fig, panels = _election_grid(labels, shared_xaxes=True)
    lower = income_at_pctile(reference, 5)
    step = slice(None, None, 10)
    for pair, (row, col) in panels:
        for republican, i in enumerate(pair):
            for alpha, fits in variants.items():
                fit, eti = fits[i]
                show = fit.z >= lower
                fig.add_scatter(
                    x=fit.z[show][step],
                    y=eti[show][step],
                    mode="lines",
                    line=dict(
                        color=PARTY_COLORS[bool(republican)],
                        dash=dashes[alpha],
                        width=3 if dashes[alpha] == "solid" else 2,
                    ),
                    showlegend=False,
                    row=row,
                    col=col,
                )
    for republican, name in enumerate(["Democratic", "Republican"]):
        fig.add_scatter(
            x=[None],
            y=[None],
            mode="lines",
            name=f"{name} candidate",
            line=dict(color=PARTY_COLORS[bool(republican)], width=3),
        )
    for alpha, dash in dashes.items():
        fig.add_scatter(
            x=[None],
            y=[None],
            mode="lines",
            name=f"Tail index {alpha:g}",
            line=dict(color="#636b74", dash=dash, width=2.4),
        )
    fig.add_hrect(
        y0=CREDIBLE_ETI[0],
        y1=CREDIBLE_ETI[1],
        fillcolor="#9bbfd6",
        opacity=0.45,
        line_width=0,
        layer="below",
    )
    for p in (50, 90, 99):
        fig.add_vline(
            x=income_at_pctile(reference, p),
            line_color="#636b74",
            line_dash="dash",
            line_width=1.2,
            layer="below",
        )
    fig.update_xaxes(
        range=[0, reference.z[-1]],
        tickvals=[0, 250_000, 500_000, 750_000, 1_000_000],
        ticktext=["0", "250,000", "500,000", "750,000", "1m"],
        tickangle=0,
    )
    fig.update_xaxes(title_text="Annual earnings ($)", row=2)
    fig.update_yaxes(tickformat=".1f", range=[0, y_max])
    fig.update_yaxes(title_text="Required elasticity", col=1)
    return fig


def belief_table(comparison, etis, pctiles=(25, 50, 75, 90, 99)):
    """
    Required elasticities at percentiles of each platform's own-year
    earnings and at the top of the grid, with the share of earners at
    earnings where the requirement falls inside ``CREDIBLE_ETI`` and
    the lowest earnings from which it stays inside that range up to
    the top of the grid (blank if it is outside the range there).
    """
    rows = {}
    for label, (fit, eti) in zip(comparison.labels, etis):
        cuts = empirical_pctile(
            fit, pctiles, comparison.income_measure, comparison.weight_var
        )
        row = dict(
            zip([f"P{p}" for p in pctiles], np.interp(cuts, fit.z, eti))
        )
        row[f"${fit.z[-1]:,.0f}"] = eti[-1]
        inside = (eti >= CREDIBLE_ETI[0]) & (eti <= CREDIBLE_ETI[1])
        row["share of earners in range"] = np.trapz(fit.f * inside, fit.z)
        outside = np.flatnonzero(~inside)
        last = outside[-1] if len(outside) else -1
        row["in range from ($)"] = (
            fit.z[last + 1] if last + 1 < len(fit.z) else np.nan
        )
        rows[label] = row
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis(
        "Candidate"
    )


def export_beliefs(comparison, reference, recommended, years, path):
    """
    Beliefs under utility-based weights: the elasticity each platform requires
    if its weights are those of a planner adding up log utilities, so
    that an extra dollar is worth twice as much to a tax unit consuming
    half as much. After-tax income stands in for consumption. Equal
    weights are kept as the reference and require an elasticity of
    exactly zero.

    ``comparison`` is the current specification with its fitted
    percentile ``reference``; ``recommended`` is the same set under
    ``RECOMMENDED``, shown with the other tail indices because the top
    of the figure depends on the density's upper tail. File names start
    with ``eti_log_utility``.

    Returns a dict of tables: required elasticities by specification,
    and checks on the main specification (consumption floors, utility
    curvature, the normalization, and the two benchmarks the method
    must reproduce).
    """
    path = Path(path)
    labels = comparison.labels
    income, weight = comparison.income_measure, comparison.weight_var
    note = (
        "Elasticity at which each platform is optimal under log-utility weights, with after-tax"
        "<br>income as consumption. Equal weights require zero. Curves start at the 5th percentile."
        "<br>"
    )
    main = [(fit, implied_eti(fit)) for fit in comparison.iot]
    views = [(None, "", 2.5), (90, "_bottom90", 6.0)]
    for upper, suffix, y_max in views:
        fig = belief_figure(
            dict(zip(labels, main)), labels, reference, upper, y_max
        )
        cuts = (50, 90, 99) if upper is None else (50, 90)
        _caption(fig, note + _percentile_note(reference, cuts), shift=84)
        fig.write_image(path / f"eti_log_utility{suffix}.png", scale=3)

    # The same under the recommended specification and other tail indices.
    k = years.index(2016)
    data_reference = empirical_reference(comparison.iot[k], comparison)
    densities = {}
    tails = {}
    central = RECOMMENDED["pareto_alpha"]
    for alpha in TAIL_INDICES:
        fits = []
        for year, fit in zip(years, recommended.iot):
            if alpha == central:
                fits.append(fit)
                continue
            if (year, alpha) not in densities:
                densities[year, alpha] = refit(
                    fit, recommended, dist_type="dPln", pareto_alpha=alpha
                )
            fits.append(_with_density(fit, densities[year, alpha]))
        tails[alpha] = [(fit, implied_eti(fit)) for fit in fits]
    for upper, suffix, y_max in views:
        fig = belief_figure(
            dict(zip(labels, tails[central])),
            labels,
            data_reference,
            upper,
            y_max,
        )
        cuts = (50, 90, 99) if upper is None else (50, 90)
        _caption(fig, note + _percentile_note(data_reference, cuts), shift=84)
        fig.write_image(path / f"eti_log_utility{suffix}_rec.png", scale=3)
    fig = belief_tail_figure(tails, labels, data_reference)
    _caption(
        fig,
        "Required elasticity under log-utility weights, recommended specification; only the imposed Pareto index of"
        f"<br>the earnings density changes. Shaded: {CREDIBLE_ETI[0]:g} to {CREDIBLE_ETI[1]:g}. Dashed lines mark P50, P90 and P99 of 2016"
        "<br>positive earnings. " + PROXY_NOTE,
        shift=84,
    )
    fig.write_image(path / "eti_log_utility_tail_rec.png", scale=3)

    specs = {"Current": main}
    for alpha in TAIL_INDICES:
        specs[f"Recommended, tail index {alpha:g}"] = tails[alpha]
    names = ["Specification", "Candidate"]
    table = pd.concat(
        {name: belief_table(comparison, etis) for name, etis in specs.items()},
        names=names,
    )

    # Checks on the main specification.
    def all_units(fit, floor=CONSUMPTION_FLOOR):
        # Mean marginal utility of earners relative to all tax units.
        data = fit.data_original[fit.data_original[weight] > 0]
        m = data[weight] / np.maximum(data.aftertax_income, floor)
        earner = data[income] > 0
        return (m[earner].sum() / data.loc[earner, weight].sum()) / (
            m.sum() / data[weight].sum()
        )

    def own(fit):
        raw = fit.g_z * fit.weight_integrals["g_z"]
        top = fit.eti * fit.z[-1] * fit.f[-1] * fit.mtr[-1] / (1 - fit.mtr[-1])
        return find_eti(fit, raw, boundary="inf", tail=top)

    checks = {
        "Log utility (main)": [e for _, e in main],
        "Own weights (returns the calibrated elasticity)": [
            own(f) for f in comparison.iot
        ],
        "Equal weights (returns zero)": [
            find_eti(f, np.ones_like(f.z), boundary="inf")
            for f in comparison.iot
        ],
        "Weights average one over all tax units": [
            implied_eti(f, scale=all_units(f)) for f in comparison.iot
        ],
    }
    for floor in CONSUMPTION_FLOORS:
        checks[f"Consumption floor ${floor:,}"] = [
            implied_eti(f, floor=floor) for f in comparison.iot
        ]
    for gamma in (0.25, 0.5, 2.0):
        checks[f"Utility curvature {gamma:g}"] = [
            implied_eti(f, gamma=gamma) for f in comparison.iot
        ]
    check_table = pd.concat(
        {
            name: belief_table(comparison, list(zip(comparison.iot, etis)))
            for name, etis in checks.items()
        },
        names=["Variant", "Candidate"],
    )
    return {"log_utility": table, "log_utility_checks": check_table}
