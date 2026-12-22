from iot.inverse_optimal_tax import IOT, band_weights
from iot.generate_data import gen_microdata
from iot.constants import CURRENT_YEAR, OUTPUT_LABELS

# import plotly.io as pio
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import pandas as pd


class iot_comparison:
    """
    Uses gen_microdata to generate tax data for each policy and
    uses IOT to generate class instances which can be used
    to compare different tax policies for social welfare analysis

    Args:
        year (int): year for analysis, see
            taxcalc.Calculator.advance_to_year
        baseline_policies (Tax-Calculator Policy object): baseline
            policy upon which reform policies are layered
        policies (list): list of dicts or json files denoting policy
            parameter changes
        labels (list): list of string labels for each policy
        data (str): 'CPS' for Current Population Survey or 'PUF'
            for IRS Public Use File (must have 'puf.csv' in cd)
        compare_default(boolean): True to include default policy
            False to not include default policy
        mtr_wtr (str): name of income source to compute MTR on
        income_measure (str): name of income measure from data to use
        weight_var (str): name of weight measure from data to use
        eti (scalar): compensated elasticity of taxable income
            w.r.t. the marginal tax rate
        bandwidth (scalar): size of income bins in units of income
        lower_bound (scalar): minimum income to consider
        upper_bound (scalar): maximum income to consider
        dist_type (None or str): type of distribution to use if
            parametric, if None, then non-parametric bin weights
        mtr_smoother (None or str): method used to smooth our mtr
            function, if None, then use bin average mtrs
        pareto_alpha (None or scalar): upper-tail Pareto index to
            impose when dist_type is "dPln" (estimated if None)

    Returns:
        iot_comparison class instance
    """

    def __init__(
        self,
        years=[CURRENT_YEAR],
        baseline_policies=[None],
        policies=[],
        labels=[],
        data="CPS",
        compare_default=False,
        mtr_wrt="e00200p",
        income_measure="e00200",
        weight_var="s006",
        eti=0.25,
        bandwidth=1000,
        lower_bound=0,
        upper_bound=500000,
        dist_type="log_normal",
        kde_bw=None,
        mtr_smoother="kreg",
        mtr_smooth_param=1000,
        kreg_bw=[120_000],
        pareto_alpha=None,
    ):
        self.income_measure = income_measure
        self.weight_var = weight_var
        self.upper_bound = upper_bound
        df = []
        self.iot = []
        # inititalize list of dataframes and
        # IOT class objects for each policy
        self.labels = labels
        for i, v in enumerate(policies):
            df.append(
                gen_microdata(
                    year=years[i],
                    data=data,
                    baseline_policy=baseline_policies[i],
                    reform=v,
                    mtr_wrt=mtr_wrt,
                    income_measure=income_measure,
                    weight_var=weight_var,
                )
            )
        # create results for current law policy
        if compare_default:
            df.append(
                gen_microdata(
                    data=data,
                    year=CURRENT_YEAR,
                    mtr_wrt=mtr_wrt,
                    income_measure=income_measure,
                    weight_var=weight_var,
                )
            )
            self.labels.append("Current Law")
            # adds the defaults to the list
        for j in df:
            self.iot.append(
                IOT(
                    j,
                    income_measure=income_measure,
                    weight_var=weight_var,
                    eti=eti,
                    # bandwidth=bandwidth,
                    # lower_bound=lower_bound,
                    # upper_bound=upper_bound,
                    dist_type=dist_type,
                    kde_bw=kde_bw,
                    mtr_smoother=mtr_smoother,
                    mtr_smooth_param=mtr_smooth_param,
                    kreg_bw=kreg_bw,
                    pareto_alpha=pareto_alpha,
                )
            )

    def plot(self, var="g_z", pctiles=(), reference=None, upper_pctile=None):
        """
        Used to plot the attributes of the IOT class objects
        for each policy.
        Args:
            var (str): variable to plot against income
                Variable options are:
                 * 'f' for distribution of income
                 * 'f_prime' for approximate derivative of income distribution
                 * 'mtr' for marginal tax rates
                 * 'mtr_prime' for derivative of marginal tax rate
                 * 'theta_z' for elasticity of the tax base
                 * 'g_z' for social welfare weights

            pctiles: percentiles to mark on the earnings axis.
            reference: IOT fit defining the cutoffs (first fit by default).
            upper_pctile: end the displayed range at this percentile.

        Density and tax base elasticity plots show only the first fit.

        Returns:
            fig (plotly.express figure)
        """
        if var in ["f", "f_prime", "theta_z"]:
            fig = px.line(x=self.iot[0].df().z, y=self.iot[0].df()[var])
            fig.data[0].hovertemplate = (
                OUTPUT_LABELS[self.income_measure]
                + "=%{x:$,.2f}<br>"
                + OUTPUT_LABELS[var]
                + "=%{y:.3f}<extra></extra>"
            )
        else:
            if var == "g_z_numerical":
                start_idx = 10  # numerical approximation not great near 0
            else:
                start_idx = 0
            y = []
            for i in self.iot:
                y.append(i.df()[var][start_idx:])
            # Use SVG for annotated exports. WebGL drops sections of
            # dashed curves on the dense simulation grid.
            fig = px.line(
                x=self.iot[0].df().z[start_idx:],
                y=y,
                render_mode="svg" if len(pctiles) else "auto",
            )
            for j in enumerate(self.labels):
                fig.data[j[0]].name = j[1]
                fig.data[j[0]].hovertemplate = (
                    "Policy="
                    + j[1]
                    + "<br>"
                    + OUTPUT_LABELS[self.income_measure]
                    + "=%{x:$,.2f}<br>"
                    + OUTPUT_LABELS[var]
                    + "=%{y:.3f}<extra></extra>"
                )
            fig.update_layout(legend_title="Policy")
        fig.update_layout(
            xaxis_title=OUTPUT_LABELS[self.income_measure],
            yaxis_title=OUTPUT_LABELS[var],
        )
        if reference is None:
            reference = self.iot[0]
        if upper_pctile is not None:
            upper = income_at_pctile(reference, upper_pctile)
            # Limit the data for y-axis autoscaling. Keep the first point
            # beyond the cutoff so the curves reach the right edge.
            for trace in fig.data:
                stop = np.searchsorted(trace.x, upper) + 1
                trace.x, trace.y = trace.x[:stop], trace.y[:stop]
            fig.update_xaxes(range=[0, upper])
        for p in pctiles:
            if upper_pctile is not None and p > upper_pctile:
                continue
            cutoff = income_at_pctile(reference, p)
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
            )
        return fig

    def SaezFig2(self, DS2011=False, upper_bound=None):
        df = self.iot[0].data_original.copy()
        df.sort_values(by=[self.income_measure], inplace=True)
        df["zm"] = (
            sum(df[self.income_measure] * df[self.weight_var])
            - np.cumsum(df[self.income_measure] * df[self.weight_var])
        ) / (sum(df[self.weight_var]) - np.cumsum(df[self.weight_var]))
        if DS2011:  # Diamond and Saez (2011)
            df["y_var"] = df.zm / (df.zm - df[self.income_measure])
            lower_bound = 0
            y_string = r"$z_m / z$"
        else:  # Saez (2001)
            df["y_var"] = df.zm / df[self.income_measure]
            lower_bound = 10000
            y_string = r"$z_m / z$"
        if upper_bound is None:
            upper_bound = self.upper_bound
        df.drop(df[df[self.income_measure] < lower_bound].index, inplace=True)
        df.drop(df[df[self.income_measure] > upper_bound].index, inplace=True)
        fig = px.line(x=df[self.income_measure], y=df.y_var)
        fig.data[0].hovertemplate = (
            OUTPUT_LABELS[self.income_measure]
            + "=%{x:$,.2f}<br>"
            + y_string
            + "=%{y:.3f}<extra></extra>"
        )
        fig.update_layout(
            xaxis_title=OUTPUT_LABELS[self.income_measure],
            yaxis_title=y_string,
        )
        return fig

    def JJZFig4(self, policy="Current Law", var="g_z", upper_bound=500_000):
        """
        Function to plot a decomposition of the political weights, `g_z`

        Args:
            policy (str): policy to plot
            var (str): variable to plot against income
                Variable options are:
                 * 'g_z' for analytically derived weights
                 * 'g_z_numeric' for numerically derived weights

        Returns:
            fig (plotly.express figure): figure with the decomposition
        """
        k = self.labels.index(policy)
        df = self.iot[k].df()
        if var == "g_z":
            g_weights = df.g_z
        else:
            g_weights = df.g_z_numerical

        # g1 with mtr_prime = 0
        g1 = ((df.theta_z * self.iot[k].eti * df.mtr) / (1 - df.mtr)) + (
            (self.iot[k].eti * df.z * 0) / (1 - df.mtr) ** 2
        )
        # g2 with theta_z = 0
        g2 = ((0 * self.iot[k].eti * df.mtr) / (1 - df.mtr)) + (
            (self.iot[k].eti * df.z * df.mtr_prime) / (1 - df.mtr) ** 2
        )
        plot_df = pd.DataFrame(
            {
                self.income_measure: df.z,
                "Overall Weight": g_weights,
                "Tax Base Elasticity": 1 + g1,
                "Nonconstant MTRs": 1 + g2,
            }
        )

        fig = go.Figure()
        # Baseline at y=1; subsequent fills use "tonexty" to stack additively
        fig.add_trace(
            go.Scatter(
                x=plot_df[self.income_measure],
                y=np.ones(len(plot_df)),
                mode="lines",
                line=dict(color="black", width=1, dash="dash"),
                showlegend=False,
            )
        )
        # Tax Base Elasticity: fills between y=1 (previous trace) and 1+g1
        fig.add_trace(
            go.Scatter(
                x=plot_df[self.income_measure],
                y=plot_df["Tax Base Elasticity"],
                fill="tonexty",
                mode="lines",
                line=dict(width=0),
                fillcolor="rgba(4,40,145,0.5)",
                name="Tax Base Elasticity",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=plot_df[self.income_measure],
                y=np.ones(len(plot_df)),
                mode="lines",
                line=dict(color="black", width=1, dash="dash"),
                showlegend=False,
            )
        )
        # Nonconstant MTRs: fills between 1+g1 (previous trace) and 1+g1+g2
        fig.add_trace(
            go.Scatter(
                x=plot_df[self.income_measure],
                y=plot_df["Nonconstant MTRs"],
                fill="tonexty",
                mode="lines",
                line=dict(width=0),
                fillcolor="rgba(229,0,0,0.5)",
                name="Nonconstant MTRs",
            )
        )
        # Add black line for overall weight
        fig.add_trace(
            go.Scatter(
                x=plot_df[self.income_measure],
                y=plot_df["Overall Weight"],
                mode="lines",
                line=dict(color="black", width=2, dash="solid"),
                name="Overall Weight",
                showlegend=True,
            )
        )
        # # add a line at y=0
        # fig.add_trace(
        #     go.Scatter(
        #         x=[
        #             plot_df[self.income_measure].min(),
        #             plot_df[self.income_measure].max(),
        #         ],
        #         y=[0, 0],
        #         mode="lines",
        #         line=dict(color="black", width=1, dash="dash"),
        #     )
        # )
        fig.update_layout(
            xaxis_title=OUTPUT_LABELS[self.income_measure],
            yaxis_title=r"$g_z$",
        )
        fig.update_xaxes(range=[0, upper_bound])
        return fig

    def pctile_table(self, pctiles=[10, 25, 50, 90, 99], table_format=None):
        """
        Compute g(z) at specified percentiles of the income distribution
        for each candidate policy.

        Args:
            pctiles (list): percentiles at which to evaluate g(z)
                (default: [10, 25, 50, 90, 99])
            table_format (None or str): output format. If None, returns a
                DataFrame. Otherwise saves to disk in the specified format:
                * 'md' for Markdown
                * 'tex' for LaTeX
                * 'excel' for Excel (.xlsx)
                * 'csv' for CSV

        Returns:
            DataFrame or None: DataFrame if table_format is None,
                otherwise saves file to disk and returns None
        """
        rows = []
        for label, iot_obj in zip(self.labels, self.iot):
            row = {"Candidate": label}
            for p in pctiles:
                row[f"{p}th Percentile"] = gz_at_pctile(iot_obj, pctile=p)
            rows.append(row)
        df = pd.DataFrame(rows).set_index("Candidate")

        if table_format is None:
            return df
        elif table_format == "md":
            df.to_markdown("pctile_table.md")
        elif table_format == "tex":
            df.to_latex("pctile_table.tex")
        elif table_format == "excel":
            df.to_excel("pctile_table.xlsx")
        elif table_format == "csv":
            df.to_csv("pctile_table.csv")
        else:
            raise ValueError(
                f"Unknown table_format '{table_format}'. "
                "Choose from: None, 'md', 'tex', 'excel', 'csv'."
            )

    def band_table(self, pctiles=(10, 25, 50, 80, 95, 99), mass=False):
        """
        Average weight within percentile bands of positive earnings for
        each candidate policy, from the integrated weight formula (see
        ``band_weights``). Unlike weights at single percentiles, these
        do not use the slope of the rate schedule or of the density.

        The cuts are percentiles of each policy's own micro data, not
        of the fitted density, so every specification is compared at
        the same earnings levels. The default cuts avoid the 90th
        percentile, which sits at the Social Security taxable maximum.

        Because the cuts come from the data and the averages from the
        fitted density, a band named for 1 percent of the data can hold
        a different share of the fitted density. ``mass=True`` returns
        those fitted shares, which should be reported with the weights.

        Args:
            pctiles (array_like): percentiles separating the bands
            mass (bool): return each band's share of the fitted
                density in place of its average weight

        Returns:
            DataFrame: one row per policy, one column per band
        """
        edges = [0, *pctiles, 100]
        columns = [f"P{a:g}-P{b:g}" for a, b in zip(edges[:-1], edges[1:])]
        rows = {}
        for label, fit in zip(self.labels, self.iot):
            cuts = empirical_pctile(
                fit, pctiles, self.income_measure, self.weight_var
            )
            rows[label] = band_weights(fit, cuts)[int(mass)]
        table = pd.DataFrame.from_dict(rows, orient="index", columns=columns)
        return table.rename_axis("Candidate")


def empirical_pctile(
    iot, pctile=50, income_measure="e00200", weight_var="s006"
):
    """
    Weighted percentile of positive earnings in the micro data behind a
    fit. Unlike ``income_at_pctile`` it does not move with the fitted
    density.

    Args:
        iot (IOT): instance of the IOT class
        pctile (scalar or array_like): percentiles between 0 and 100
        income_measure (str): name of income measure in the data
        weight_var (str): name of weight measure in the data

    Returns:
        scalar or array_like: earnings at each percentile
    """
    data = iot.data_original
    data = data[(data[income_measure] > 0) & (data[weight_var] > 0)]
    data = data.sort_values(income_measure)
    share = data[weight_var].cumsum() / data[weight_var].sum()
    return np.interp(np.asarray(pctile) / 100, share, data[income_measure])


def income_at_pctile(iot, pctile=50):
    """Invert the fitted CDF, rejecting cutoffs outside the income grid."""
    probability = pctile / 100
    if not 0 <= probability <= 1 or not iot.F[0] <= probability <= iot.F[-1]:
        raise ValueError(f"P{pctile} is outside the fitted income grid")
    return float(np.interp(probability, iot.F, iot.z))


def gz_at_pctile(iot, pctile=50):
    """
    Return the political weight g(z) evaluated at the income level
    corresponding to a given percentile of the income distribution.

    Args:
        iot (IOT): instance of the IOT class
        pctile (scalar): percentile of the income distribution at which
            to evaluate g(z), between 0 and 100 (default: 50)

    Returns:
        scalar: g(z) evaluated at the income corresponding to pctile
    """
    z_star = income_at_pctile(iot, pctile)
    return float(np.interp(z_star, iot.z, iot.g_z))
