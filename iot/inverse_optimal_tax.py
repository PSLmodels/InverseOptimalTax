import numpy as np
import pandas as pd
import scipy.stats as st
import scipy
import scipy.integrate
import scipy.special
from statsmodels.nonparametric.kernel_regression import KernelReg
from scipy.interpolate import UnivariateSpline
from scipy.linalg import lstsq


class IOT:
    """
    Computes social welfare weights across the income distribution given
    data, tax policy parameters, and behavioral parameters.

    Args:
        data (Pandas DataFrame): micro data representing tax payers.
            Must include the following columns: income_measure,
            weight_var, mtr
        income_measure (str): name of income measure from data to use
        weight_var (str): name of weight measure from data to use
        eti (scalar or dict): compensated elasticity of taxable income
            w.r.t. the marginal tax rate. If a dict, must have keys
            ``knot_points`` and ``eti_values`` with equal-length lists.
        dist_type (None or str): type of distribution to use if
            parametric; if None, then non-parametric bin weights.
            "dPln" is the double-Pareto log-normal, which adds a
            power-law lower tail to "Pln"
        kde_bw (scalar or None): bandwidth for KDE estimation
        mtr_smoother (str): method used to smooth the mtr function:
            "kreg" (equal-width bins over the full earnings range,
            unweighted kernel regression with one bandwidth),
            "local_linear" (dollar-width bins of positive earners,
            population-weighted, bandwidth may vary with earnings; see
            ``local_linear_mtr``), "local_quadratic" (the same with a
            local-quadratic fit) or "HSV"
        mtr_smooth_param (scalar or array_like): number of bins for
            "kreg"; bin width in dollars, or bin edges, for
            "local_linear"
        kreg_bw (array_like or dict): bandwidth in dollars. For
            "local_linear" a dict with keys ``floor``, ``slope`` and
            ``cap`` gives a bandwidth of slope * z held between floor
            and cap
        pareto_alpha (None or scalar): for "dPln", impose this Pareto
            index on the upper tail instead of estimating it. Use when
            the data cannot identify the tail (top-coded survey data)
    """

    def __init__(
        self,
        data,
        income_measure="e00200",
        weight_var="s006",
        eti=0.25,
        dist_type="log_normal",
        kde_bw=None,
        mtr_smoother="kreg",
        mtr_smooth_param=1000,
        kreg_bw=[120_000],
        pareto_alpha=None,
    ):
        # keep the original data intact
        self.data_original = data.copy()
        # clean data based on upper and lower bounds
        # data = data[
        #     (data[income_measure] >= lower_bound)
        #     & (data[income_measure] <= upper_bound)
        # ]
        # Get income distribution
        self.z, self.F, self.f, self.f_prime = self.compute_income_dist(
            data, income_measure, weight_var, dist_type, kde_bw, pareto_alpha
        )
        # see if eti is a scalar
        if isinstance(eti, (int, float)):
            self.eti = eti
        else:  # if not, then it should be a dict with keys containing lists as values
            # check that same number of ETI values as knot points
            assert len(eti["knot_points"]) == len(eti["eti_values"])
            # want to interpolate across income distribution with knot points
            # NOTE: the spline extrapolates (linearly for k=1, cubically
            # for k=3) outside the range of knot_points; values are not
            # clipped, so verify the fitted eti is sensible at the
            # extremes of the income grid
            if len(eti["knot_points"]) > 3:
                spline_order = 3
            else:
                spline_order = 1
            eti_spl = UnivariateSpline(
                eti["knot_points"], eti["eti_values"], k=spline_order, s=0
            )
            self.eti = eti_spl(self.z)
        # compute marginal tax rate schedule
        self.mtr, self.mtr_prime = self.compute_mtr_dist(
            data,
            weight_var,
            income_measure,
            mtr_smoother,
            mtr_smooth_param,
            kreg_bw,
        )
        # compute theta_z, the elasticity of the tax base
        self.theta_z = 1 + ((self.z * self.f_prime) / self.f)
        # compute the social welfare weights
        self.g_z, self.g_z_numerical = self.sw_weights()

    def df(self):
        """
        Return all vector attributes in a DataFrame format.

        Returns:
            df (Pandas DataFrame): DataFrame with all inputs/outputs
                for each income bin
        """
        dict_out = {
            "z": self.z,
            "f": self.f,
            "F": self.F,
            "f_prime": self.f_prime,
            "mtr": self.mtr,
            "mtr_prime": self.mtr_prime,
            "theta_z": self.theta_z,
            "g_z": self.g_z,
            "g_z_numerical": self.g_z_numerical,
        }
        df = pd.DataFrame.from_dict(dict_out)
        return df

    def compute_mtr_dist(
        self,
        data,
        weight_var,
        income_measure,
        mtr_smoother,
        mtr_smooth_param,
        kreg_bw,
    ):
        """
        Compute marginal tax rates over the income distribution and
        their derivative.

        Args:
            data (Pandas DataFrame): micro data representing tax payers.
                Must include the following columns: income_measure,
                weight_var, mtr
            weight_var (str): name of weight measure from data to use
            income_measure (str): name of income measure from data to use
            mtr_smoother (str): "kreg", "local_linear",
                "local_quadratic" or "HSV"
            mtr_smooth_param (scalar or array_like): number of bins for
                "kreg"; bin width in dollars, or bin edges, for
                "local_linear"
            kreg_bw (array_like or dict): bandwidth for kernel regression

        Returns:
            tuple:
                * mtr (array_like): mean marginal tax rate for each income bin
                * mtr_prime (array_like): rate of change in marginal tax rates
                    for each income bin
        """

        if mtr_smoother == "kreg":
            bins = mtr_smooth_param  # number of equal-width bins
            data.loc[:, ["z_bin"]] = pd.cut(
                data[income_measure], bins, include_lowest=True
            )
            binned_data = pd.DataFrame(
                data[["mtr", income_measure, "z_bin", weight_var]]
                .groupby(["z_bin"], observed=False)
                .apply(lambda x: wm(x[["mtr", income_measure]], x[weight_var]))
            )
            # make column 0 into two columns
            binned_data[["mtr", income_measure]] = pd.DataFrame(
                binned_data[0].tolist(), index=binned_data.index
            )
            binned_data.drop(columns=0, inplace=True)
            binned_data.reset_index(inplace=True)
            mtr_function = KernelReg(
                binned_data["mtr"].dropna(),
                binned_data[income_measure].dropna(),
                var_type="c",
                reg_type="ll",
                bw=kreg_bw,
            )
            mtr, _ = mtr_function.fit(self.z)
            mtr_prime = np.gradient(mtr, self.z, edge_order=2)
        elif mtr_smoother in ("local_linear", "local_quadratic"):
            mtr = local_linear_mtr(
                data,
                self.z,
                kreg_bw,
                income_measure,
                weight_var,
                bins=mtr_smooth_param,
                degree=1 if mtr_smoother == "local_linear" else 2,
            )
            # Differentiate the fitted curve, so that T'' is the slope of
            # the T' that enters the weights and the band averages.
            mtr_prime = np.gradient(mtr, self.z, edge_order=2)
        elif mtr_smoother == "HSV":
            # estimate the HSV function on mtrs via weighted least squares
            # DATA CLEANING
            # drop rows with missing or inf mtr
            data = data[~data["mtr"].isna()]
            data = data[~data["mtr"].isin([np.inf, -np.inf])]
            # drop if MTR > 100%
            data = data[data["mtr"] < 1]
            # drop rows with missing, inf, or zero income
            data = data[data[income_measure] > 0]
            # drop rows with missing, inf or negative weights
            data = data[~data[weight_var].isna()]
            data = data[~data[weight_var].isin([np.inf, -np.inf])]
            data = data[data[weight_var] > 0]
            # ESTIMATION
            X = np.log(data[income_measure].values)
            X = np.column_stack((np.ones(len(X)), X))
            w = np.array(data[weight_var].values)
            w_sqrt = np.sqrt(w)
            y = np.log(1 - data["mtr"].values)
            X_weighted = X * w_sqrt[:, np.newaxis]
            y_weighted = y * w_sqrt
            coef, _, _, _ = lstsq(X_weighted, y_weighted)
            tau = -coef[1]
            lambda_param = np.exp(coef[0]) / (1 - tau)
            mtr = 1 - lambda_param * (1 - tau) * self.z ** (-tau)
            mtr_prime = lambda_param * tau * (1 - tau) * self.z ** (-tau - 1)
        else:
            print("Please enter a value mtr_smoother method")
            assert False

        return mtr, mtr_prime

    def compute_income_dist(
        self,
        data,
        income_measure,
        weight_var,
        dist_type,
        kde_bw=None,
        pareto_alpha=None,
    ):
        """
        Compute the distribution of income (parametrically or not) from
        the raw data.

        This method computes the probability density function and its
        derivative.

        Args:
            data (Pandas DataFrame): micro data representing tax payers.
                Must include the following columns: income_measure,
                weight_var, mtr
            income_measure (str): name of income measure from data to
                use
            weight_var (str): name of weight measure from data to use
            dist_type (None or str): type of distribution to use if
                parametric, if None, then non-parametric bin weights
            kde_bw (array_like): bandwidth for kernel regression
            pareto_alpha (None or scalar): for "dPln", the imposed
                upper-tail Pareto index (estimated if None)

        Returns:
            tuple:
                * z (array_like): income grid points
                * F (array_like): cumulative distribution function at each z
                * f (array_like): density at each z
                * f_prime (array_like): slope of the density function at each z
        """
        z_line = np.linspace(100, 1000000, 100000)
        # drop zero income observations
        data = data[data[income_measure] > 0]
        if dist_type == "log_normal":
            mu = (
                np.log(data[income_measure]) * data[weight_var]
            ).sum() / data[weight_var].sum()
            sigmasq = (
                (
                    ((np.log(data[income_measure]) - mu) ** 2)
                    * data[weight_var]
                ).values
                / data[weight_var].sum()
            ).sum()
            # F = st.lognorm.cdf(z_line, s=(sigmasq) ** 0.5, scale=np.exp(mu))
            # f = st.lognorm.pdf(z_line, s=(sigmasq) ** 0.5, scale=np.exp(mu))
            # f = f / np.sum(f)
            # f_prime = np.gradient(f, edge_order=2)

            # analytical derivative of lognormal
            sigma = np.sqrt(sigmasq)
            F = (1 / 2) * (
                1
                + scipy.special.erf(
                    (np.log(z_line) - mu) / (np.sqrt(2) * sigma)
                )
            )
            f = (
                (1 / (sigma * np.sqrt(2 * np.pi)))
                * np.exp(-((np.log(z_line) - mu) ** 2) / (2 * sigma**2))
                * (1 / z_line)
            )
            f_prime = (
                -1
                * np.exp(-((np.log(z_line) - mu) ** 2) / (2 * sigma**2))
                * (
                    (np.log(z_line) + sigma**2 - mu)
                    / (z_line**2 * sigma**3 * np.sqrt(2 * np.pi))
                )
            )
        elif dist_type == "kde":
            # uses the original full data for kde estimation
            f_function = st.gaussian_kde(
                data[income_measure],
                # bw_method=kde_bw,
                weights=data[weight_var],
            )
            f = f_function.pdf(z_line)
            # CDF via cumulative trapezoid integration of the density
            # (np.cumsum(f) alone ignores the grid spacing dz)
            F = scipy.integrate.cumulative_trapezoid(f, z_line, initial=0)
            f_prime = np.gradient(f, z_line, edge_order=2)
        elif dist_type == "Pln":

            def mills_ratio(t):
                # R(t) = (1 - Phi(t)) / phi(t), computed with the
                # scaled complementary error function for numerical
                # stability. The naive ratio underflows to 0/0 in the
                # tails, which can zero out the fitted density and
                # poison downstream calculations (theta_z, g_z) with
                # infs/NaNs.
                return np.sqrt(np.pi / 2) * scipy.special.erfcx(t / np.sqrt(2))

            def pln_pdf(y, mu, sigma, alpha):
                x1 = alpha * sigma - (np.log(y) - mu) / sigma
                phi = st.norm.pdf((np.log(y) - mu) / sigma)
                pdf = alpha / y * phi * mills_ratio(x1)
                return pdf

            def neg_weighted_log_likelihood(params, data, weights):
                mu, sigma, alpha = params
                likelihood = np.sum(
                    weights * np.log(pln_pdf(data, mu, sigma, alpha) + 1e-15)
                )
                # 1e-15 to avoid log(0)
                return -likelihood

            def fit_pln(data, weights, initial_guess):
                bounds = [(None, None), (0.01, None), (0.01, None)]
                result = scipy.optimize.minimize(
                    neg_weighted_log_likelihood,
                    initial_guess,
                    args=(data, weights),
                    method="L-BFGS-B",
                    bounds=bounds,
                )
                return result.x

            mu_initial = (
                np.log(data[income_measure]) * data[weight_var]
            ).sum() / data[weight_var].sum()
            sigmasq = (
                (
                    ((np.log(data[income_measure]) - mu_initial) ** 2)
                    * data[weight_var]
                ).values
                / data[weight_var].sum()
            ).sum()
            sigma_initial = np.sqrt(sigmasq)
            # Initial guess for m, sigma, alpha
            initial_guess = np.array([mu_initial, sigma_initial, 1.5])
            mu, sigma, alpha = fit_pln(
                data[income_measure], data[weight_var], initial_guess
            )

            def pln_cdf(y, mu, sigma, alpha):
                x1 = alpha * sigma - (np.log(y) - mu) / sigma
                CDF = st.norm.cdf((np.log(y) - mu) / sigma) - st.norm.pdf(
                    (np.log(y) - mu) / sigma
                ) * mills_ratio(x1)
                return CDF

            def pln_dpdf(y, mu, sigma, alpha):
                x = (np.log(y) - mu) / sigma
                R = mills_ratio(alpha * sigma - x)
                left = (1 + x / sigma) * pln_pdf(y, mu, sigma, alpha)
                right = (
                    alpha
                    * st.norm.pdf(x)
                    * ((alpha * sigma - x) * R - 1)
                    / (sigma * y)
                )
                return -(left + right) / y

            f = pln_pdf(z_line, mu, sigma, alpha)
            F = pln_cdf(z_line, mu, sigma, alpha)
            f_prime = pln_dpdf(z_line, mu, sigma, alpha)
        elif dist_type == "dPln":
            params = fit_dpln(
                data[income_measure], data[weight_var], pareto_alpha
            )
            # keep the estimates: (mu, sigma, alpha, beta)
            self.dist_params = dict(
                zip(["mu", "sigma", "alpha", "beta"], params)
            )
            F, f, f_prime = dpln_dist(z_line, *params)
        else:
            print("Please enter a valid value for dist_type")
            assert False

        return z_line, F, f, f_prime

    def sw_weights(self):
        r"""
        Return the social welfare weights for a given tax policy.

        See Jacobs, Jongen, and Zoutman (2017) and
        Lockwood and Weinzierl (2016) for details.

        .. math::
            g_{z} = 1 + \theta_z \varepsilon^{c}\frac{T'(z)}{1-T'(z)} +
            \varepsilon^{c}\frac{zT''(z)}{(1-T'(z))^{2}}

        Returns:
            tuple:
                * g_z (array_like): social welfare weights via analytical
                    formula
                * g_z_numerical (array_like): social welfare weights via
                    the Lockwood and Weinzierl numerical formula
        """
        g_z = (
            1
            + ((self.theta_z * self.eti * self.mtr) / (1 - self.mtr))
            + ((self.eti * self.z * self.mtr_prime) / (1 - self.mtr) ** 2)
        )
        integral = np.trapz(
            g_z * self.f, self.z
        )  # renormalize to integrate to 1
        g_z = g_z / integral
        # Keep the integrals before rescaling. Multiplying g_z by its
        # integral gives back the weights in units of public funds.
        self.weight_integrals = {"g_z": integral}

        # use Lockwood and Weinzierl formula, which should be equivalent but using numerical differentiation
        bracket_term = (
            1
            - self.F
            - (self.mtr / (1 - self.mtr)) * self.eti * self.z * self.f
        )
        # differentiate wrt z (must pass self.z; np.gradient otherwise
        # assumes unit spacing and scales the result by 1/dz)
        d_dz_bracket = np.gradient(bracket_term, self.z, edge_order=2)
        # d_dz_bracket = np.diff(bracket_term) / np.diff(self.z)
        # d_dz_bracket = np.append(d_dz_bracket, d_dz_bracket[-1])
        g_z_numerical = -(1 / self.f) * d_dz_bracket
        integral = np.trapz(g_z_numerical * self.f, self.z)
        g_z_numerical = g_z_numerical / integral
        self.weight_integrals["g_z_numerical"] = integral

        return g_z, g_z_numerical


def find_eti(iot, g_z=None, eti_0=0.25, boundary="z0", tail=0.0):
    """
    This function solves for the ETI that would result in the
    policy represented via MTRs in IOT being consistent with the
    social welfare function supplied. It solves a first order
    ordinary differential equation.

    .. math::
            \varepsilon'(z)\left[\frac{zT'(z)}{1-T'(z)}\right] + \varepsilon(z)\left[\theta_z  \frac{T'(z)}{1-T'(z)} +\frac{zT''(z)}{(1-T'(z))^2}\right]+ (1-g(z))

    Args:
        iot (IOT): instance of the IOT class
        g_z (None or array_like): vector of social welfare weights
        eti_0 (scalar): guess for ETI at z=0 (used when boundary="z0")
        boundary (str): "z0" to use the initial condition at z=0
            (solves the ODE with eti_0), or "inf" to use the
            transversality condition that
            epsilon(z)*T'(z)/(1-T'(z))*z*f(z) -> 0 as z -> inf.
        tail (scalar): for boundary="inf", the part of the integral
            that lies beyond the income grid, int_{z_max}^inf (1 - g) dF.
            The default of zero drops it. ``utility_weights`` returns
            it for utility-based weights, and for a platform's own
            weights in units of public funds it is
            eti*T'/(1-T')*z*f at z_max.

    Returns:
        eti_beliefs (array-like): vector of ETI beliefs over z
    """
    if g_z is None:
        g_z = iot.g_z

    if boundary == "z0":
        # Original ODE approach with boundary condition at the lowest
        # grid point z_min (so that eti(z_min) = eti_0 exactly).
        # Use cumulative trapezoid integration starting at 0 rather
        # than np.cumsum, which is both less accurate and makes the
        # integrating factor mu(z_min) != 1 (shifting the boundary
        # condition off of eti_0).
        P_z = (
            1 / iot.z
            + iot.f_prime / iot.f
            + iot.mtr_prime / (iot.mtr * (1 - iot.mtr))
        )
        mu_z = np.exp(
            scipy.integrate.cumulative_trapezoid(P_z, iot.z, initial=0)
        )
        Q_z = (g_z - 1) * (1 - iot.mtr) / (iot.mtr * iot.z)
        int_mu_Q = scipy.integrate.cumulative_trapezoid(
            mu_z * Q_z, iot.z, initial=0
        )
        eti_beliefs = (eti_0 + int_mu_Q) / mu_z

    elif boundary == "inf":
        # Transversality condition: eps(z)*T'/(1-T')*z*f -> 0 as z -> inf
        # eps(z) = [(1-T'(z))/T'(z)] * [1/(z*f(z))] * int_z^inf (1 - g(zt)) f(zt) dzt
        # The grid stops at z_max, so int_{z_max}^inf (1-g) f dz has to
        # be supplied through ``tail``. With tail=0 that mass is
        # dropped, which biases the implied eti toward zero as z
        # approaches z_max (passing the model's own raw g_z then fails
        # to return the constant eti used to generate it). The weights
        # must also average to one over the whole fitted density, not
        # only over the grid, or the integral does not vanish at the
        # bottom.
        integrand = (1 - g_z) * iot.f
        # Reverse cumulative integral: int_z^inf = int_0^inf - int_0^z
        # Compute using reverse cumsum of trapezoid contributions
        # Use cumulative_trapezoid from the right
        dz = np.diff(iot.z)
        # Trapezoidal contributions for each interval
        trap_contributions = 0.5 * (integrand[:-1] + integrand[1:]) * dz
        # Reverse cumulative sum to get integral from z to z_max
        rev_cumsum = np.flip(np.cumsum(np.flip(trap_contributions)))
        # At the last point only the mass beyond the grid remains
        tail_integral = np.append(rev_cumsum, 0.0) + tail

        eti_beliefs = (
            ((1 - iot.mtr) / iot.mtr) * (1 / (iot.z * iot.f)) * tail_integral
        )
    else:
        raise ValueError(f"boundary must be 'z0' or 'inf', got '{boundary}'")

    return eti_beliefs


def utility_weights(
    iot,
    gamma=1.0,
    floor=5_000,
    data=None,
    consumption="aftertax_income",
    income_measure="e00200",
    weight_var="s006",
    bw=None,
    bins=1000,
):
    r"""
    Welfare weights of a planner who adds up the utilities of tax units
    with constant relative risk aversion ``gamma``: the marginal utility
    of consumption, averaged at each earnings level and scaled to
    average one over the fitted earnings density,

    .. math::
        g(z) = \frac{E[c^{-\gamma} | z]}{E[c^{-\gamma}]}

    With ``gamma=1`` (log utility) an extra dollar is worth twice as
    much to a tax unit consuming half as much. ``gamma=0`` gives equal
    weights. Without income effects these are generalized welfare
    weights motivated by the utility function, not weights derived
    from it.

    The average is taken over the whole fitted density, including the
    mass below and above the income grid. Above the grid, consumption
    is assumed to rise in proportion to earnings and earnings to follow
    a Pareto tail with the density's local index at z_max.

    Args:
        iot (IOT): instance of the IOT class, for the grid and density
        gamma (scalar): curvature of utility
        floor (scalar): lowest consumption used, in dollars. Reported
            consumption near or below zero would otherwise dominate
            the average marginal utility
        data (None or Pandas DataFrame): micro data with columns
            consumption, income_measure and weight_var. The data
            behind the fit by default
        consumption (str): name of the consumption proxy in data
        income_measure (str): name of income measure from data to use
        weight_var (str): name of weight measure from data to use
        bw (None, scalar, array_like or dict): bandwidth for smoothing
            marginal utility over earnings, see ``bandwidth``. The
            default is 15% of earnings between $2,500 and $120,000
        bins (scalar or array_like): bin width in dollars, or bin edges

    Returns:
        tuple:
            * g_z (array_like): weights on the income grid
            * tail (scalar): int_{z_max}^inf (1 - g) dF, the term
                ``find_eti(boundary="inf")`` needs beyond the grid
    """
    if gamma == 0:
        return np.ones_like(iot.z), 0.0
    if data is None:
        data = iot.data_original
    if bw is None:
        bw = dict(floor=2_500, slope=0.15, cap=120_000)
    marginal = data[[income_measure, weight_var]].assign(
        mtr=np.maximum(data[consumption], floor) ** -gamma
    )
    m = local_linear_mtr(marginal, iot.z, bw, income_measure, weight_var, bins)
    above = 1 - iot.F[-1]
    pareto = iot.z[-1] * iot.f[-1] / above
    m_above = m[-1] * pareto / (pareto + gamma)
    mean = iot.F[0] * m[0] + np.trapz(m * iot.f, iot.z) + above * m_above
    return m / mean, above * (1 - m_above / mean)


def _log_mills(t):
    """Log of the Mills ratio (1 - Phi(t)) / phi(t), stable in both tails."""
    return scipy.special.log_ndtr(-t) - st.norm.logpdf(t)


def _dpln_parts(y, mu, sigma, alpha, beta):
    """
    Log density of log earnings under the double-Pareto log-normal, and
    its slope. The slope is theta_z: it tends to -alpha in the upper
    tail and to beta in the lower tail.
    """
    t = (y - mu) / sigma
    u1, u2 = alpha * sigma - t, beta * sigma + t
    r1, r2 = _log_mills(u1), _log_mills(u2)
    both = np.logaddexp(r1, r2)
    logp = np.log(alpha * beta / (alpha + beta)) + st.norm.logpdf(t) + both
    # with R'(u) = u R(u) - 1 the constants cancel in the ratio
    slope = (-t + u2 * np.exp(r2 - both) - u1 * np.exp(r1 - both)) / sigma
    return logp, slope


def dpln_dist(z, mu, sigma, alpha, beta):
    """
    Double-Pareto log-normal distribution (Reed and Jorgensen 2004):
    log earnings are a normal plus an exponential minus an exponential.
    Earnings then have power-law tails at both ends, with density
    proportional to z**(-alpha - 1) at the top and z**(beta - 1) at
    the bottom.

    Args:
        z (array_like): earnings levels
        mu, sigma (scalar): mean and standard deviation of the normal part
        alpha (scalar): Pareto index of the upper tail
        beta (scalar): power-law index of the lower tail

    Returns:
        tuple: F, f and f_prime at each z
    """
    z = np.asarray(z, dtype=float)
    logp, slope = _dpln_parts(np.log(z), mu, sigma, alpha, beta)
    f = np.exp(logp) / z
    f_prime = f * (slope - 1) / z
    t = (np.log(z) - mu) / sigma
    lphi = st.norm.logpdf(t)
    F = st.norm.cdf(t) - (
        beta * np.exp(lphi + _log_mills(alpha * sigma - t))
        - alpha * np.exp(lphi + _log_mills(beta * sigma + t))
    ) / (alpha + beta)
    return F, f, f_prime


def fit_dpln(z, weights, alpha=None):
    """
    Weighted maximum likelihood for the double-Pareto log-normal.

    Args:
        z (array_like): positive earnings
        weights (array_like): sampling weights
        alpha (None or scalar): impose this upper-tail Pareto index;
            if None it is estimated with the other parameters

    Returns:
        tuple: mu, sigma, alpha, beta
    """
    y = np.log(np.asarray(z, dtype=float))
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    m = np.sum(w * y)
    s = np.sqrt(np.sum(w * (y - m) ** 2))
    free = alpha is None

    def unpack(p):
        return (p[0], p[1], p[3] if free else alpha, p[2])

    def nll(p):
        return -np.sum(w * _dpln_parts(y, *unpack(p))[0])

    # (mu, sigma, beta[, alpha]); the exponential parts absorb some of
    # the spread, so sigma starts below the standard deviation
    starts = [
        [m + 0.3, 0.5 * s, 1.0],
        [m + 0.5, 0.4 * s, 0.8],
        [m, 0.7 * s, 1.5],
    ]
    bounds = [(None, None), (0.05, None), (0.05, 200)]
    if free:
        starts = [p + [a] for p, a in zip(starts, (2.5, 3.0, 2.0))]
        bounds = bounds + [(0.05, 200)]
    best = min(
        (
            scipy.optimize.minimize(nll, p, method="L-BFGS-B", bounds=bounds)
            for p in starts
        ),
        key=lambda r: r.fun,
    )
    return tuple(float(v) for v in unpack(best.x))


def band_weights(iot, cuts):
    r"""
    Average weight within earnings bands, without differentiating the
    rate schedule or the density. Integrating the weight formula over
    [a, b] gives

    .. math::
        \int_a^b g(z) f(z) dz = F(b) - F(a) + A(b) - A(a), \quad
        A(z) = \varepsilon z f(z) \frac{T'(z)}{1 - T'(z)}

    with A equal to zero at zero and in the limit. The bands therefore
    average to exactly one over the whole population. Each band depends
    on the smoothed rates only through their level at its two cuts, so
    place cuts away from statutory thresholds.

    Args:
        iot (IOT): instance of the IOT class
        cuts (array_like): increasing earnings levels on the grid

    Returns:
        tuple:
            * weights (array_like): average weight below the first
                cut, between consecutive cuts and above the last cut
            * mass (array_like): share of the fitted population in
                each band
    """
    cuts = np.asarray(cuts, dtype=float)
    A = iot.eti * iot.z * iot.f * iot.mtr / (1 - iot.mtr)
    A_cut = np.r_[0, np.interp(cuts, iot.z, A), 0]
    F_cut = np.r_[0, np.interp(cuts, iot.z, iot.F), 1]
    mass = np.diff(F_cut)
    return (mass + np.diff(A_cut)) / mass, mass


def bin_mtrs(data, income_measure="e00200", weight_var="s006", bins=1000):
    """
    Weighted average marginal tax rate by earnings bin.

    Only tax units with positive earnings enter, matching the sample
    behind the fitted earnings density. Bin edges are in dollars and do
    not depend on the largest earnings value in the file, so the same
    bins apply to every policy and year.

    Args:
        data (Pandas DataFrame): micro data with columns income_measure,
            weight_var and mtr
        income_measure (str): name of income measure from data to use
        weight_var (str): name of weight measure from data to use
        bins (scalar or array_like): bin width in dollars, or bin edges

    Returns:
        Pandas DataFrame: one row per nonempty bin with the weighted
            mean earnings ``z`` and rate ``mtr``, the summed weight
            ``weight``, the record count ``n`` and the standard error
            ``se`` of the mean rate (records treated as independent)
    """
    data = data[(data[income_measure] > 0) & (data[weight_var] > 0)]
    z = data[income_measure].to_numpy(dtype=float)
    w = data[weight_var].to_numpy(dtype=float)
    y = data["mtr"].to_numpy(dtype=float)
    if np.ndim(bins) == 0:
        idx = np.floor_divide(z, bins).astype(int)
    else:
        idx = np.digitize(z, np.asarray(bins, dtype=float))
    _, idx = np.unique(idx, return_inverse=True)
    weight = np.bincount(idx, w)
    mtr = np.bincount(idx, w * y) / weight
    se = np.sqrt(np.bincount(idx, (w * (y - mtr[idx])) ** 2)) / weight
    return pd.DataFrame(
        {
            "z": np.bincount(idx, w * z) / weight,
            "mtr": mtr,
            "weight": weight,
            "n": np.bincount(idx),
            "se": se,
        }
    )


def bandwidth(z, bw):
    """
    Kernel bandwidth in dollars at each earnings level z.

    Args:
        z (array_like): earnings levels
        bw (scalar, array_like or dict): one bandwidth for every z, or
            a dict with keys ``floor``, ``slope`` and ``cap`` for a
            bandwidth of ``slope * z`` held between ``floor`` and ``cap``

    Returns:
        array_like: bandwidth at each z
    """
    z = np.asarray(z, dtype=float)
    if not isinstance(bw, dict):
        return np.full_like(z, np.ravel(bw)[0])
    # min(max(floor, slope * z), cap) with rounded corners. A kink in
    # the bandwidth would put a jump in T''(z), and so in the weights.
    h = (bw["floor"] ** 4 + (bw["slope"] * z) ** 4) ** 0.25
    return h / (1 + (h / bw["cap"]) ** 4) ** 0.25


def local_linear_mtr(
    data,
    z_eval,
    bw,
    income_measure="e00200",
    weight_var="s006",
    bins=1000,
    degree=1,
):
    """
    Population-weighted local-polynomial fit of marginal tax rates
    (local linear by default).

    Rates are first averaged within the dollar bins of ``bin_mtrs``.
    Each bin then counts in proportion to the tax units it represents,
    so the fit approximates a weighted local-linear regression on the
    micro data and sparse bins in the upper tail carry little weight.
    The Gaussian kernel bandwidth is set at the evaluation point and
    may rise with earnings (see ``bandwidth``): a few thousand dollars
    resolves the EITC range, where records are dense, while the upper
    tail needs far more smoothing.

    Args:
        data (Pandas DataFrame): micro data with columns income_measure,
            weight_var and mtr
        z_eval (array_like): earnings levels at which to evaluate
        bw (scalar, array_like or dict): bandwidth, see ``bandwidth``
        income_measure (str): name of income measure from data to use
        weight_var (str): name of weight measure from data to use
        bins (scalar or array_like): bin width in dollars, or bin edges
        degree (int): 1 for a local-linear fit, 2 for local quadratic.
            At the same bandwidth the quadratic fit flattens peaks and
            troughs less (the EITC phase-in), with more noise where
            records are sparse

    Returns:
        array_like: fitted marginal tax rate at each z_eval
    """
    if degree not in (1, 2):
        raise ValueError(f"degree must be 1 or 2, got {degree}")
    binned = bin_mtrs(data, income_measure, weight_var, bins)
    x, y, w = (binned[c].to_numpy() for c in ["z", "mtr", "weight"])
    z_eval = np.asarray(z_eval, dtype=float)
    h = bandwidth(z_eval, bw)
    fit = np.empty_like(z_eval)
    for i in range(0, len(z_eval), 2000):  # limit memory use
        d = x - z_eval[i : i + 2000, None]
        k = w * np.exp(-0.5 * (d / h[i : i + 2000, None]) ** 2)
        if degree == 1:
            s0, s1, s2 = k.sum(1), (k * d).sum(1), (k * d**2).sum(1)
            t0, t1 = k @ y, (k * d) @ y
            fit[i : i + 2000] = (s2 * t0 - s1 * t1) / (s0 * s2 - s1**2)
            continue
        # Weighted least squares on (1, u, u^2), with distances u in
        # bandwidths so the normal equations stay well conditioned.
        u = d / h[i : i + 2000, None]
        s = [(k * u**p).sum(1) for p in range(5)]
        lhs = np.stack(
            [np.stack([s[r + c] for c in range(3)], -1) for r in range(3)], -2
        )
        rhs = np.stack([(k * u**p) @ y for p in range(3)], -1)
        fit[i : i + 2000] = np.linalg.solve(lhs, rhs[..., None])[:, 0, 0]
    return fit


def wm(value, weight):
    """
    Weighted mean function that allows for zero division

    Args:
        value (array_like): values to be averaged
        weight (array_like): weights for each value

    Returns:
        scalar: weighted average
    """
    try:
        return np.average(value, weights=weight, axis=0)
    except ZeroDivisionError:
        return [np.nan, np.nan]
