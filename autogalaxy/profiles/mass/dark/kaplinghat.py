import functools
from typing import Tuple

import numpy as np

import autoarray as aa

from autogalaxy.profiles.mass.dark.abstract import (
    DarkProfile,
    SCALE_RADIUS_SERIES_WINDOW,
    coord_func_f_from,
    coord_func_g_series_from,
    nfw_h_over_x_from,
)
from autogalaxy.profiles.mass.dark.nfw import NFWSph
from autogalaxy.profiles.mass.abstract.abstract import MassProfile
from autogalaxy.profiles import validate

# Below this fraction of the core scale (the isothermal radius here, the core radius for Yang et al.
# 2024) the convergence, deflection and potential of a cored SIDM halo are their small-radius
# limits kappa(0), kappa(0) r and kappa(0) r^2 / 2. Their relative difference from the full
# expressions there is ~1e-12, so the switch is continuous (PyAutoGalaxy#774).
SMALL_RADIUS_FRACTION = 1.0e-6

# Gauss-Legendre nodes per integration panel of the projection integrals (four panels per radius).
# Chosen from a sweep against mpmath / composite quadrature over the parameter space
# (PyAutoGalaxy#778): 32 nodes give ~1e-11 for the smooth Yang et al. (2024) density and ~1e-8
# (worst 5e-7) for the Kaplinghat density, whose tabulated Lane-Emden solution is linearly
# interpolated and so has a kink at every table node.
PANEL_NODES = 32

# The first panel of the inner (r < R) integrals puts its nodes at v = v_1 u^3, which removes the
# r ln r end-point singularity of the potential kernel (otherwise GL converges only as N^-4).
_INNER_PANEL_GRADING = 3


def _xp_from(*values):
    """
    numpy, unless any input is a JAX array or tracer: constructors receive no ``xp``, so when a
    free parameter arrives traced (a model fit under ``jax.jit`` / ``jax.grad``) the backend is
    inferred from the values themselves. ``jax`` is only imported if a value is not plainly NumPy.
    """
    for value in values:
        if value is None or isinstance(
            value, (bool, int, float, np.ndarray, np.generic)
        ):
            continue
        try:
            import jax
        except ImportError:
            return np
        if isinstance(value, jax.Array):
            import jax.numpy as jnp

            return jnp
    return np


def _scalar_from(value):
    """A 0-d NumPy array as a NumPy scalar (as the constructors stored before #778), else as is."""
    return value[()] if isinstance(value, np.ndarray) else value


@functools.lru_cache(maxsize=1)
def _isothermal_lane_emden_table():
    from scipy.integrate import solve_ivp

    x_min = 1.0e-5
    x_max = 200.0

    def ode(x, y):
        h, dh_dx, m = y
        density = np.exp(-h)
        return [dh_dx, density - 2.0 * dh_dx / x, x**2 * density]

    h0 = x_min**2 / 6.0
    dh0 = x_min / 3.0
    m0 = x_min**3 / 3.0

    x_eval = np.geomspace(x_min, x_max, 4096)
    sol = solve_ivp(
        ode,
        (x_min, x_max),
        (h0, dh0, m0),
        t_eval=x_eval,
        rtol=1.0e-9,
        atol=1.0e-11,
    )

    if not sol.success:
        raise RuntimeError("Could not tabulate the isothermal Lane-Emden solution.")

    return sol.t, sol.y[0], sol.y[2]


@functools.lru_cache(maxsize=1)
def _lane_emden_matching_table():
    """
    The ratio M_iso(x) / (4 pi rho_iso(x) r^3) = m(x) e^h(x) / x^3 at the Lane-Emden table nodes,
    and the index of its maximum (x ~ 22.5). It rises from 1/3 at the centre to ~1.26 there and
    then falls to ~0.935 at the end of the table, so the density-and-mass matching equation has
    exactly one root on the rising branch for any target below the end value.
    """
    x_table, h_table, m_table = _isothermal_lane_emden_table()
    ratio = m_table * np.exp(h_table) / x_table**3
    return ratio, int(np.argmax(ratio))


def _interp_lane_emden_xp(x, xp):
    """
    h(x) of the Lane-Emden table, linearly interpolated in x and held at its end values outside
    it, as ``xp.interp`` does. The table nodes are uniform in ln x, so the segment of each x is
    found directly from its logarithm instead of by a search, which is several times faster
    under JAX (the integrals evaluate this at 128 nodes per radius).
    """
    x_table, h_table, _ = _isothermal_lane_emden_table()
    log_step = np.log(x_table[-1] / x_table[0]) / (x_table.size - 1)

    index = xp.floor(xp.log(x / x_table[0]) / log_step)
    index = xp.clip(index, 0, x_table.size - 2).astype(int)

    x_t = xp.asarray(x_table)
    h_t = xp.asarray(h_table)
    x_low = x_t[index]
    x_high = x_t[index + 1]
    weight = xp.clip((x - x_low) / (x_high - x_low), 0.0, 1.0)
    h_low = h_t[index]

    return h_low + weight * (h_t[index + 1] - h_low)


def _nfw_density_from(r, kappa_s, scale_radius, xp=np):
    x = xp.maximum(r / scale_radius, 1.0e-12)
    return (kappa_s / scale_radius) / (x * (1.0 + x) ** 2)


def _nfw_mass_3d_within_radius_from(r, kappa_s, scale_radius, xp=np):
    x = xp.maximum(r / scale_radius, 1.0e-12)
    x_series = xp.minimum(x, 1.0e-4)
    x_closed = xp.maximum(x, 1.0e-4)
    mass_factor = xp.where(
        x < 1.0e-4,
        0.5 * x_series**2 - (2.0 / 3.0) * x_series**3,
        xp.log1p(x_closed) - x_closed / (1.0 + x_closed),
    )
    return 4.0 * np.pi * (kappa_s / scale_radius) * scale_radius**3 * mass_factor


def _bisected_root_from(func, lower, upper, xp, iterations=64):
    """
    The root of an increasing scalar function on ``[lower, upper]`` by a fixed number of bisection
    steps, traceable by JAX.

    64 halvings shrink any bracket used here below one unit in the last place, so the root is
    exact in float64. Bisection has no derivative, so under JAX the converged root is held
    constant (``stop_gradient``) and one Newton step is taken from it: its value moves by at most
    round-off, and its gradient is the implicit-function gradient -(df/dp) / (df/dx) of the root
    with respect to whatever ``func`` closes over.
    """
    if xp is np:
        for _ in range(iterations):
            middle = 0.5 * (lower + upper)
            below = func(middle) < 0.0
            lower = np.where(below, middle, lower)
            upper = np.where(below, upper, middle)
        return 0.5 * (lower + upper)

    import jax

    lower = xp.asarray(lower, dtype=xp.result_type(float))
    upper = xp.asarray(upper, dtype=lower.dtype)

    def body(_, bracket):
        low, high = bracket
        middle = 0.5 * (low + high)
        below = func(middle) < 0.0
        return xp.where(below, middle, low), xp.where(below, high, middle)

    lower, upper = jax.lax.fori_loop(0, iterations, body, (lower, upper))
    root = jax.lax.stop_gradient(0.5 * (lower + upper))
    value, slope = jax.jvp(func, (root,), (xp.ones_like(root),))
    return root - value / slope


def _lane_emden_matching_x_from(target, xp=np):
    """
    The dimensionless interaction radius x_1 = r_1 / r_iso at which the isothermal core has the
    given ratio M(r_1) / (4 pi rho(r_1) r_1^3), on the linearly interpolated Lane-Emden table.

    Targets at or below the table's first ratio give its first node, and targets at or above its
    last ratio give its last node (x = 200), as before (PyAutoGalaxy#778 keeps these clamps).
    Between them the root is unique and lies on the rising branch, which is bisected in ln x.
    """
    x_table, h_table, m_table = _isothermal_lane_emden_table()
    ratio, peak = _lane_emden_matching_table()

    x_t = xp.asarray(x_table)
    h_t = xp.asarray(h_table)
    m_t = xp.asarray(m_table)

    # A clamped target is replaced by one with a well-conditioned root before the bisection (a
    # double-``where``): otherwise the bisection would stop at the peak, where the Newton step of
    # ``_bisected_root_from`` divides by a vanishing slope.
    is_below = target <= ratio[0]
    is_above = target >= ratio[-1]
    target_safe = xp.where(is_below | is_above, 0.5, target)

    def matching(log_x):
        x = xp.exp(log_x)
        return (
            xp.interp(x, x_t, m_t) * xp.exp(xp.interp(x, x_t, h_t)) / x**3 - target_safe
        )

    log_x = _bisected_root_from(
        func=matching,
        lower=np.log(x_table[0]) + 0.0 * target_safe,
        upper=np.log(x_table[peak]) + 0.0 * target_safe,
        xp=xp,
    )

    return xp.where(
        is_below,
        x_table[0],
        xp.where(is_above, x_table[-1], xp.exp(log_x)),
    )


def _matched_isothermal_parameters_from(
    interaction_radius, kappa_s, scale_radius, xp=np
):
    """
    The central density and isothermal radius of the isothermal core matched to the NFW envelope
    in density and enclosed mass at ``interaction_radius`` (Kaplinghat, Tulin & Yu 2016).

    An ``interaction_radius`` of zero has no core: the central density is then infinite and the
    isothermal radius zero. The matching is evaluated on a safe radius first and then selected (a
    double-``where``), so both values and their JAX gradients are finite for a positive radius.
    """
    is_cored = interaction_radius > 0.0
    radius = xp.where(is_cored, interaction_radius, scale_radius)

    rho_1 = _nfw_density_from(
        r=radius, kappa_s=kappa_s, scale_radius=scale_radius, xp=xp
    )
    mass_1 = _nfw_mass_3d_within_radius_from(
        r=radius, kappa_s=kappa_s, scale_radius=scale_radius, xp=xp
    )

    target = mass_1 / (4.0 * np.pi * rho_1 * radius**3)

    x_1 = _lane_emden_matching_x_from(target=target, xp=xp)

    h_1 = _interp_lane_emden_xp(x_1, xp=xp)
    central_density = rho_1 * xp.exp(h_1)
    isothermal_radius = radius / x_1

    return (
        _scalar_from(xp.where(is_cored, central_density, np.inf)),
        _scalar_from(xp.where(is_cored, isothermal_radius, 0.0)),
    )


def _nfw_radial_deflection_from(r, kappa_s, scale_radius, xp):
    """
    The spherical NFW deflection 4 kappa_s r_s h(x) / x, x = r / r_s, exactly 0 at r = 0 with a
    finite JAX gradient (``nfw_h_over_x_from``).
    """
    return 4.0 * kappa_s * scale_radius * nfw_h_over_x_from(r / scale_radius, xp=xp)


def _nfw_convergence_from(r, kappa_s, scale_radius, xp):
    """
    The spherical NFW convergence 2 kappa_s g(x), g(x) = (1 - f(x)) / (x^2 - 1), x = r / r_s > 0,
    with the series of ``coord_func_g_series_from`` within ``SCALE_RADIUS_SERIES_WINDOW`` of x = 1.
    """
    x = r / scale_radius
    u = (1.0 - x) * (1.0 + x)
    near = xp.abs(u) < SCALE_RADIUS_SERIES_WINDOW
    x_far = xp.where(near, 2.0, x)
    g_far = (1.0 - coord_func_f_from(x_far, xp=xp)) / (x_far**2 - 1.0)
    g_near = coord_func_g_series_from(xp.where(near, u, 0.0))
    return 2.0 * kappa_s * xp.where(near, g_near, g_far)


def _nfw_potential_from(r, kappa_s, scale_radius, xp):
    """
    The spherical NFW potential 2 kappa_s r_s^2 g(x) (``NFWSph.potential_func_sph``), 0 at r = 0.
    """
    return (
        2.0
        * kappa_s
        * scale_radius**2
        * NFWSph.potential_func_sph(r / scale_radius, xp=xp)
    )


def _nfw_projected_tail_from(r, kappa_s, scale_radius, xp):
    """
    2 int_r^inf rho_NFW(r') dr', the line-of-sight integral through the centre of an NFW halo
    beyond radius ``r``: 2 kappa_s [ln(1 + 1 / x) - 1 / (1 + x)], x = r / r_s.
    """
    x = r / scale_radius
    return 2.0 * kappa_s * (xp.log1p(1.0 / x) - 1.0 / (1.0 + x))


@functools.lru_cache(maxsize=None)
def _gauss_legendre_unit(total_nodes: int):
    """Gauss-Legendre nodes and weights on [0, 1]."""
    nodes, weights = np.polynomial.legendre.leggauss(total_nodes)
    return 0.5 * (nodes + 1.0), 0.5 * weights


def _panel_from(lower, upper, xp, grading=1):
    """
    The nodes and weights of a ``PANEL_NODES`` Gauss-Legendre rule on ``[lower, upper]`` (arrays
    broadcast against the nodes on the last axis). With ``grading`` > 1 (``lower`` must then be 0)
    the nodes are placed at ``upper * u**grading``, clustering them at 0.
    """
    nodes, weights = _gauss_legendre_unit(PANEL_NODES)
    nodes = xp.asarray(nodes)
    weights = xp.asarray(weights)
    width = upper - lower
    if grading == 1:
        return lower + width * nodes, width * weights
    return (
        upper * nodes**grading,
        upper * grading * nodes ** (grading - 1) * weights,
    )


def _arccosh_of_ratio_from(ratio, xp):
    """arccosh(max(ratio, 1)): 0 for ratio <= 1, with a finite JAX gradient there."""
    above = ratio > 1.0
    return xp.where(above, xp.arccosh(xp.where(above, ratio, 2.0)), 0.0)


def _excess_projection_from(radii, excess_func, core_scale, outer_radius, quantity, xp):
    r"""
    The convergence, deflection or potential (``quantity``) at projected radii ``radii`` (all > 0)
    of a spherical density excess :math:`\Delta\rho(r) = q(r) / r` over an NFW halo that vanishes
    beyond ``outer_radius``, with ``excess_func`` returning :math:`q(r)`.

    With :math:`F(u) = \ln\frac{1 + \sqrt{1 - u^2}}{2} + 1 - \sqrt{1 - u^2}` for :math:`u < 1` and
    :math:`1 - \ln 2 + \ln u` for :math:`u \ge 1` (the potential of a projected shell):

    .. math::

        \Delta\kappa(R) = 2 \int_R^{r_o} \frac{q(r)\,dr}{\sqrt{r^2 - R^2}}, \quad
        \Delta\alpha(R) = \frac{4}{R} \int_0^{r_o} r\,q(r) \left[1 - \sqrt{1 - R^2/r^2}\right] dr,
        \quad
        \Delta\psi(R) = 4 \int_0^{r_o} r\,q(r)\,F(R / r)\,dr,

    with the square roots taken as 0 for :math:`r < R`. The deflection is the excess projected
    mass inside R over :math:`\pi R`, and the potential is the integral of the deflection from 0.

    Each integral is split at :math:`r = R`. On :math:`r < R` the substitution
    :math:`r = r_c \sinh v` (with ``core_scale`` :math:`r_c`) is uniform in r inside the core and
    logarithmic outside it, split at :math:`v = 1` and graded towards 0 in its first panel. On
    :math:`r > R` the substitution :math:`r = R \cosh t` removes the inverse-square-root end point
    (:math:`dr / \sqrt{r^2 - R^2} = dt`, :math:`1 - \sqrt{1 - R^2/r^2} = 1 - \tanh t`), split at
    :math:`r = r_c`. Four ``PANEL_NODES``-point Gauss-Legendre panels in all.
    """
    radii = radii[:, None]
    total = 0.0

    if quantity != "convergence":
        inner_radius = xp.minimum(radii, outer_radius)
        v_max = xp.arcsinh(inner_radius / core_scale)
        v_mid = xp.minimum(v_max, 1.0)

        for v, weight in (
            _panel_from(0.0 * v_mid, v_mid, xp, grading=_INNER_PANEL_GRADING),
            _panel_from(v_mid, v_max, xp),
        ):
            r = core_scale * xp.sinh(v)
            r_q_dr = r * excess_func(r) * core_scale * xp.cosh(v) * weight
            if quantity == "potential":
                r_q_dr = r_q_dr * (1.0 - np.log(2.0) + xp.log(radii / r))
            total = total + xp.sum(r_q_dr, axis=-1)

    t_max = _arccosh_of_ratio_from(outer_radius / radii, xp)
    t_mid = xp.minimum(_arccosh_of_ratio_from(core_scale / radii, xp), t_max)

    for t, weight in (
        _panel_from(0.0 * t_mid, t_mid, xp),
        _panel_from(t_mid, t_max, xp),
    ):
        q_dt = excess_func(radii * xp.cosh(t)) * weight
        if quantity == "deflection":
            # r q (1 - tanh t) dr = R^2 q sinh(t) e^-t dt, and sinh(t) e^-t = -expm1(-2 t) / 2.
            q_dt = -0.5 * radii**2 * xp.expm1(-2.0 * t) * q_dt
        elif quantity == "potential":
            # r q F(1 / cosh t) dr = R^2 q cosh(t) sinh(t) F dt, with
            # F(1 / cosh t) = -ln(1 + e^-2t) + 2 e^-2t / (1 + e^-2t).
            e = xp.exp(-2.0 * t)
            q_dt = (
                0.5
                * radii**2
                * xp.sinh(2.0 * t)
                * (-xp.log1p(e) + 2.0 * e / (1.0 + e))
                * q_dt
            )
        total = total + xp.sum(q_dt, axis=-1)

    if quantity == "convergence":
        return 2.0 * total
    if quantity == "deflection":
        return 4.0 * total / radii[:, 0]
    return 4.0 * total


def _nfw_radial_from(radii, kappa_s, scale_radius, quantity, xp):
    """
    The spherical NFW convergence, deflection or potential (``quantity``) at radii >= 0. The
    convergence is infinite at r = 0, evaluated there on a safe radius (double-``where``).
    """
    if quantity == "deflection":
        return _nfw_radial_deflection_from(radii, kappa_s, scale_radius, xp)
    if quantity == "potential":
        return _nfw_potential_from(radii, kappa_s, scale_radius, xp)
    is_positive = radii > 0.0
    return xp.where(
        is_positive,
        _nfw_convergence_from(
            xp.where(is_positive, radii, scale_radius), kappa_s, scale_radius, xp
        ),
        np.inf,
    )


def _nfw_plus_excess_from(
    radii, kappa_s, scale_radius, excess_func, core_scale, outer_radius, quantity, xp
):
    """
    The NFW ``quantity`` at radii > 0 plus that of a compact excess (``_excess_projection_from``).
    """
    return _nfw_radial_from(
        radii, kappa_s, scale_radius, quantity, xp
    ) + _excess_projection_from(
        radii=radii,
        excess_func=excess_func,
        core_scale=core_scale,
        outer_radius=outer_radius,
        quantity=quantity,
        xp=xp,
    )


def _kaplinghat_density_3d_from_radius(
    radii,
    kappa_s,
    scale_radius,
    interaction_radius,
    central_density,
    isothermal_radius,
    xp,
):
    x_nfw = xp.maximum(radii / scale_radius, 1.0e-12)
    nfw_density = (kappa_s / scale_radius) / (x_nfw * (1.0 + x_nfw) ** 2)

    safe_isothermal_radius = xp.where(isothermal_radius > 0.0, isothermal_radius, 1.0)
    x_iso = xp.maximum(radii / safe_isothermal_radius, 1.0e-5)
    h = _interp_lane_emden_xp(x_iso, xp=xp)
    safe_central_density = xp.where(xp.isfinite(central_density), central_density, 0.0)
    iso_density = safe_central_density * xp.exp(-h)

    use_iso = (
        (interaction_radius > 0.0)
        & (isothermal_radius > 0.0)
        & xp.isfinite(central_density)
        & (radii < interaction_radius)
    )

    return xp.where(use_iso, iso_density, nfw_density)


def _kaplinghat_radial_from(radii, params, quantity, xp):
    """
    The convergence, radial deflection or potential (``quantity``) of ``KaplinghatCoredNFWSph`` at
    radii ``radii`` (>= 0), for ``params`` = (kappa_s, scale_radius, interaction_radius,
    central_density, isothermal_radius).

    The density is NFW plus the compact excess rho_iso - rho_NFW inside the interaction radius, so
    each quantity is the analytic NFW value plus ``_excess_projection_from``. Below
    ``SMALL_RADIUS_FRACTION`` times the isothermal radius they are their small-radius limits
    (kappa(0), kappa(0) r, kappa(0) r^2 / 2, with kappa(0) taken at the switch radius), so the
    deflection and potential are exactly 0 at r = 0 with finite JAX gradients. Without a core
    (interaction radius 0) they are the NFW profile's. Every branch is evaluated on safe inputs
    and then selected (double-``where``).
    """
    kappa_s, scale_radius, interaction_radius, central_density, isothermal_radius = (
        params[0],
        params[1],
        params[2],
        params[3],
        params[4],
    )

    is_cored = (
        (interaction_radius > 0.0)
        & (isothermal_radius > 0.0)
        & xp.isfinite(central_density)
    )
    interaction_radius = xp.where(is_cored, interaction_radius, scale_radius)
    isothermal_radius = xp.where(is_cored, isothermal_radius, scale_radius)
    central_density = xp.where(is_cored, central_density, kappa_s / scale_radius)

    x_min = _isothermal_lane_emden_table()[0][0]

    def excess(r):
        x_iso = xp.maximum(r / isothermal_radius, x_min)
        return (
            r * central_density * xp.exp(-_interp_lane_emden_xp(x_iso, xp=xp))
            - kappa_s / (1.0 + r / scale_radius) ** 2
        )

    switch = SMALL_RADIUS_FRACTION * isothermal_radius
    is_small = radii < switch
    radii_safe = xp.where(is_small, switch, radii)

    cored = _nfw_plus_excess_from(
        radii=radii_safe,
        kappa_s=kappa_s,
        scale_radius=scale_radius,
        excess_func=excess,
        core_scale=isothermal_radius,
        outer_radius=interaction_radius,
        quantity=quantity,
        xp=xp,
    )

    # Below the switch the profile is its small-radius limit, scaled from the switch radius
    # itself (kappa(0) = kappa(switch), alpha / r and psi / r^2 constant), so it is exactly
    # continuous there: the quadrature's ~1e-8 error from the table's kinks would otherwise show
    # as a jump against an independently integrated kappa(0).
    if quantity == "deflection":
        cored = xp.where(is_small, cored * radii / switch, cored)
    elif quantity == "potential":
        cored = xp.where(is_small, cored * (radii / switch) ** 2, cored)

    return xp.where(
        is_cored, cored, _nfw_radial_from(radii, kappa_s, scale_radius, quantity, xp)
    )


def _radii_from(grid_radius, xp):
    """The radii of a radial grid as a 1D array, and whether the input was a scalar."""
    radii = grid_radius.array if hasattr(grid_radius, "array") else grid_radius
    radii = xp.asarray(radii, dtype=xp.result_type(float))
    return xp.atleast_1d(radii), radii.ndim == 0


class KaplinghatCoredNFWSph(MassProfile, DarkProfile):
    r"""
    Spherical SIDM-motivated cored-NFW halo following the Kaplinghat, Tulin
    and Yu (2016) isothermal-Jeans construction.

    The profile is NFW outside ``interaction_radius``. Inside that radius it
    uses the self-gravitating isothermal solution of the spherical Jeans-Poisson
    equation, matched to the NFW envelope in both density and enclosed mass.

    The convergence, deflections and potential are the analytic NFW values plus the projection of
    the compact core excess, by fixed Gauss-Legendre quadrature (``_excess_projection_from``), so
    they trace under JAX (``jax.jit`` / ``jax.grad``) for ``xp=jax.numpy``, and so does the
    constructor (the matching is solved by bisection on the Lane-Emden table): the profile can be
    built from traced parameters inside a JAX model fit. At the centre it follows the centre
    convention of PyAutoGalaxy#769: the deflection is 0 at r = 0 and, when the profile is cored,
    goes linearly to 0 next to it (alpha = kappa(0) r).
    """

    # Below this fraction of the isothermal radius the convergence, deflection and potential are
    # their small-radius limits (see `_kaplinghat_radial_from`).
    SMALL_RADIUS_FRACTION = SMALL_RADIUS_FRACTION

    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        kappa_s: float = 0.05,
        scale_radius: float = 1.0,
        sigma_over_m: float = 1.0,
        t_age: float = 10.0,
        interaction_radius: float = None,
    ):
        super().__init__(centre=centre, ell_comps=(0.0, 0.0))

        self.kappa_s = kappa_s
        validate.validate_scale_radius(scale_radius=scale_radius)
        self.scale_radius = scale_radius
        self.sigma_over_m = sigma_over_m
        self.t_age = t_age

        xp = _xp_from(kappa_s, scale_radius, sigma_over_m, t_age, interaction_radius)

        if interaction_radius is None:
            strength = xp.maximum(sigma_over_m * t_age, 0.0)
            interaction_radius = scale_radius * strength / (100.0 + strength)

        self.interaction_radius = xp.maximum(interaction_radius, 0.0)

        (
            self.central_density,
            self.isothermal_radius,
        ) = _matched_isothermal_parameters_from(
            interaction_radius=self.interaction_radius,
            kappa_s=self.kappa_s,
            scale_radius=self.scale_radius,
            xp=xp,
        )

    def __model_valid__(self, xp=np):
        """
        Whether the `scale_radius` is also one which the constructor accepts (see `EllProfile.__model_valid__`).
        """
        return xp.logical_and(
            super().__model_valid__(xp=xp),
            validate.is_valid_scale_radius(getattr(self, "scale_radius", None), xp=xp),
        )

    @property
    def _radial_params(self):
        return (
            self.kappa_s,
            self.scale_radius,
            self.interaction_radius,
            self.central_density,
            self.isothermal_radius,
        )

    def _density_3d_from_radius(self, radii):
        return self.density_3d_func(np.asarray(radii, dtype=float))

    def density_3d_func(self, r, xp=np):
        radii = r.array if hasattr(r, "array") else r
        return _kaplinghat_density_3d_from_radius(
            xp.asarray(radii), *self._radial_params, xp=xp
        )

    def convergence_func(self, grid_radius, xp=np):
        radii, is_scalar = _radii_from(grid_radius, xp)
        convergence = _kaplinghat_radial_from(
            radii, self._radial_params, "convergence", xp
        )
        return convergence[0] if is_scalar else convergence

    @aa.over_sample
    @aa.decorators.to_array
    @aa.decorators.transform
    def convergence_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        radius, _ = self._safe_radial_grid_from(grid=grid, xp=xp)
        return _kaplinghat_radial_from(radius, self._radial_params, "convergence", xp)

    def _central_convergence(self):
        """The (finite) convergence at the centre of the cored profile."""
        return float(self.convergence_func(np.array([0.0]))[0])

    def radial_deflection_from_radius(self, radius):
        """
        The radial deflection alpha(r) = (2 / r) int_0^r kappa(r') r' dr' at one radius (NumPy).

        The profile is cored, so alpha(r) = kappa(0) r + O(r^3) at small radii. Below
        ``SMALL_RADIUS_FRACTION`` times the isothermal radius that limit is used, which is continuous
        with the full expression above it (their relative difference there is ~1e-12), so alpha
        goes linearly to 0 (PyAutoGalaxy#774). It is exactly 0 at r = 0. Without a core (NFW) the
        NFW deflection is used, which goes to 0 like r ln(1 / r).
        """
        return float(
            _kaplinghat_radial_from(
                np.array([float(radius)]), self._radial_params, "deflection", np
            )[0]
        )

    @staticmethod
    def radial_deflection_from(r, params, xp):
        """
        The radial deflection at radii ``r`` for ``params`` = (kappa_s, scale_radius,
        interaction_radius, central_density, isothermal_radius), for ``vmapped_deflections_from``.
        The same calculation as ``deflections_yx_2d_from``.
        """
        return _kaplinghat_radial_from(xp.asarray(r), params, "deflection", xp)

    @aa.decorators.to_vector_yx
    @aa.decorators.transform
    def deflections_yx_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        radius, radius_safe = self._safe_radial_grid_from(grid=grid, xp=xp)
        deflection_r = _kaplinghat_radial_from(
            radius, self._radial_params, "deflection", xp
        )

        return self._cartesian_grid_via_radial_safe_from(
            grid=grid, radius=deflection_r, radius_safe=radius_safe, xp=xp
        )

    @aa.over_sample
    @aa.decorators.to_array
    @aa.decorators.transform
    def potential_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        radius, _ = self._safe_radial_grid_from(grid=grid, xp=xp)
        return _kaplinghat_radial_from(radius, self._radial_params, "potential", xp)
