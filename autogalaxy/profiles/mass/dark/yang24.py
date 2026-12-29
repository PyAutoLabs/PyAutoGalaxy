from typing import Tuple

import numpy as np

import autoarray as aa

from autogalaxy.profiles.mass.dark.abstract import DarkProfile
from autogalaxy.profiles.mass.dark.kaplinghat import (
    SMALL_RADIUS_FRACTION,
    _nfw_plus_excess_from,
    _nfw_projected_tail_from,
    _nfw_radial_from,
    _panel_from,
    _radii_from,
    _scalar_from,
    _xp_from,
)
from autogalaxy.profiles.mass.abstract.abstract import MassProfile
from autogalaxy.profiles import validate

# The core excess rho - rho_NFW of the beta = 4 density falls off as (r_c / r)^4 / 4 relative to
# the NFW density; it is integrated out to this many core radii, beyond which it is below ~3e-13
# of the NFW density and is neglected.
CORE_EXCESS_EXTENT = 1.0e3


def _yang24_parameter_ratios_from(tau, xp=np):
    """
    The Yang et al. (2024) fitting functions for how the cored-NFW parameters
    evolve with the dimensionless gravothermal time ``tau = t / t_c``
    (arXiv:2305.16176, Section 2).

    Returns the ratios (rho_s / rho_s0, r_s / r_s0, r_c / r_s0) relative to the
    halo's CDM baseline NFW parameters (rho_s0, r_s0). All three fits are exact
    at ``tau = 0`` (ratios 1, 1, 0), recovering the NFW profile.

    ``sqrt(tau)`` has an infinite derivative at ``tau = 0``; it is evaluated on a safe input and
    then selected (a double-``where``), so the JAX gradient is finite there.
    """
    if xp is np:
        tau = float(tau)

    log_term = xp.log(tau + 0.001) / np.log(0.001)

    is_positive = tau > 0.0
    sqrt_tau = xp.where(is_positive, xp.sqrt(xp.where(is_positive, tau, 1.0)), 0.0)

    rho_s_ratio = (
        2.033
        + 0.7381 * tau
        + 7.264 * tau**5
        - 12.73 * tau**7
        + 9.915 * tau**9
        + (1.0 - 2.033) * log_term
    )
    r_s_ratio = (
        0.7178
        - 0.1026 * tau
        + 0.2474 * tau**2
        - 0.4079 * tau**3
        + (1.0 - 0.7178) * log_term
    )
    r_c_ratio = (
        2.555 * sqrt_tau
        - 3.632 * tau
        + 2.131 * tau**2
        - 1.415 * tau**3
        + 0.4683 * tau**4
    )

    return (
        _scalar_from(rho_s_ratio),
        _scalar_from(r_s_ratio),
        _scalar_from(xp.maximum(r_c_ratio, 0.0)),
    )


def _yang24_density_3d_from(radii, rho_s, r_s, r_c, xp):
    """
    The beta = 4 cored-NFW density of Yang et al. (2024):

        rho(r) = rho_s / [ ((r^4 + r_c^4)^(1/4) / r_s) (1 + r / r_s)^2 ]

    Closed form in any array backend; reduces exactly to NFW as r_c -> 0.
    """
    r = xp.maximum(radii, 1.0e-12)
    r_tilde = (r**4 + r_c**4) ** 0.25
    return rho_s / ((r_tilde / r_s) * (1.0 + r / r_s) ** 2)


def _yang24_radial_from(radii, params, quantity, xp):
    """
    The convergence, radial deflection or potential (``quantity``) of ``YangSIDMSph`` at radii
    ``radii`` (>= 0), for ``params`` = (rho_s, r_s, r_c), the evolved parameters.

    The density is the NFW profile (rho_s, r_s) times r / (r^4 + r_c^4)^(1/4), i.e. NFW plus the
    excess q(r) / r with q(r) = rho_s r_s (1 + r / r_s)^-2 [(1 + (r_c / r)^4)^(-1/4) - 1], which
    falls off as r^-7 and is integrated out to ``CORE_EXCESS_EXTENT`` core radii. Each quantity is
    the analytic NFW value plus ``_excess_projection_from`` (``_nfw_plus_excess_from``). Below
    ``SMALL_RADIUS_FRACTION`` times the core radius they are their small-radius limits (kappa(0),
    kappa(0) r, kappa(0) r^2 / 2), so the deflection and potential are exactly 0 at r = 0 with
    finite JAX gradients. With no core
    (r_c = 0, tau = 0) they are the NFW profile's. Every branch is evaluated on safe inputs and
    then selected (double-``where``).
    """
    rho_s, r_s, r_c = params[0], params[1], params[2]
    kappa_s = rho_s * r_s

    is_cored = r_c > 0.0
    r_c = xp.where(is_cored, r_c, r_s)
    outer_radius = CORE_EXCESS_EXTENT * r_c

    def excess(r):
        return (
            kappa_s / (1.0 + r / r_s) ** 2 * xp.expm1(-0.25 * xp.log1p((r_c / r) ** 4))
        )

    # kappa(0): the cored density through the centre plus the NFW envelope beyond the extent.
    central_convergence = _nfw_projected_tail_from(outer_radius, kappa_s, r_s, xp)
    v_max = xp.arcsinh(xp.asarray(CORE_EXCESS_EXTENT))
    for v, weight in (_panel_from(0.0, 1.0, xp), _panel_from(1.0, v_max, xp)):
        r = r_c * xp.sinh(v)
        central_convergence = central_convergence + 2.0 * xp.sum(
            _yang24_density_3d_from(r, rho_s, r_s, r_c, xp) * r_c * xp.cosh(v) * weight
        )

    switch = SMALL_RADIUS_FRACTION * r_c
    is_small = radii < switch
    radii_safe = xp.where(is_small, switch, radii)

    cored = _nfw_plus_excess_from(
        radii=radii_safe,
        kappa_s=kappa_s,
        scale_radius=r_s,
        excess_func=excess,
        core_scale=r_c,
        outer_radius=outer_radius,
        quantity=quantity,
        xp=xp,
    )

    if quantity == "convergence":
        small = central_convergence
    elif quantity == "deflection":
        small = central_convergence * radii
    else:
        small = 0.5 * central_convergence * radii**2

    return xp.where(
        is_cored,
        xp.where(is_small, small, cored),
        _nfw_radial_from(radii, kappa_s, r_s, quantity, xp),
    )


class YangSIDMSph(MassProfile, DarkProfile):
    r"""
    Spherical SIDM halo following the parametric gravothermal-evolution model of
    Yang, Nadler, Yu & Zhong (2024), arXiv:2305.16176.

    The density is the beta = 4 cored-NFW form

    .. math::
        \rho(r) = \frac{\rho_s}{\left[(r^4 + r_c^4)^{1/4} / r_s\right]
                  \left(1 + r / r_s\right)^2}

    whose parameters :math:`(\rho_s, r_s, r_c)` evolve along the universal
    gravothermal sequence as a function of the dimensionless time
    :math:`\tau = t / t_c`, via the Yang et al. (2024) fitting functions. At
    ``tau = 0`` the profile is exactly the NFW profile of the halo's CDM
    baseline ``(kappa_s, scale_radius)``; as ``tau`` grows the halo first forms
    a core (core expansion) and then contracts towards core collapse.

    The fits are calibrated for ``tau`` in [0, 1]; input values are truncated
    into that range, following the truncation applied in Yang et al. (2024)
    for deep collapse.

    Parameters
    ----------
    centre
        The (y,x) arc-second coordinates of the profile centre.
    kappa_s
        The overall normalization of the CDM baseline NFW halo
        (rho_s0 * scale_radius / critical surface density).
    scale_radius
        The arc-second scale radius r_s0 of the CDM baseline NFW halo.
    tau
        The dimensionless gravothermal evolution time t / t_c, where t_c is the
        halo's core-collapse timescale. Use `YangSIDMMCRLudlowSph` to compute
        ``tau`` from physical inputs (cross section, halo age and mass).

    Notes
    -----
    The convergence, deflections and potential are the analytic NFW values plus the projection of
    the core excess, by fixed Gauss-Legendre quadrature (``_yang24_radial_from``), so they trace
    under JAX (``jax.jit`` / ``jax.grad``) for ``xp=jax.numpy``, and so does the constructor: the
    profile can be built from a traced ``tau`` inside a JAX model fit. At the centre it follows
    the centre convention of PyAutoGalaxy#769: the deflection is 0 at r = 0 and, when the profile
    is cored, goes linearly to 0 next to it (alpha = kappa(0) r).
    """

    # Below this fraction of the core radius the convergence, deflection and potential are their
    # small-radius limits (see `_yang24_radial_from`).
    SMALL_RADIUS_FRACTION = SMALL_RADIUS_FRACTION

    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        kappa_s: float = 0.05,
        scale_radius: float = 1.0,
        tau: float = 0.0,
    ):
        super().__init__(centre=centre, ell_comps=(0.0, 0.0))

        self.kappa_s = kappa_s
        validate.validate_scale_radius(scale_radius=scale_radius)
        self.scale_radius = scale_radius

        xp = _xp_from(kappa_s, scale_radius, tau)

        self.tau = _scalar_from(xp.clip(tau, 0.0, 1.0))

        rho_s_ratio, r_s_ratio, r_c_ratio = _yang24_parameter_ratios_from(
            tau=self.tau, xp=xp
        )

        self.rho_s_evolved = rho_s_ratio * kappa_s / scale_radius
        self.scale_radius_evolved = r_s_ratio * scale_radius
        self.core_radius_evolved = r_c_ratio * scale_radius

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
            self.rho_s_evolved,
            self.scale_radius_evolved,
            self.core_radius_evolved,
        )

    def _density_3d_from_radius(self, radii):
        return self.density_3d_func(np.asarray(radii, dtype=float))

    def density_3d_func(self, r, xp=np):
        radii = r.array if hasattr(r, "array") else r
        return _yang24_density_3d_from(xp.asarray(radii), *self._radial_params, xp=xp)

    def convergence_func(self, grid_radius, xp=np):
        radii, is_scalar = _radii_from(grid_radius, xp)
        convergence = _yang24_radial_from(radii, self._radial_params, "convergence", xp)
        return convergence[0] if is_scalar else convergence

    @aa.over_sample
    @aa.decorators.to_array
    @aa.decorators.transform
    def convergence_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        radius, _ = self._safe_radial_grid_from(grid=grid, xp=xp)
        return _yang24_radial_from(radius, self._radial_params, "convergence", xp)

    def _central_convergence(self):
        """The (finite) convergence at the centre of the cored profile."""
        return float(self.convergence_func(np.array([0.0]))[0])

    def radial_deflection_from_radius(self, radius):
        """
        The radial deflection alpha(r) = (2 / r) int_0^r kappa(r') r' dr' at one radius (NumPy).

        The profile is cored, so alpha(r) = kappa(0) r + O(r^3) at small radii. Below
        ``SMALL_RADIUS_FRACTION`` times the core radius that limit is used, which is continuous
        with the full expression above it (their relative difference there is ~1e-12), so alpha
        goes linearly to 0 (PyAutoGalaxy#774). It is exactly 0 at r = 0. Without a core (NFW) the
        NFW deflection is used, which goes to 0 like r ln(1 / r).
        """
        return float(
            _yang24_radial_from(
                np.array([float(radius)]), self._radial_params, "deflection", np
            )[0]
        )

    @staticmethod
    def radial_deflection_from(r, params, xp):
        """
        The radial deflection at radii ``r`` for ``params`` = (rho_s, r_s, r_c), the evolved
        parameters, for ``vmapped_deflections_from``. The same calculation as
        ``deflections_yx_2d_from``.
        """
        return _yang24_radial_from(xp.asarray(r), params, "deflection", xp)

    @aa.decorators.to_vector_yx
    @aa.decorators.transform
    def deflections_yx_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        radius, radius_safe = self._safe_radial_grid_from(grid=grid, xp=xp)
        deflection_r = _yang24_radial_from(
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
        return _yang24_radial_from(radius, self._radial_params, "potential", xp)
