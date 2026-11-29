import numpy as np
from typing import Tuple

import autoarray as aa

from autogalaxy.profiles.mass.abstract.abstract import MassProfile

# The fixed Gauss-Legendre quadrature of the elliptical deflections and potential (see
# ``PowerLawCore._quadrature_integrals_from``). The integrals over u in [0, 1] are split at
# ``_U_SPLIT``: the inner panel absorbs the (s^2 + u r^2)^{-(gamma - 1) / 2} weight exactly by a change
# of variable (graded by tau = t^_INNER_GRADING), the outer panel is graded geometrically towards
# u = 1, where 1 / (1 - (1 - q^2) u) is near-singular for small q. The node counts and split are from
# the accuracy sweep of PyAutoGalaxy#778 against mpmath: over gamma 1.5 - 2.9, core radius 0 - 1",
# q 0.3 - 1 and r 1e-6" - 100" the deflections are accurate to 1e-12 relative and the potential to
# 1.4e-10; at the extremes gamma 2.95, q 0.05 to 7e-9.
_U_SPLIT = 0.25
_INNER_GRADING = 3
_INNER_NODES = 40
_OUTER_NODES = 24


def _gauss_legendre_unit(total_nodes: int):
    """
    The nodes and weights of a ``total_nodes``-point Gauss-Legendre rule on [0, 1].
    """
    nodes, weights = np.polynomial.legendre.leggauss(total_nodes)
    return 0.5 * (nodes + 1.0), 0.5 * weights


_inner_t, _inner_w = _gauss_legendre_unit(_INNER_NODES)
_INNER_TAU = _inner_t**_INNER_GRADING
_INNER_TAU_WEIGHTS = _INNER_GRADING * _inner_t ** (_INNER_GRADING - 1) * _inner_w
_OUTER_T, _OUTER_WEIGHTS = _gauss_legendre_unit(_OUTER_NODES)


class PowerLawCore(MassProfile):
    r"""Cored elliptical power-law (cored EPL / SPEMD) mass profile.

    The convergence of the cored elliptical power-law is:

    .. math::

        \kappa(R) = \frac{3 - \gamma}{2}
                    \left(s^2 + R^2\right)^{-({\gamma - 1})/2}
                    \theta_{\rm E}^{\,\gamma - 1}

    where :math:`\gamma` is the logarithmic density slope, :math:`\theta_{\rm E}`
    is the Einstein radius, :math:`R` is the elliptical radius, and :math:`s` is
    the core radius that prevents the central divergence of the pure power-law.

    Parameters
    ----------
    centre : (float, float)
        (y, x) arc-second coordinates of the profile centre.
    ell_comps : (float, float)
        Ellipticity components (e1, e2) of the elliptical coordinate system.
    einstein_radius : float
        Einstein radius in arcseconds.
    slope : float
        Logarithmic density slope :math:`\gamma`; shallower profiles have
        lower values, steeper profiles have higher values.
    core_radius : float
        Core radius :math:`s` in arcseconds.

    Notes
    -----
    The deflections and potential are integrals over one variable (Keeton 2001), computed by a fixed
    Gauss-Legendre quadrature in ``xp`` (see ``_quadrature_integrals_from``), accurate to ~1e-12
    relative (the potential to ~1e-10) for slopes up to 2.9 and axis ratios down to 0.3, so NumPy and
    JAX (``jax.jit`` / ``jax.grad`` with respect to the centre and every parameter) give the same
    values (PyAutoGalaxy#778). The spherical form's deflections are closed-form; its potential is the
    same quadrature. At the centre the deflection and the potential are 0.

    References
    ----------
    Keeton (2001), arXiv:astro-ph/0102341.
    Tessore & Metcalf (2015), A&A, 580, A79.
    """

    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        ell_comps: Tuple[float, float] = (0.0, 0.0),
        einstein_radius: float = 1.0,
        slope: float = 2.0,
        core_radius: float = 0.01,
    ):
        """
        Represents a cored elliptical power-law density distribution

        Parameters
        ----------
        centre
            The (y,x) arc-second coordinates of the profile centre.
        ell_comps
            The first and second ellipticity components of the elliptical coordinate system.
        einstein_radius
            The arc-second Einstein radius.
        slope
            The density slope of the power-law (lower value -> shallower profile, higher value -> steeper profile).
        core_radius
            The arc-second radius of the inner core.
        """
        super().__init__(centre=centre, ell_comps=ell_comps)

        self.einstein_radius = einstein_radius
        self.slope = slope
        self.core_radius = core_radius

    def einstein_radius_major_from(self, xp=np):
        """
        The Einstein radius in the convention the profile's convergence and deflection formulae are written in,
        where the elliptical radius is the major-axis radius of the isodensity contour.

        For this class and its standard subclasses this is the ``einstein_radius`` parameter itself; subclasses
        which parameterise the Einstein radius in a different convention (e.g. ``PowerLawIntermediate``) override
        this with the conversion, which every calculation then inherits.
        """
        return self.einstein_radius

    def einstein_radius_rescaled(self, xp=np):
        """
        Rescale the einstein radius by slope and axis_ratio, to reduce its degeneracy with other mass-profiles
        parameters.
        """
        return (
            (3 - self.slope) / (1 + self.axis_ratio(xp))
        ) * self.einstein_radius_major_from(xp) ** (self.slope - 1)

    @aa.over_sample
    @aa.decorators.to_array
    @aa.decorators.transform
    def convergence_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        Returns the two dimensional projected convergence on a grid of (y,x) arc-second coordinates.

        The `grid_2d_to_structure` decorator reshapes the ndarrays the convergence is outputted on. See
        *aa.grid_2d_to_structure* for a description of the output.

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the convergence is computed on.
        """
        grid_eta = self.elliptical_radii_grid_from(grid=grid, xp=xp, **kwargs)

        return self.convergence_func(grid_radius=grid_eta, xp=xp)

    @aa.over_sample
    @aa.decorators.to_array
    @aa.decorators.transform
    def potential_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        Calculate the potential on a grid of (y,x) arc-second coordinates.

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the deflection angles are computed on.
        """
        potential = self._quadrature_integrals_from(grid=grid, xp=xp, deflections=False)

        return (
            self.einstein_radius_rescaled(xp)
            * self.axis_ratio(xp)
            * potential
            / (3.0 - self.slope)
        )

    @aa.decorators.to_vector_yx
    @aa.decorators.transform(rotate_back=True)
    def deflections_yx_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        Calculate the deflection angles on a grid of (y,x) arc-second coordinates.

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the deflection angles are computed on.

        """
        integral_x, integral_y = self._quadrature_integrals_from(grid=grid, xp=xp)

        factor = self.axis_ratio(xp) * self.einstein_radius_rescaled(xp)

        return xp.stack(
            (
                factor * grid.array[:, 0] * integral_y,
                factor * grid.array[:, 1] * integral_x,
            ),
            axis=-1,
        )

    def convergence_func(self, grid_radius: float, xp=np) -> float:
        return self.einstein_radius_rescaled(xp) * (
            self.core_radius**2 + grid_radius**2
        ) ** (-(self.slope - 1) / 2.0)

    def _quadrature_integrals_from(self, grid, xp=np, deflections: bool = True):
        r"""
        The integrals over :math:`u \in [0, 1]` of the elliptical deflections and potential (Keeton 2001),
        on (y, x) coordinates in the profile's reference frame, by a fixed Gauss-Legendre quadrature that
        NumPy and JAX trace alike.

        With :math:`c = (3 - \gamma) / 2`, :math:`a = 1 - c = (\gamma - 1) / 2`,
        :math:`\sigma(u) = 1 - (1 - q^2) u` and :math:`m(u) = x^2 + y^2 / \sigma(u)`, the deflections are
        :math:`\alpha_x = q E x I_{1/2}` and :math:`\alpha_y = q E y I_{3/2}` and the potential is
        :math:`\psi = q E J / (3 - \gamma)`, where :math:`E` is the rescaled Einstein radius and

        .. math::

            I_b = \int_0^1 \frac{(s^2 + u m)^{-a}}{\sigma^b} \, du, \qquad
            J = \int_0^1 \frac{(s^2 + u m)^c - s^{2c}}{u \, \sigma^{1/2}} \, du.

        For a small core the integrands rise steeply in a boundary layer :math:`u \lesssim s^2 / r^2`
        (:math:`r^2 = m(0)`; a :math:`u^{-a}` singularity for :math:`s = 0`), and for a small axis ratio
        :math:`\sigma^{-b}` is near-singular at :math:`u = 1`. The integrals are therefore split at
        :math:`u_1` (``_U_SPLIT``):

        - on :math:`[0, u_1]` the weight :math:`(s^2 + u r^2)^{-a}` is absorbed exactly by the change of
          variable :math:`(s^2 + u r^2)^c = s^{2c} + \tau [(s^2 + u_1 r^2)^c - s^{2c}]`, written with
          ``expm1`` / ``log1p`` so it holds without cancellation for every :math:`r / s`; for :math:`s = 0`
          it is :math:`u = u_1 \tau^{1 / c}`, the gNFW-style substitution. The remaining factor
          :math:`[(s^2 + u m) / (s^2 + u r^2)]^{-a}` is smooth, and :math:`\tau = t^3` grades the
          nodes further towards the boundary layer;
        - on :math:`[u_1, 1]`, :math:`1 - u = q^2 [(1 + (1 - u_1) / q^2)^t - 1]` grades the nodes
          geometrically towards :math:`u = 1` on the scale :math:`q^2` of the near-singularity.

        Both panels use fixed Gauss-Legendre rules in :math:`t` (``_INNER_NODES``, ``_OUTER_NODES``).
        At the centre (:math:`r = 0`) the integrals take their limits, :math:`I_{1/2} = 2 s^{-2a} / (1 + q)`,
        :math:`I_{3/2} = 2 s^{-2a} / (q (1 + q))` (0 for :math:`s = 0`, where the deflection is 0 by
        convention) and :math:`J = 0`, by a double-``where`` on the radius and on the core radius, so
        values and JAX gradients are finite there.

        Parameters
        ----------
        grid
            The (y, x) coordinates in the reference frame of the profile.
        deflections
            If ``True`` returns :math:`(I_{1/2}, I_{3/2})`, else :math:`J`.
        """
        y = grid.array[:, 0]
        x = grid.array[:, 1]

        axis_ratio = self.axis_ratio(xp)
        axis_ratio_squared = axis_ratio**2
        one_minus_q_squared = 1.0 - axis_ratio_squared
        power = (3.0 - self.slope) / 2.0
        exponent = 1.0 - power

        radius_squared = x**2 + y**2
        is_centre = radius_squared == 0.0
        x = xp.where(is_centre, 1.0, x)
        y = xp.where(is_centre, 0.0, y)
        radius_squared = xp.where(is_centre, 1.0, radius_squared)[:, None]
        x_squared = (x**2)[:, None]
        y_squared = (y**2)[:, None]

        core_radius_squared = self.core_radius**2
        is_singular = core_radius_squared == 0.0
        core_radius_squared_safe = xp.where(is_singular, 1.0, core_radius_squared)

        def core_power_difference(t):
            # (s^2 + t)^c - s^{2c}, without cancellation for t << s^2; t^c for s = 0.
            return xp.where(
                is_singular,
                xp.power(t, power),
                xp.power(core_radius_squared_safe, power)
                * xp.expm1(power * xp.log1p(t / core_radius_squared_safe)),
            )

        # Inner panel, u in [0, u_1].
        tau = xp.asarray(_INNER_TAU)[None, :]
        tau_weights = xp.asarray(_INNER_TAU_WEIGHTS)
        ratio = _U_SPLIT * radius_squared / core_radius_squared_safe
        ratio_power = xp.expm1(power * xp.log1p(ratio))
        u_inner = xp.where(
            is_singular,
            _U_SPLIT * xp.power(tau, 1.0 / power),
            _U_SPLIT * xp.expm1(xp.log1p(tau * ratio_power) / power) / ratio,
        )
        # For s = 0 and gamma near 3, u_1 tau^{1 / c} underflows to 0 at the first nodes, where the
        # integrands take their u -> 0 limits; flooring u keeps them finite.
        u_inner = xp.maximum(u_inner, 1e-300)
        # The integral of the weight (s^2 + u r^2)^{-a} over [0, u_1].
        weight_integral = xp.where(
            is_singular,
            _U_SPLIT**power * xp.power(radius_squared, -exponent) / power,
            xp.power(core_radius_squared_safe, -exponent)
            * _U_SPLIT
            * ratio_power
            / (power * ratio),
        )[:, 0]

        # Outer panel, u in [u_1, 1].
        t = xp.asarray(_OUTER_T)[None, :]
        log_range = xp.log1p((1.0 - _U_SPLIT) / axis_ratio_squared)
        one_minus_u = axis_ratio_squared * xp.expm1(t * log_range)
        u_outer = 1.0 - one_minus_u
        outer_weights = xp.asarray(_OUTER_WEIGHTS) * (
            log_range * (axis_ratio_squared + one_minus_u)
        )

        shrink_inner = 1.0 - one_minus_q_squared * u_inner
        shrink_outer = 1.0 - one_minus_q_squared * u_outer
        u_m_inner = u_inner * (x_squared + y_squared / shrink_inner)
        u_m_outer = u_outer * (x_squared + y_squared / shrink_outer)

        if not deflections:
            # [(s^2 + u m)^c - s^{2c}] / u, divided by the absorbed weight (s^2 + u r^2)^{-a}.
            inner = (
                core_power_difference(u_m_inner)
                / u_inner
                * xp.power(core_radius_squared + u_inner * radius_squared, exponent)
                / xp.sqrt(shrink_inner)
            )
            outer = core_power_difference(u_m_outer) / u_outer / xp.sqrt(shrink_outer)
            potential = weight_integral * xp.sum(tau_weights * inner, axis=1) + xp.sum(
                outer_weights * outer, axis=1
            )

            return xp.where(is_centre, 0.0, potential)

        # [(s^2 + u m) / (s^2 + u r^2)]^{-a}, with u m - u r^2 = u^2 y^2 (1 - q^2) / shrink.
        inner = xp.power(
            1.0
            + (u_inner * y_squared * one_minus_q_squared / shrink_inner)
            / (core_radius_squared / u_inner + radius_squared),
            -exponent,
        )
        outer = xp.power(core_radius_squared + u_m_outer, -exponent)

        sqrt_shrink_inner = xp.sqrt(shrink_inner)
        sqrt_shrink_outer = xp.sqrt(shrink_outer)

        integral_x = weight_integral * xp.sum(
            tau_weights * inner / sqrt_shrink_inner, axis=1
        ) + xp.sum(outer_weights * outer / sqrt_shrink_outer, axis=1)
        integral_y = weight_integral * xp.sum(
            tau_weights * inner / (shrink_inner * sqrt_shrink_inner), axis=1
        ) + xp.sum(outer_weights * outer / (shrink_outer * sqrt_shrink_outer), axis=1)

        # The limits at the centre, s^{-2a} times the integrals of shrink^{-1/2} and shrink^{-3/2};
        # 0 for s = 0, whose deflection is 0 at the centre by convention.
        core_power_centre = xp.where(
            is_singular, 0.0, xp.power(core_radius_squared_safe, -exponent)
        )
        integral_x = xp.where(
            is_centre, core_power_centre * 2.0 / (1.0 + axis_ratio), integral_x
        )
        integral_y = xp.where(
            is_centre,
            core_power_centre * 2.0 / (axis_ratio * (1.0 + axis_ratio)),
            integral_y,
        )

        return integral_x, integral_y

    def ellipticity_rescale(self, xp=np):
        return (1.0 + self.axis_ratio(xp=xp)) / 2.0

    @property
    def unit_mass(self):
        return "angular"


class PowerLawCoreSph(PowerLawCore):
    r"""Cored spherical power-law mass profile.

    The spherical limit of :class:`PowerLawCore`.  The convergence is:

    .. math::

        \kappa(r) = \frac{3 - \gamma}{2}
                    \left(s^2 + r^2\right)^{-({\gamma - 1})/2}
                    \theta_{\rm E}^{\,\gamma - 1}

    where :math:`\gamma` is the logarithmic density slope, :math:`\theta_{\rm E}`
    is the Einstein radius, :math:`r` is the circular projected radius, and
    :math:`s` is the core radius.

    Parameters
    ----------
    centre : (float, float)
        (y, x) arc-second coordinates of the profile centre.
    einstein_radius : float
        Einstein radius in arcseconds.
    slope : float
        Logarithmic density slope :math:`\gamma`; shallower profiles have
        lower values, steeper profiles have higher values.
    core_radius : float
        Core radius :math:`s` in arcseconds.

    References
    ----------
    Keeton (2001), arXiv:astro-ph/0102341.
    Tessore & Metcalf (2015), A&A, 580, A79.
    """

    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        einstein_radius: float = 1.0,
        slope: float = 2.0,
        core_radius: float = 0.01,
    ):
        """
        Represents a cored spherical power-law density distribution

        Parameters
        ----------
        centre
            The (y,x) arc-second coordinates of the profile centre.
        einstein_radius
            The arc-second Einstein radius.
        slope
            The density slope of the power-law (lower value -> shallower profile, higher value -> steeper profile).
        core_radius
            The arc-second radius of the inner core.
        """
        super().__init__(
            centre=centre,
            ell_comps=(0.0, 0.0),
            einstein_radius=einstein_radius,
            slope=slope,
            core_radius=core_radius,
        )

    @aa.decorators.to_vector_yx
    @aa.decorators.transform
    def deflections_yx_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        r"""
        Calculate the deflection angles on a grid of (y,x) arc-second coordinates.

        The radial deflection is :math:`\alpha(r) = 2 E [(s^2 + r^2)^p - s^{2p}] / ((3 - \gamma) r)` with
        :math:`p = (3 - \gamma) / 2`, :math:`s` the core radius and :math:`E` the rescaled Einstein radius, so the
        deflection vector is the grid times

        .. math::

            \frac{\alpha(r)}{r} = \frac{2 E}{3 - \gamma} (s^2 + r^2)^p \,
                \frac{-{\rm expm1}\left(-p \, {\rm log1p}(r^2 / s^2)\right)}{r^2}.

        Written as a difference, the numerator cancels catastrophically for :math:`r \ll s` (it was exactly 0
        below r ~ 1e-10 s); the ``expm1`` / ``log1p`` form is exact to round-off for every :math:`r`, and also holds
        for :math:`s = 0`. The profile is cored, so :math:`\alpha(r) / r` tends to the central convergence
        :math:`2 E p s^{2p - 2} / (3 - \gamma)` at the centre, which is used there exactly (a double-`where` on
        the radius, so value and JAX gradient are finite and the deflection is 0 at the centre, PyAutoGalaxy#769).
        With :math:`s = 0` the profile is the singular power law and the deflection at the centre is 0 by
        convention.

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the deflection angles are computed on.

        """
        radius_squared = grid.array[:, 0] ** 2 + grid.array[:, 1] ** 2
        is_centre = radius_squared == 0.0
        radius_safe_squared = xp.where(is_centre, 1.0, radius_squared)

        power = (3.0 - self.slope) / 2.0
        core_radius_squared = self.core_radius**2

        # [(s^2 + r^2)^p - s^{2p}] / r^2, on the safe radius (1 at the centre).
        with np.errstate(divide="ignore"):
            ratio = radius_safe_squared / core_radius_squared
        factor = (
            xp.power(core_radius_squared + radius_safe_squared, power)
            * -xp.expm1(-power * xp.log1p(ratio))
            / radius_safe_squared
        )

        # Its limit at the centre, p s^{2p - 2}, which is infinite for s = 0 (the singular power law, whose
        # deflection is 0 at the centre by convention).
        is_singular = core_radius_squared == 0.0
        core_radius_squared_safe = xp.where(is_singular, 1.0, core_radius_squared)
        factor_centre = xp.where(
            is_singular, 0.0, power * xp.power(core_radius_squared_safe, power - 1.0)
        )
        factor = xp.where(is_centre, factor_centre, factor)

        factor = 2.0 * self.einstein_radius_rescaled(xp) * factor / (3.0 - self.slope)

        return xp.multiply(factor[:, None], grid.array)
