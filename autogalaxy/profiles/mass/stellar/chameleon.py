import numpy as np
from typing import Tuple

import autoarray as aa

from autogalaxy.profiles.mass.abstract.abstract import MassProfile
from autogalaxy.profiles.mass.stellar.abstract import StellarProfile

from autogalaxy.profiles.mass.total.dual_pseudo_isothermal_mass import (
    _arctan_e_over_e,
    _arctanh_e_over_e,
    _pie_geometry,
)
from autogalaxy.profiles.mass.total.isothermal import psi_from
from autogalaxy.profiles import radial


def _pie_difference(x, y, eps, core_radius_a, core_radius_b, xp=np):
    r"""
    Returns the deflections ``(alpha_y, alpha_x)`` of the dPIE unit cored isothermal ellipsoid with
    core radius ``core_radius_a`` minus that with ``core_radius_b``, both of Kassiola & Kovner
    ellipticity ``eps``, in the frame of their major axis (``x``).

    This is ``_ci05f`` of ``dual_pseudo_isothermal_mass.py`` (the arctan / arctanh pieces of the two
    ellipsoids subtracted through the identities

        arctan(a) - arctan(b) = arctan((a - b) / (1 + a b)),     (a b >= 0 here)
        arctanh(a) - arctanh(b) = arctanh((a - b) / (1 - a b)),

    with ``a - b`` formed without cancellation, and the series of arctan(e w) / e at small
    ``e^2 = 1 - q^2``, so ``eps = 0`` is exact), returned as two real arrays, with one change: the
    arctanh denominator ``1 - e^2 zy_a zy_b``, ``zy_c = y / (psi_c + q^2 s_c)``, is formed as
    ``q^2 + e^2 [(1 - |zy_a|) + |zy_a| (1 - |zy_b|)]``, with
    ``1 - |zy_c| = q^2 [(s_c^2 + x^2) / (psi_c + |y|) + s_c] / (psi_c + q^2 s_c)``. Far out along the
    minor axis ``e^2 zy_a zy_b`` tends to ``e^2 = 1 - q^2``, so the plain form loses
    ``log10(1 / q^2)`` digits (2.6 at ``|ell_comps| = 0.9``); this one keeps full precision. And
    ``psi`` is evaluated in plain form rather than by ``_pie_psi`` (see below).
    """
    q, e2, e, small, amplitude = _pie_geometry(eps, xp=xp)
    q2 = q * q

    # Only a zero-core piece is singular, and only at the centre.
    is_degenerate_centre = (
        (x == 0.0) & (y == 0.0) & (core_radius_a * core_radius_b == 0.0)
    )
    x = xp.where(is_degenerate_centre, 1.0, x)

    s_a = core_radius_a * (1.0 + eps)
    s_b = core_radius_b * (1.0 + eps)
    ds = (core_radius_b - core_radius_a) * (1.0 + eps)  # s_b - s_a

    # psi = sqrt(q^2 (s^2 + x^2) + y^2) in plain form (as ``psi_from``): ``_pie_psi``'s rescaled
    # branch, which only matters for a zero core at radii below ~1e-145, triples the cost of the
    # JAX gradient. Where the sum underflows to 0 it is replaced by 1, as ``psi_from`` does.
    psi2_a = q2 * (s_a * s_a + x * x) + y * y
    psi2_b = q2 * (s_b * s_b + x * x) + y * y
    psi_a = xp.sqrt(xp.where(psi2_a > 0.0, psi2_a, 1.0))
    psi_b = xp.sqrt(xp.where(psi2_b > 0.0, psi2_b, 1.0))
    dpsi = q2 * ds * (s_a + s_b) / (psi_a + psi_b)  # psi_b - psi_a

    den_xa = psi_a + s_a
    den_xb = psi_b + s_b
    den_ya = psi_a + q2 * s_a
    den_yb = psi_b + q2 * s_b

    zx_a = x / den_xa
    zx_b = x / den_xb
    dzx = x * (dpsi + ds) / (den_xa * den_xb)  # zx_a - zx_b
    dzy = y * (dpsi + q2 * ds) / (den_ya * den_yb)  # zy_a - zy_b

    abs_y = xp.abs(y)
    x2 = x * x
    one_minus_zy_a = q2 * ((s_a * s_a + x2) / (psi_a + abs_y) + s_a) / den_ya
    one_minus_zy_b = q2 * ((s_b * s_b + x2) / (psi_b + abs_y) + s_b) / den_yb
    one_minus_zy_ab = one_minus_zy_a + abs_y / den_ya * one_minus_zy_b

    wx = dzx / (1.0 + e2 * zx_a * zx_b)
    wy = dzy / (q2 + e2 * one_minus_zy_ab)

    alpha_x = amplitude * _arctan_e_over_e(wx, e, e2, small, xp=xp)
    alpha_y = amplitude * _arctanh_e_over_e(wy, e, e2, small, xp=xp)

    return (
        xp.where(is_degenerate_centre, 0.0, alpha_y),
        xp.where(is_degenerate_centre, 0.0, alpha_x),
    )


class Chameleon(MassProfile, StellarProfile):
    r"""
    Elliptical Chameleon stellar mass profile (Dutton et al. 2011).

    The Chameleon profile is the difference of two cored isothermal (pseudo-Jaffe) profiles
    with core radii :math:`s_0` and :math:`s_1`, providing a flexible approximation
    to a variety of stellar light profiles:

    .. math::

        \kappa(\xi) = \frac{\Upsilon \, I}{1 + q} \left(
            \frac{1}{\sqrt{\xi^2 + 4 s_0^2 / (1 + q)^2}}
            - \frac{1}{\sqrt{\xi^2 + 4 s_1^2 / (1 + q)^2}}
        \right)

    where :math:`\xi^2 = x^2 + (y/q)^2` is the elliptical radius, :math:`q` is the axis
    ratio, :math:`\Upsilon` is the mass-to-light ratio (``mass_to_light_ratio``),
    :math:`I` is the intensity normalisation (``intensity``), :math:`s_0` = ``core_radius_0``
    and :math:`s_1` = ``core_radius_1``. The convergence is positive when
    :math:`s_1 > s_0`. For :math:`q = 1` the rescaled cores reduce to :math:`s_0` and
    :math:`s_1` and the prefactor to :math:`\Upsilon I / 2`.

    Deflection angles are computed analytically via the cored isothermal deflection
    formula (Eq. 15–16 of Dutton et al. 2011).

    References
    ----------
    - Dutton, Brewer, Marshall et al. 2011, MNRAS, 417, 1621
    """

    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        ell_comps: Tuple[float, float] = (0.0, 0.0),
        intensity: float = 0.1,
        core_radius_0: float = 0.01,
        core_radius_1: float = 0.02,
        mass_to_light_ratio: float = 1.0,
    ):
        r"""
        Parameters
        ----------
        centre
            The (y,x) arc-second coordinates of the profile centre.
        ell_comps
            The first and second ellipticity components of the elliptical coordinate system.
        intensity
            Overall intensity normalisation :math:`I` (electrons per second).
        core_radius_0
            Core radius :math:`s_0` of the first cored isothermal component (arcseconds).
        core_radius_1
            Core radius :math:`s_1` of the second cored isothermal component (arcseconds),
            which is subtracted from the first.
        mass_to_light_ratio
            The mass-to-light ratio :math:`\Upsilon` in solar units.
        """

        super(Chameleon, self).__init__(centre=centre, ell_comps=ell_comps)
        super(MassProfile, self).__init__(centre=centre, ell_comps=ell_comps)
        self.mass_to_light_ratio = mass_to_light_ratio
        self.intensity = intensity
        self.core_radius_0 = core_radius_0
        self.core_radius_1 = core_radius_1

    def deflections_yx_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        return self.deflections_2d_via_analytic_from(grid=grid, xp=xp, **kwargs)

    @aa.decorators.to_vector_yx
    @aa.decorators.transform(rotate_back=True)
    def deflections_2d_via_analytic_from(
        self, grid: aa.type.Grid2DLike, xp=np, **kwargs
    ):
        r"""
        Calculate the deflection angles at a given set of arc-second gridded coordinates.

        Following Eq. (15) and (16) of Dutton et al. (2011), each cored isothermal component has
        (Keeton 2001), in the frame of the major axis, with :math:`e = \sqrt{1 - q^2}`, core
        :math:`s = 2 s_i / (1 + q)` and :math:`\Psi = \sqrt{q^2 (s^2 + x^2) + y^2}`,

        .. math::

            \alpha_x = \frac{2 q}{1 + q} \frac{\arctan(e x / (\Psi + s))}{e}, \qquad
            \alpha_y = \frac{2 q}{1 + q} \frac{\textrm{arctanh}(e y / (\Psi + q^2 s))}{e},

        and the Chameleon is :math:`\Upsilon I` times the first component minus the second. Each
        component is exactly the dPIE's unit cored isothermal ellipsoid (``_ci05``) with ellipticity
        ``eps = (1 - q) / (1 + q)`` and core radius :math:`s_i` (its core ``s_i (1 + eps)`` and
        amplitude ``1 - eps`` are the ``2 s_i / (1 + q)`` and ``2 q / (1 + q)`` above), so the
        difference is evaluated as the dPIE's is (``_ci05f``), by ``_pie_difference``. That
        subtracts the arctan / arctanh pieces through their difference identities, keeping full
        relative precision far outside both cores (where each piece tends to the same constant and
        their plain difference loses digits), and uses the series of :math:`\arctan(e w) / e` at
        small :math:`e^2`, so :math:`q = 1` is exact and the axis ratio needs no clamp.

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the deflection angles are computed on.

        """
        deflection_y, deflection_x = _pie_difference(
            x=grid.array[:, 1],
            y=grid.array[:, 0],
            eps=self._pie_eps(xp),
            core_radius_a=self.core_radius_0,
            core_radius_b=self.core_radius_1,
            xp=xp,
        )

        factor = self.mass_to_light_ratio * self._mass_intensity

        return xp.multiply(factor, xp.vstack((deflection_y, deflection_x)).T)

    def _pie_eps(self, xp=np):
        """
        The Kassiola & Kovner ellipticity ``eps = (1 - q) / (1 + q)`` of the dPIE unit cored
        isothermal ellipsoids (``_ci05``) whose difference is the Chameleon.
        """
        axis_ratio = self.axis_ratio(xp)
        return (1.0 - axis_ratio) / (1.0 + axis_ratio)

    @aa.over_sample
    @aa.decorators.to_array
    @aa.decorators.transform
    def convergence_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """Calculate the projected convergence at a given set of arc-second gridded coordinates.
        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the convergence is computed on.
        """
        return self.convergence_func(
            self.elliptical_radii_grid_from(grid=grid, xp=xp, **kwargs), xp=xp
        )

    def convergence_func(self, grid_radius: float, xp=np) -> float:
        # Named explicitly, because a light and mass profile's own `image_2d_via_radii_from` is that of its light.
        return self.mass_to_light_ratio * Chameleon.image_2d_via_radii_from(
            self, grid_radius, xp=xp
        )

    @aa.over_sample
    @aa.decorators.to_array
    @aa.decorators.transform
    def potential_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        r"""
        Calculate the lensing potential at a given set of arc-second gridded coordinates.

        The potential is analytic: each cored isothermal component has the closed form (Keeton 2001)

        .. math::

            \psi_s = x \alpha_x + y \alpha_y
                - b q s \ln \sqrt{(\Psi + s)^2 + (1 - q^2) x^2} + b q s \ln \left[ (1 + q) s \right]

        where :math:`\Psi` is given by ``psi_from`` and :math:`\alpha_x, \alpha_y` are the component's
        deflections, with the same normalisation and core radii as ``deflections_2d_via_analytic_from``.
        The Chameleon potential is the difference of the two components.

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the potential is computed on.
        """
        axis_ratio = self.axis_ratio(xp)
        b = 2.0 * self.mass_to_light_ratio * self._mass_intensity / (1.0 + axis_ratio)
        # e = sqrt(1 - q^2) (a safe non-zero value where `small`) for arctan(e w) / e and
        # arctanh(e w) / e, evaluated by their series at small e^2 so q = 1 needs no clamp.
        _, e2, e, small, _ = _pie_geometry(self._pie_eps(xp), xp=xp)

        y = grid.array[:, 0]
        x = grid.array[:, 1]

        def potential_cored_isothermal_from(core_radius):
            psi = psi_from(
                grid=grid, axis_ratio=axis_ratio, core_radius=core_radius, xp=xp
            )

            deflection_y = _arctanh_e_over_e(
                y / (psi + axis_ratio**2.0 * core_radius), e, e2, small, xp=xp
            )
            deflection_x = _arctan_e_over_e(
                x / (psi + core_radius), e, e2, small, xp=xp
            )

            return (
                b * axis_ratio * (y * deflection_y + x * deflection_x)
                - b
                * axis_ratio
                * core_radius
                * xp.log(
                    xp.sqrt(
                        (psi + core_radius) ** 2.0 + (1.0 - axis_ratio**2.0) * x**2.0
                    )
                )
                + b
                * axis_ratio
                * core_radius
                * xp.log((1.0 + axis_ratio) * core_radius)
            )

        core_radius_0 = 2.0 * self.core_radius_0 / (1.0 + axis_ratio)
        core_radius_1 = 2.0 * self.core_radius_1 / (1.0 + axis_ratio)

        return potential_cored_isothermal_from(
            core_radius_0
        ) - potential_cored_isothermal_from(core_radius_1)

    def image_2d_via_radii_from(self, grid_radii: np.ndarray, xp=np):
        """Calculate the intensity of the Chamelon light profile on a grid of radial coordinates.

        Parameters
        ----------
        grid_radii
            The radial distance from the centre of the profile. for each coordinate on the grid.
        """

        return xp.multiply(
            self._mass_intensity / (1 + self.axis_ratio(xp)),
            radial.chameleon(
                radii=grid_radii.array,
                core_radius_0=self.core_radius_0,
                core_radius_1=self.core_radius_1,
                axis_ratio=self.axis_ratio(xp),
                xp=xp,
            ),
        )


class ChameleonSph(Chameleon, fixed={"ell_comps": (0.0, 0.0)}):
    r"""
    Spherical Chameleon stellar mass profile.

    A special case of :class:`Chameleon` with no ellipticity (:math:`q = 1`).
    The convergence is:

    .. math::

        \kappa(r) = \frac{\Upsilon \, I}{2} \left(
            \frac{1}{\sqrt{r^2 + s_0^2}}
            - \frac{1}{\sqrt{r^2 + s_1^2}}
        \right)

    References
    ----------
    - Dutton, Brewer, Marshall et al. 2011, MNRAS, 417, 1621
    """
