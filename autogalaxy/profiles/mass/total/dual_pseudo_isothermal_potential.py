from typing import Tuple
import numpy as np

import autoarray as aa
from autogalaxy import convert
from autogalaxy.profiles.mass.abstract.abstract import MassProfile


class dPIEPotential(MassProfile):
    r"""Dual pseudo-isothermal elliptical mass profile (dPIE, potential parameterisation).

    A dPIE profile in which ellipticity is applied to the lensing potential rather
    than the mass distribution.  The circularly symmetric convergence takes the
    same functional form as :class:`dPIEMassB0Sph`:

    .. math::

        \kappa(R) = \frac{b_0}{2} \frac{r_s}{r_s - r_a}
        \left(
            \frac{1}{\sqrt{r_a^2 + R^2}}
            - \frac{1}{\sqrt{r_s^2 + R^2}}
        \right)

    but ellipticity enters through a pseudo-elliptical radius
    :math:`R^2 = x^2(1-\epsilon) + y^2(1+\epsilon)` in the potential, rather
    than through a purely elliptical mass distribution.

    Parameters
    ----------
    centre : (float, float)
        (y, x) arc-second coordinates of the profile centre.
    ell_comps : (float, float)
        Ellipticity components (e1, e2) of the elliptical coordinate system.
    ra : float
        Inner core scale radius in arcseconds.
    rs : float
        Outer truncation scale radius in arcseconds.
    b0 : float
        Lens strength in arcseconds (Einstein radius in the limit
        :math:`r_a \to 0`, :math:`r_s \to \infty`, :math:`q \to 1`).

    References
    ----------
    Eliasdottir et al. (2007), arXiv:0710.5636.
    """

    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        ell_comps: Tuple[float, float] = (0.0, 0.0),
        ra: float = 0.1,
        rs: float = 2.0,
        b0: float = 1.0,
    ):
        """
        The dual Pseudo Isothermal Elliptical Potential (dPIEPotential) with pseudo-ellipticity on potential, based on the
        formulation from Eliasdottir (2007): https://arxiv.org/abs/0710.5636.

        This profile describes a circularly symmetric (non-elliptical) projected mass
        distribution with two scale radii (`ra` and `rs`) and a normalization factor
        `kappa_scale`. Although originally called the dPIEPotential (Elliptical), this version
        lacks ellipticity, so the "E" may be a misnomer.

        The projected surface mass density is given by:

        .. math::

            \\Sigma(R) = \\Sigma_0 (ra * rs) / (rs - ra) *
                          (1 / \\sqrt(ra^2 + R^2) - 1 / \\sqrt(rs^2 + R^2))

        (See Eliasdottir 2007, Eq. A3.)

        In this implementation:
        - `ra` is the core radius in unit of arcseconds.
        - `b0` is the lens strength in unit of arcseconds, when ra->0 & rs->\\infty & q->1, b0 is the Einstein radius.
          `b0` is related to the central velocity dispersion \\sigma_0: b_0 = 4\\pi * \\sigma_0^2 / c^2 * (D_{LS} / D_{S})
          `b0` is not in the Intermediate-Axis-Convention for its r_{em}^2 = x^2 / (1 + \\epsilon)^2 + y^2 / (1 - \\epsilon)^2

        Credit: Jackson O'Donnell for implementing this profile in PyAutoLens.
        Note: To ensure consistency, kappa_scale was replaced with b0, and the corresponding code was adjusted accordingly.

        Parameters
        ----------
        centre
            The (y,x) arc-second coordinates of the profile centre.
        ra
            The inner core scale radius in arcseconds.
        rs
            The outer truncation scale radius in arcseconds.
        b0
            The lens strength in arcseconds.
        """
        super().__init__(centre=centre, ell_comps=ell_comps)

        self.ra = ra
        self.rs = rs
        self.b0 = b0

    def _ellip(self, xp=np):
        # `sqrt` has a NaN JAX gradient at ell_comps = (0, 0); traced components are nudged off
        # the origin there (`convert._nudge_off_origin`, PyAutoGalaxy#774). Values are unchanged.
        ell_comps_1 = convert._nudge_off_origin(
            self.ell_comps[0], self.ell_comps[1], xp=xp
        )
        ellip = xp.sqrt(self.ell_comps[0] ** 2 + ell_comps_1**2)
        MAX_ELLIP = 0.99999
        return xp.min(xp.array([ellip, MAX_ELLIP]))

    def _deflection_over_radius(self, radii_squared, xp=np):
        r"""
        For a circularly symmetric dPIEPotential profile, the magnitude of the deflection divided by the radius,
        as a function of the squared radius (c.f. Eliasdottir '07 eq. A23):

        .. math::

            \frac{\alpha(R)}{R} = b_0 \frac{s}{s - a}
                \left[\frac{1}{a + \sqrt{a^2 + R^2}} - \frac{1}{s + \sqrt{s^2 + R^2}}\right].

        This closed form has no 0/0 and needs no square root of :math:`R^2` alone, so for a core (a > 0) it is
        smooth at the centre, where it tends to the central convergence :math:`b_0 / (2a) - b_0 / (2s)` scaled by
        :math:`s / (s - a)`, and the deflection goes continuously to 0. With no core (a = 0) the profile is
        singular and the deflection at exactly R = 0 is 0 by convention (the symmetric average of its
        direction-dependent limit, PyAutoGalaxy#769): the point :math:`R^2 + a^2 = 0` is swapped for a safe value
        before the square root and the result selected afterwards (a double-`where`), so the value and the JAX
        gradient are finite there.
        """
        a, s = self.ra, self.rs
        is_singular_centre = (radii_squared + a * a) == 0.0
        radii_squared_safe = xp.where(is_singular_centre, 1.0, radii_squared)
        factor = 1.0 / (a + xp.sqrt(a * a + radii_squared_safe)) - 1.0 / (
            s + xp.sqrt(s * s + radii_squared_safe)
        )
        factor = xp.where(is_singular_centre, 0.0, factor)
        return self.b0 * s / (s - a) * factor

    def _deflection_angle(self, radii, xp=np):
        """
        For a circularly symmetric dPIEPotential profile, computes the magnitude of the deflection at each radius
        (c.f. Eliasdottir '07 eq. A23), as the radius times ``_deflection_over_radius``.
        """
        return radii * self._deflection_over_radius(radii * radii, xp=xp)

    def _convergence(self, radii, xp=np):

        radsq = radii * radii
        a, s = self.ra, self.rs

        return (
            self.b0
            / 2
            * s
            / (s - a)
            * (1 / xp.sqrt(a**2 + radsq) - 1 / xp.sqrt(s**2 + radsq))
        )

    def convergence_func(self, grid_radius, xp=np):
        # The MGE decomposition and `mass_integral` pass the radii in an `ArrayIrregular`, which `jnp.sqrt` rejects.
        return self._convergence(getattr(grid_radius, "array", grid_radius), xp=xp)

    @aa.decorators.to_vector_yx
    @aa.decorators.transform(rotate_back=True)
    def deflections_yx_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        r"""
        Calculate the deflection angles on a grid of (y,x) arc-second coordinates.

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the deflection angles are computed on.

        The deflection is :math:`\alpha(R) / R` of the circular profile (``_deflection_over_radius``, a function
        of :math:`R^2` only) times :math:`((1 + \epsilon) \, y, (1 - \epsilon) \, x)`, with
        :math:`R^2 = x^2 (1 - \epsilon) + y^2 (1 + \epsilon)`. There is no 0/0 and no clamp on the radius, so
        the deflection goes continuously to 0 at the centre (PyAutoGalaxy#769).

        This is the gradient of the potential :math:`\psi(R)`, by the chain rule: one factor of
        :math:`\sqrt{1 \pm \epsilon}` comes from the pseudo-elliptical coordinate and one from its derivative
       .
        """
        ellip = self._ellip(xp)
        grid_radii_squared = grid.array[:, 1] ** 2 * (1 - ellip) + grid.array[
            :, 0
        ] ** 2 * (1 + ellip)

        # The deflection magnitude of a *non-elliptical* profile, divided by the radius
        alpha_over_radius = self._deflection_over_radius(grid_radii_squared, xp)

        # This is in axes aligned to the major/minor axis
        deflection_y = alpha_over_radius * (1 + ellip) * grid.array[:, 0]
        deflection_x = alpha_over_radius * (1 - ellip) * grid.array[:, 1]

        return xp.vstack((deflection_y, deflection_x)).T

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
        ellip = self._ellip(xp)
        grid_radii_squared = grid.array[:, 1] ** 2 * (1 - ellip) + grid.array[
            :, 0
        ] ** 2 * (1 + ellip)

        # The asymmetric term below is direction-dependent and 0/0 at the centre, but it multiplies
        # alpha(R) / R - kappa(R), which tends to 0 there (alpha / R is the mean convergence inside
        # R), so the convergence at the centre is the circular kappa(0) from every direction. The
        # centre is evaluated on a safe radius and its asymmetric term set to that limit, 0,
        # afterwards (a double-`where`, so the JAX gradient is finite there; PyAutoGalaxy#774).
        is_centre = grid_radii_squared == 0.0
        grid_radii_squared_safe = xp.where(is_centre, 1.0, grid_radii_squared)
        grid_radii = xp.where(is_centre, 0.0, xp.sqrt(grid_radii_squared_safe))

        # Compute the convergence and deflection (divided by the radius) of a *circular* profile
        kappa_circ = self._convergence(grid_radii, xp)
        alpha_over_radius = self._deflection_over_radius(grid_radii_squared, xp)

        asymm_term = xp.where(
            is_centre,
            0.0,
            (
                ellip * (1 - ellip) * grid.array[:, 1] ** 2
                - ellip * (1 + ellip) * grid.array[:, 0] ** 2
            )
            / grid_radii_squared_safe,
        )

        # convergence = 1/2 \nabla \alpha = 1/2 \nabla^2 potential
        # The "asymm_term" is asymmetric on x and y, so averages out to
        # zero over all space
        return kappa_circ * (1 - asymm_term) + alpha_over_radius * asymm_term

    @aa.over_sample
    @aa.decorators.to_array
    @aa.decorators.transform
    def potential_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        r"""
        Calculate the lensing potential on a grid of (y,x) arc-second coordinates.

        The potential is the closed form of the circular profile, whose gradient is ``_deflection_over_radius``
        times the radius, at the pseudo-elliptical radius :math:`R`:

        .. math::

            \psi(R) = b_0 \frac{s}{s - a} \left[ F_a(R) - F_s(R) \right], \quad
            F_t(R) = \sqrt{t^2 + R^2} - t - t \ln \frac{t + \sqrt{t^2 + R^2}}{2t}.

        It is zero at the centre.

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the potential is computed on.
        """
        ellip = self._ellip(xp)
        radii_squared = grid.array[:, 1] ** 2 * (1 - ellip) + grid.array[:, 0] ** 2 * (
            1 + ellip
        )

        a, s = self.ra, self.rs

        return (
            self.b0
            * s
            / (s - a)
            * (
                self._potential_term(radii_squared, a, xp=xp)
                - self._potential_term(radii_squared, s, xp=xp)
            )
        )

    @staticmethod
    def _potential_term(radii_squared, scale_radius, xp=np):
        r"""
        The function :math:`F_t(R)` of ``potential_2d_from`` for a scale radius :math:`t`.

        With :math:`u = \sqrt{t^2 + R^2} - t = R^2 / (t + \sqrt{t^2 + R^2})` it is
        :math:`u - t \ln(1 + u / 2t)`, which has no cancellation at small radii. With no core (t = 0) it is
        :math:`R`. The points where a square root or a division by zero would be evaluated are swapped for safe
        values first (a double-`where`), so the value and the JAX gradient are finite there.
        """
        is_singular_centre = (radii_squared + scale_radius * scale_radius) == 0.0
        radii_squared_safe = xp.where(is_singular_centre, 1.0, radii_squared)
        u = radii_squared_safe / (
            scale_radius + xp.sqrt(scale_radius * scale_radius + radii_squared_safe)
        )
        u = xp.where(is_singular_centre, 0.0, u)

        is_coreless = scale_radius == 0.0
        scale_radius_safe = xp.where(is_coreless, 1.0, scale_radius)
        log_term = scale_radius * xp.log1p(u / (2.0 * scale_radius_safe))

        return u - log_term


class dPIEPotentialSph(dPIEPotential, fixed={"ell_comps": (0.0, 0.0)}):
    r"""
    Spherical dual pseudo-isothermal mass profile (dPIE, potential parameterisation).

    The spherical limit of :class:`dPIEPotential`.  The convergence is:

    .. math::

        \kappa(r) = \frac{b_0}{2} \frac{r_s}{r_s - r_a}
        \left(
            \frac{1}{\sqrt{r_a^2 + r^2}}
            - \frac{1}{\sqrt{r_s^2 + r^2}}
        \right)

    where :math:`r` is the circular projected radius.  This profile is
    mathematically identical to :class:`dPIEMassB0Sph`.

    Parameters
    ----------
    centre : (float, float)
        (y, x) arc-second coordinates of the profile centre.
    ra : float
        Inner core scale radius in arcseconds.
    rs : float
        Outer truncation scale radius in arcseconds.
    b0 : float
        Lens strength in arcseconds (Einstein radius in the limit
        :math:`r_a \to 0`, :math:`r_s \to \infty`).

    References
    ----------
    Eliasdottir et al. (2007), arXiv:0710.5636.

    The dual Pseudo-Isothermal mass profile (dPIEPotential) without ellipticity, based on the
    formulation from Eliasdottir (2007): https://arxiv.org/abs/0710.5636.

    This profile describes a circularly symmetric (non-elliptical) projected mass
    distribution with two scale radii (`ra` and `rs`) and a normalization factor
    `kappa_scale`. Although originally called the dPIEPotential (Elliptical), this version
    lacks ellipticity, so the "E" may be a misnomer.

    The projected surface mass density is given by:

    .. math::

        \Sigma(R) = \Sigma_0 (ra * rs) / (rs - ra) *
                      (1 / \sqrt(ra^2 + R^2) - 1 / \sqrt(rs^2 + R^2))

    (See Eliasdottir 2007, Eq. A3.)

    In this implementation:
    - `ra` is the core radius in unit of arcseconds.
    - `b0` is the lens strength in unit of arcseconds, when ra->0 & rs->\infty & q->1, b0 is the Einstein radius.
      `b0` is related to the central velocity dispersion \sigma_0: b_0 = 4\pi * \sigma_0^2 / c^2 * (D_{LS} / D_{S})
      `b0` is not in the Intermediate-Axis-Convention for its r_{em}^2 = x^2 / (1 + \epsilon)^2 + y^2 / (1 - \epsilon)^2

    Credit: Jackson O'Donnell for implementing this profile in PyAutoLens.
    Note: This dPIEPotentialSph should be the same with dPIEMassB0Sph for their same mathamatical formulations.
    """

    @aa.decorators.to_vector_yx
    @aa.decorators.transform
    def deflections_yx_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        r"""
        Calculate the deflection angles on a grid of (y,x) arc-second coordinates.

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the deflection angles are computed on.

        The deflection is the grid times :math:`\alpha(R) / R` (``_deflection_over_radius``, a function of
        :math:`R^2` only), so there is no 0/0 and no clamp on the radius, and the deflection goes continuously to
        0 at the centre (PyAutoGalaxy#769).
        """
        radii_squared = grid.array[:, 0] ** 2 + grid.array[:, 1] ** 2

        alpha_over_radius = self._deflection_over_radius(radii_squared, xp)

        # now we decompose the deflection into y/x components
        defl_y = alpha_over_radius * grid.array[:, 0]
        defl_x = alpha_over_radius * grid.array[:, 1]

        return xp.stack((defl_y, defl_x), axis=-1)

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
        # already transformed to center on profile centre so this works
        radsq = grid.array[:, 0] ** 2 + grid.array[:, 1] ** 2

        return self._convergence(xp.sqrt(radsq), xp)

