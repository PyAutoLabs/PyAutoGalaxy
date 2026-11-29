import numpy as np
from typing import Tuple

import autoarray as aa

from autogalaxy.profiles.mass.abstract.abstract import MassProfile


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
    ``PowerLawCore`` is NumPy-only: its deflections and potential are computed by ``scipy`` quadrature
    and cannot be traced by JAX (``jax.jit`` / ``jax.grad``), whatever ``xp`` is passed. (The
    spherical form's deflections are closed-form and JAX-traceable; its potential is the same
    NumPy-only quadrature.) At the centre the deflection and the potential are 0.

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
        from scipy.integrate import quad

        potential_grid = np.zeros(grid.shape[0])

        for i in range(grid.shape[0]):
            potential_grid[i] = quad(
                self.potential_func,
                a=0.0,
                b=1.0,
                args=(
                    grid.array[i, 0],
                    grid.array[i, 1],
                    self.axis_ratio(xp),
                    self.slope,
                    self.core_radius,
                ),
            )[0]

        return self.einstein_radius_rescaled(xp) * self.axis_ratio(xp) * potential_grid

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
        from scipy.integrate import quad

        def calculate_deflection_component(npow, index):
            einstein_radius_rescaled = self.einstein_radius_rescaled(xp)

            deflection_grid = np.array(self.axis_ratio(xp) * grid.array[:, index])

            for i in range(grid.shape[0]):
                deflection_grid[i] *= (
                    einstein_radius_rescaled
                    * quad(
                        self.deflection_func,
                        a=0.0,
                        b=1.0,
                        args=(
                            grid.array[i, 0],
                            grid.array[i, 1],
                            npow,
                            self.axis_ratio(xp),
                            self.slope,
                            self.core_radius,
                        ),
                    )[0]
                )

            return deflection_grid

        deflection_y = calculate_deflection_component(1.0, 0)
        deflection_x = calculate_deflection_component(0.0, 1)

        return np.vstack((deflection_y, deflection_x)).T

    def convergence_func(self, grid_radius: float, xp=np) -> float:
        return self.einstein_radius_rescaled(xp) * (
            self.core_radius**2 + grid_radius**2
        ) ** (-(self.slope - 1) / 2.0)

    @staticmethod
    def potential_func(u, y, x, axis_ratio, slope, core_radius):
        r"""
        The integrand of the potential over ``u`` in [0, 1] (Keeton 2001):

        .. math::

            \frac{m \, F(u m)}{(3 - \gamma) \sqrt{1 - (1 - q^2) u}}, \qquad
            m = x^2 + \frac{y^2}{1 - (1 - q^2) u}, \qquad
            F(t) = \frac{(s^2 + t)^p - s^{2p}}{t},

        with :math:`p = (3 - \gamma) / 2`. This is the original
        :math:`(\eta / u) [(s^2 + \eta^2)^p - s^{2p}] / ((3 - \gamma) \eta \sqrt{\dots})` with
        :math:`\eta^2 = u m` divided through by :math:`\eta`, which was 0 * inf (NaN) at the centre,
        where :math:`\eta = 0` for every ``u``. :math:`F` is evaluated as
        :math:`s^{2p} {\rm expm1}(p \, {\rm log1p}(t / s^2)) / t`, without the cancellation of the
        difference at :math:`t \ll s^2`, and the integrand is 0 at the centre (:math:`m = 0`), so
        the potential is 0 there (PyAutoGalaxy#774).
        """
        shrink = 1.0 - (1.0 - axis_ratio**2) * u
        m = x**2 + y**2 / shrink

        if m == 0.0:
            return 0.0

        power = (3.0 - slope) / 2.0
        eta_squared = u * m

        if core_radius > 0.0:
            if eta_squared == 0.0:
                f = power * core_radius ** (2.0 * power - 2.0)
            else:
                f = (
                    core_radius ** (2.0 * power)
                    * np.expm1(power * np.log1p(eta_squared / core_radius**2))
                    / eta_squared
                )
        else:
            f = eta_squared ** (power - 1.0)

        return m * f / ((3.0 - slope) * shrink**0.5)

    @staticmethod
    def deflection_func(u, y, x, npow, axis_ratio, slope, core_radius):
        _eta_u = np.sqrt((u * ((x**2) + (y**2 / (1 - (1 - axis_ratio**2) * u)))))
        return (core_radius**2 + _eta_u**2) ** (-(slope - 1) / 2.0) / (
            (1 - (1 - axis_ratio**2) * u) ** (npow + 0.5)
        )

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
