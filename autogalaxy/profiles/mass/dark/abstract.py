import numpy as np
from typing import Tuple

import autoarray as aa

from autogalaxy.profiles.mass.abstract.abstract import MassProfile
from autogalaxy.cosmology.model import LensingCosmology


from autogalaxy import exc
from autogalaxy.profiles import validate


class DarkProfile:
    pass


# Inside |1 - x^2| < this window the NFW auxiliaries f(x) and g(x) use their power series
# in u = 1 - x^2 instead of the closed forms, which cancel near the scale radius x = 1.
SCALE_RADIUS_SERIES_WINDOW = 0.1
_SCALE_RADIUS_SERIES_TERMS = 16


def coord_func_u_from(grid_radius):
    """
    Return u = 1 - x^2, formed as (1 - x)(1 + x) so it keeps full relative precision
    near x = 1, where 1 - x^2 computed directly would cancel.
    """
    return (1.0 - grid_radius) * (1.0 + grid_radius)


def coord_func_g_series_from(u):
    r"""
    The NFW auxiliary function :math:`g(x) = (1 - f(x)) / (x^2 - 1)` as a power series
    in :math:`u = 1 - x^2`:

    .. math::

        g = \sum_{k \ge 0} \frac{u^k}{2k + 3} = \frac{1}{3} + \frac{u}{5} + \frac{u^2}{7} + \dots

    With :math:`s = \sqrt{u}`, :math:`f = \operatorname{arctanh}(s)/s` inside the scale
    radius and :math:`f = \arctan(\sqrt{-u})/\sqrt{-u}` outside it; both expand to
    :math:`f = 1 + u\,g`, so one series covers both sides of :math:`x = 1`.  It is
    analytic in :math:`u`, so it also gives the complex continuation the gNFW family
    uses.  Sixteen terms bound the truncation error by :math:`10^{-17}` for
    :math:`|u| \le` ``SCALE_RADIUS_SERIES_WINDOW``.
    """
    n = _SCALE_RADIUS_SERIES_TERMS
    out = 1.0 / (2.0 * n + 1.0)
    for k in range(n - 2, -1, -1):
        out = out * u + 1.0 / (2.0 * k + 3.0)
    return out


def coord_func_f_from(grid_radius, xp=np):
    """
    The NFW auxiliary function f(x): arccos(1/x) / sqrt(x^2 - 1) outside the scale radius,
    arccosh(1/x) / sqrt(1 - x^2) inside it, and 1 on it.

    Near the scale radius each closed form divides two vanishing quantities and loses
    precision (relative error ~ machine epsilon / |1 - x^2|), and the constant at x = 1
    has the wrong derivative.  Within |1 - x^2| < ``SCALE_RADIUS_SERIES_WINDOW`` the
    series f = 1 + u g(u), with u = 1 - x^2 (``coord_func_g_series_from``), is used
    instead: it is exact to round-off and smooth through x = 1.

    The result has the dtype of the input: a real radius gives a real f (each branch is
    evaluated on inputs masked into its own domain, so no branch sees a radius it is not
    defined for), and a complex radius the complex continuation the gNFW family relies on.
    """
    if isinstance(grid_radius, float) or isinstance(grid_radius, complex):
        grid_radius = xp.array([grid_radius])

    r = grid_radius

    u = coord_func_u_from(r)
    near = xp.abs(u) < SCALE_RADIUS_SERIES_WINDOW

    greater = r > 1.0
    less = r < 1.0

    r_gt = xp.where(greater & ~near, r, 2.0)
    r_lt = xp.where(less & ~near, r, 0.5)

    out_gt = xp.arccos(1.0 / r_gt) / xp.sqrt(r_gt**2 - 1.0)
    out_lt = xp.arccosh(1.0 / r_lt) / xp.sqrt(1.0 - r_lt**2)

    u_near = xp.where(near, u, 0.0)
    out_near = 1.0 + u_near * coord_func_g_series_from(u_near)

    return xp.where(
        near,
        out_near,
        xp.where(greater, out_gt, xp.where(less, out_lt, xp.ones_like(r))),
    )


# Below this x = r / r_s the NFW h(x) / x uses its cancellation-free rearrangement.
NFW_SMALL_RADIUS_SWITCH = 0.5


def nfw_h_over_x_from(grid_radius, xp=np):
    r"""
    The spherical NFW deflection term :math:`h(x) / x`, where :math:`x = r / r_s` and
    :math:`h(x) = \ln(x / 2) + f(x)`, so that :math:`\alpha(r) = 4 \kappa_s r_s \, h(x) / x`.

    Inside the scale radius :math:`f(x) = {\rm arccosh}(1/x) / s` with :math:`s = \sqrt{1 - x^2}`,
    and :math:`h(x)` evaluated as written subtracts two logarithms of size :math:`\ln(2/x)` to
    leave :math:`O(x^2 \ln x)`: it loses relative precision as :math:`\epsilon / x^2` (2e-6 at
    :math:`x = 10^{-5}`) and is NaN at :math:`x = 0`.  Below :math:`x =`
    ``NFW_SMALL_RADIUS_SWITCH`` this uses the exact rearrangement, with
    :math:`L = {\rm arccosh}(1/x) = \ln((1 + s)/x)` and :math:`1 - s = x^2 / (1 + s)`:

    .. math::

        h(x) = \ln\left(1 - \frac{x^2}{2(1 + s)}\right) + \frac{x^2 L}{(1 + s) s},

    in which neither term cancels, so :math:`h(x) / x \to 0` like :math:`x \ln(2/x)` with full
    relative precision.  At and above the switch the closed form is used unchanged; the two
    agree to round-off there, so there is no jump.

    It returns exactly 0 at :math:`x = 0` (the deflection at the centre of the profile).  Every
    branch of each ``xp.where`` is evaluated on an input inside its own domain, so the value and
    its JAX gradient are finite everywhere, including at :math:`x = 0`.
    """
    x = xp.real(grid_radius)

    is_small = x < NFW_SMALL_RADIUS_SWITCH
    is_positive = x > 0.0

    # Cancellation-free form, on 0 < x < NFW_SMALL_RADIUS_SWITCH.
    x_small = xp.where(is_small & is_positive, x, 0.25)
    s = xp.sqrt((1.0 - x_small) * (1.0 + x_small))
    d_over_x = x_small / (1.0 + s)  # (1 - s) / x
    t = -0.5 * x_small * d_over_x  # ln(1 + t) is the first term of h
    t_safe = xp.where(t == 0.0, -0.5, t)
    log1p_t_over_t = xp.where(t == 0.0, 1.0, xp.log1p(t_safe) / t_safe)
    h_over_x_small = -0.5 * d_over_x * log1p_t_over_t + xp.log(
        (1.0 + s) / x_small
    ) * d_over_x / s

    # Closed form, on x >= NFW_SMALL_RADIUS_SWITCH.
    x_large = xp.where(is_small, 1.0, x)
    h_over_x_large = (
        xp.log(x_large / 2.0) + coord_func_f_from(x_large, xp=xp)
    ) / x_large

    return xp.where(
        is_small,
        xp.where(is_positive, h_over_x_small, 0.0),
        h_over_x_large,
    )


class AbstractgNFW(MassProfile, DarkProfile):
    r"""
    Abstract base class for generalised NFW (gNFW) dark matter halo profiles.

    The three-dimensional density profile of the gNFW family is:

    .. math::

        \rho(r) = \frac{\rho_s}{(r/r_s)^{\gamma}(1 + r/r_s)^{3-\gamma}}

    where :math:`\gamma` is the inner logarithmic slope (``inner_slope``), :math:`r_s` is
    the scale radius, and :math:`\rho_s` is the characteristic density related to the
    dimensionless convergence normalisation :math:`\kappa_s` via:

    .. math::

        \kappa_s = \frac{\rho_s \, r_s}{\Sigma_{\rm crit}}

    The projected convergence is computed from this 3-D density via line-of-sight integration
    using the auxiliary coordinate functions :math:`f(x)`, :math:`g(x)`, and :math:`h(x)`,
    where :math:`x = \xi / r_s` and :math:`\xi` is the elliptical radius.

    The standard NFW profile (:class:`NFW`) is recovered for :math:`\gamma = 1`.

    References
    ----------
    - Navarro, Frenk & White 1996, ApJ, 462, 563
    - Navarro, Frenk & White 1997, ApJ, 490, 493
    - Wyithe, Turner & Spergel 2001, ApJ, 555, 504
    """

    epsrel = 1.49e-5

    # Fast path of ``gNFW.convergence_func`` for large inputs: the line-of-sight integral
    # I(eta) depends only on eta = xi / r_s, so it is evaluated with ``quad`` (relative
    # tolerance ``convergence_table_epsrel``, no absolute tolerance, substitution y = sin t)
    # on a log-spaced eta table
    # with ``convergence_table_nodes_per_decade`` nodes per decade, padded by
    # ``convergence_table_pad_decades`` either side of the input range, and interpolated with
    # a cubic spline in (log eta, log I). For inner slopes 0 <= gamma <= 2.5 and
    # 1e-5 <= eta <= 1e3 this agrees with a tight per-radius ``quad`` to better than ~1e-7
    # relative in the convergence. Inputs with fewer finite positive radii than
    # ``max(convergence_table_min_points, number of table nodes)`` use a per-radius ``quad``
    # loop over the same stable integrand at ``epsrel`` (~1e-10 accurate), so results do not
    # depend on the input size.
    convergence_table_nodes_per_decade = 20
    convergence_table_pad_decades = 0.05
    convergence_table_min_nodes = 8
    convergence_table_min_points = 100
    convergence_table_epsrel = 1.0e-10

    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        ell_comps: Tuple[float, float] = (0.0, 0.0),
        kappa_s: float = 0.05,
        inner_slope: float = 1.0,
        scale_radius: float = 1.0,
    ):
        """
        The elliptical NFW profiles, used to fit the dark matter halo of the lens.

        Parameters
        ----------
        centre
            The (y,x) arc-second coordinates of the profile centre.
        ell_comps
            The first and second ellipticity components of the elliptical coordinate system.
        kappa_s
            The overall normalization of the dark matter halo \
            (kappa_s = (rho_s * scale_radius)/lensing_critical_density)
        inner_slope
            The inner slope of the dark matter halo
        scale_radius
            The NFW scale radius as an angle on the sky in arc-seconds. For a regular NFW halo, \
            the scale radius is roughly where the log-slope of the profile changes from -1 to -3.
        """

        super().__init__(centre=centre, ell_comps=ell_comps)

        self.kappa_s = kappa_s
        validate.validate_scale_radius(scale_radius=scale_radius)
        self.scale_radius = scale_radius
        self.inner_slope = inner_slope

    def __model_valid__(self, xp=np):
        """
        Whether the `scale_radius` is also one which the constructor accepts (see `EllProfile.__model_valid__`).
        """
        return xp.logical_and(
            super().__model_valid__(xp=xp),
            validate.is_valid_scale_radius(getattr(self, "scale_radius", None), xp=xp),
        )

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

        grid_eta = self.elliptical_radii_grid_from(grid=grid, xp=xp, **kwargs)

        return self.convergence_func(grid_radius=grid_eta, xp=xp)

    def density_3d_func(self, r, xp=np):
        x = r.array / self.scale_radius

        rho_at_scale_radius = (
            self.kappa_s / self.scale_radius
        )  # density parameter of 3D gNFW

        return (
            rho_at_scale_radius
            * x ** (-self.inner_slope)
            * (1.0 + x) ** (self.inner_slope - 3.0)
        )

    def coord_func_f(self, grid_radius: np.ndarray, xp=np) -> np.ndarray:
        return coord_func_f_from(grid_radius, xp=xp)

    def coord_func_g(self, grid_radius: np.ndarray, xp=np) -> np.ndarray:
        """
        Vectorized version of the original looped `coord_func_g_jit`.

        Applies conditional logic element-wise:
          - if r > 1: g = (1 - f_r) / (r^2 - 1)
          - if r < 1: g = (f_r - 1) / (1 - r^2)
          - else:     g = 1/3

        Within |1 - r^2| < ``SCALE_RADIUS_SERIES_WINDOW`` the power series in
        u = 1 - r^2 replaces all three, since the closed forms cancel near r = 1.

        Parameters
        ----------
        grid_radius : np.ndarray
            The input grid radius values.
        f_r : np.ndarray
            Precomputed values from `coord_func_f`.
        g : np.ndarray
            Output array (will be overwritten).

        Returns
        -------
        np.ndarray
            The updated `g` array.
        """
        # Convert single values to JAX arrays
        if isinstance(grid_radius, (float, complex)):
            grid_radius = xp.array([grid_radius], dtype=xp.complex64)

        # Evaluate f_r
        f_r = self.coord_func_f(grid_radius=grid_radius, xp=xp)

        r = xp.real(grid_radius)
        r2 = r**2

        # Each closed form divides by (r^2 - 1), which vanishes on the scale radius, and
        # cancels near it: within the series window use g's power series in u = 1 - r^2
        # (``coord_func_g_series_from``) instead.  Mask each closed form's denominator into
        # its own domain, away from the window, so no excluded point is divided by zero.
        u = coord_func_u_from(grid_radius)
        near = xp.abs(u) < SCALE_RADIUS_SERIES_WINDOW

        greater = (r > 1.0) & ~near
        less = (r < 1.0) & ~near

        r2_gt = xp.where(greater, r2, 2.0)
        r2_lt = xp.where(less, r2, 0.5)

        u_near = xp.where(near, u, 0.0)

        return xp.where(
            near,
            coord_func_g_series_from(u_near),
            xp.where(
                greater,
                (1.0 - f_r) / (r2_gt - 1.0),
                xp.where(
                    less,
                    (f_r - 1.0) / (1.0 - r2_lt),
                    1.0 / 3.0,
                ),
            ),
        )

    def coord_func_h(self, grid_radius, xp=np):
        """
        The NFW auxiliary function h(x) = ln(x / 2) + f(x) for a real radius, evaluated through
        ``nfw_h_over_x_from`` so it keeps full relative precision near x = 0 and is 0 there.
        """
        grid_radius = xp.real(grid_radius)
        return grid_radius * nfw_h_over_x_from(grid_radius, xp=xp)

    def rho_at_scale_radius_solar_mass_per_kpc3(
        self, redshift_object, redshift_source, cosmology: LensingCosmology = None
    ):
        """
        The Cosmic average density is defined at the redshift of the profile.
        """
        cosmology = cosmology or self.cosmology_in_use

        critical_surface_density = cosmology.critical_surface_density_between_redshifts_solar_mass_per_kpc2_from(
            redshift_0=redshift_object, redshift_1=redshift_source
        )

        kpc_per_arcsec = cosmology.kpc_per_arcsec_from(redshift=redshift_object)

        return (
            self.kappa_s
            * critical_surface_density
            / (self.scale_radius * kpc_per_arcsec)
        )

    def delta_concentration(
        self,
        redshift_object,
        redshift_source,
        redshift_of_cosmic_average_density="profile",
        cosmology: LensingCosmology = None,
    ):
        cosmology = cosmology or self.cosmology_in_use

        if redshift_of_cosmic_average_density == "profile":
            redshift_calc = redshift_object
        elif redshift_of_cosmic_average_density == "local":
            redshift_calc = 0.0
        else:
            raise exc.UnitsException(
                "The redshift of the cosmic average density haas been specified as an invalid "
                "string. Must be {local, profile}"
            )

        cosmic_average_density = (
            cosmology.cosmic_average_density_solar_mass_per_kpc3_from(
                redshift=redshift_calc
            )
        )

        rho_scale_radius = self.rho_at_scale_radius_solar_mass_per_kpc3(
            redshift_object=redshift_object,
            redshift_source=redshift_source,
            cosmology=cosmology,
        )

        return rho_scale_radius / cosmic_average_density

    def concentration(
        self,
        redshift_profile,
        redshift_source,
        redshift_of_cosmic_average_density="profile",
        cosmology: LensingCosmology = None,
        xp=np,
    ):
        """
        Computes the halo concentration, `c_{200c}`: the radius within which the mean density is
        200 times the critical density, in units of the scale radius.

        The 200 overdensity is relative to the critical density of the Universe
        (``cosmic_average_density_solar_mass_per_kpc3_from`` returns
        the critical density at redshift z), not the mean matter density.
        """
        cosmology = cosmology or self.cosmology_in_use

        delta_concentration = self.delta_concentration(
            redshift_object=redshift_profile,
            redshift_source=redshift_source,
            redshift_of_cosmic_average_density=redshift_of_cosmic_average_density,
            cosmology=cosmology,
        )

        return self._concentration_from(delta_concentration=delta_concentration, xp=xp)

    def _concentration_from(self, delta_concentration, xp=np):
        """
        Solves the NFW relation for the concentration. A profile whose enclosed mass is not that of
        an NFW overrides this.
        """
        from scipy.optimize import fsolve

        return fsolve(
            func=self.concentration_func,
            x0=10.0,
            args=(delta_concentration, xp),
        )[0]

    @staticmethod
    def concentration_func(concentration, delta_concentration, xp=np):
        return (
            200.0
            / 3.0
            * (
                concentration
                * concentration
                * concentration
                / (xp.log(1 + concentration) - concentration / (1 + concentration))
            )
            - delta_concentration
        )

    def radius_at_200(
        self,
        redshift_object,
        redshift_source,
        redshift_of_cosmic_average_density="profile",
        cosmology: LensingCosmology = None,
        xp=np,
    ):
        """
        Returns `r_{200c}` for this halo in **arcseconds**: the radius within which
        the mean density is 200 times the critical density.
        """
        cosmology = cosmology or self.cosmology_in_use

        concentration = self.concentration(
            redshift_profile=redshift_object,
            redshift_source=redshift_source,
            redshift_of_cosmic_average_density=redshift_of_cosmic_average_density,
            cosmology=cosmology,
            xp=xp,
        )

        return concentration * self.scale_radius

    def mass_at_200_solar_masses(
        self,
        redshift_object,
        redshift_source,
        redshift_of_cosmic_average_density="profile",
        cosmology: LensingCosmology = None,
        xp=np,
    ):
        """
        Returns `M_{200c}` of this halo, in solar masses, at the given cosmology:
        the mass within the radius where the mean density is 200 times the critical
        density of the Universe (not the mean matter density).
        """
        cosmology = cosmology or self.cosmology_in_use

        if redshift_of_cosmic_average_density == "profile":
            redshift_calc = redshift_object
        elif redshift_of_cosmic_average_density == "local":
            redshift_calc = 0.0
        else:
            raise exc.UnitsException(
                "The redshift of the cosmic average density haas been specified as an invalid "
                "string. Must be {local, profile}"
            )

        cosmic_average_density = (
            cosmology.cosmic_average_density_solar_mass_per_kpc3_from(
                redshift=redshift_calc
            )
        )

        radius_at_200 = self.radius_at_200(
            redshift_object=redshift_object,
            redshift_source=redshift_source,
            redshift_of_cosmic_average_density=redshift_of_cosmic_average_density,
            cosmology=cosmology,
            xp=xp,
        )

        kpc_per_arcsec = cosmology.kpc_per_arcsec_from(redshift=redshift_object)

        radius_at_200_kpc = radius_at_200 * kpc_per_arcsec

        return (
            200.0
            * ((4.0 / 3.0) * xp.pi)
            * cosmic_average_density
            * (radius_at_200_kpc**3.0)
        )

    @property
    def ellipticity_rescale(self):
        return 1.0 - ((1.0 - self.axis_ratio()) / 2.0)
