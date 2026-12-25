import numpy as np

from typing import List, Tuple

from autoarray import Grid2D

import autoarray as aa

from autogalaxy.profiles.mass.abstract.abstract import MassProfile

from autogalaxy.profiles.mass.abstract.cse import (
    CSESpec,
    MassProfileCSE,
)
from autogalaxy.profiles.mass.stellar.abstract import StellarProfile
from autogalaxy.profiles import validate
from autogalaxy.profiles import radial


def cse_settings_from(
    effective_radius, sersic_index, sersic_constant, mass_to_light_gradient, xp=np
):
    """
    Return the radial fitting range (``upper_dex`` / ``lower_dex``) and the CSE
    decomposition resolution (``total_cses`` / ``sample_points``) used to decompose
    a Sersic convergence profile into cored steep ellipsoids.

    Both the standard (``mass_to_light_gradient <= 0.5``) ranges and the steep-gradient
    (``mass_to_light_gradient > 0.5``, radial-gradient Sersic profiles) ranges are written
    branch-free using ``xp`` (``jnp.where`` / ``jnp.log10`` under JAX), and the two are
    selected with ``xp.where`` on the gradient. This lets the profile trace inside
    ``jax.jit`` when ``sersic_index``, ``effective_radius`` or ``mass_to_light_gradient``
    are tracers: Python ``if`` statements cannot branch on a tracer value. ``jax.jit``
    also requires static array shapes, so ``total_cses`` / ``sample_points`` are frozen
    to the conservative maximum previously used on either path (50 / 80) rather than
    tuned per Sersic index.

    The deflections beyond the fitted range are an extrapolation, so the standard range
    ends where the convergence is negligible, at a multiple of the effective radius and
    not at a fixed radius in arcseconds.
    """
    # Static shapes for jax.jit: frozen to the former per-index maximum. More CSEs make the
    # fit worse conditioned: at 60, NumPy and JAX deflections differ by up to 7e-4.
    total_cses = 50
    sample_points = 80

    # Standard ranges (mass_to_light_gradient <= 0.5).
    log_effective_radius = xp.log10(effective_radius)

    # The convergence at the end of the range is exp(-21) of its central value or exp(-15)
    # of its value at the effective radius, whichever is further out. The second applies
    # above an index of 3.2, where exp(-21) of the steep centre leaves too much of the
    # mass outside (10 per cent at an index of 8).
    upper_exponent = xp.maximum(21.0, sersic_constant + 15.0)
    base_upper_dex = xp.log10((upper_exponent / sersic_constant) ** sersic_index)

    # upper_dex / lower_dex select the per-index ranges branch-free, so a tracer
    # sersic_index traces.
    standard_upper_dex = xp.where(
        sersic_index <= 0.8,
        xp.log10((16.0 / sersic_constant) ** sersic_index),
        xp.where(
            sersic_index <= 0.9,
            xp.log10((18.0 / sersic_constant) ** sersic_index),
            base_upper_dex,
        ),
    )
    standard_lower_dex = xp.where(
        sersic_index <= 0.8,
        4.0 + log_effective_radius,
        xp.where(
            sersic_index <= 0.9,
            4.3 + log_effective_radius,
            xp.where(
                sersic_index > 3.8,
                4.7 + log_effective_radius,
                3.7 + log_effective_radius,
            ),
        ),
    )

    # Steep-gradient ranges (mass_to_light_gradient > 0.5), the same values as the
    # former nested if/else on effective_radius > 0.2 and the Sersic index.
    large_upper_dex = xp.minimum(
        xp.log10((18.0 / sersic_constant) ** sersic_index), 1.1
    )
    large_lower_dex = xp.where(sersic_index > 3.8, 6.5, 6.0)
    small_upper_dex = xp.where(
        sersic_index <= 1.2, 1.0, xp.where(sersic_index > 3.8, 1.5, 1.1)
    )
    small_lower_dex = xp.where(sersic_index <= 1.2, 4.5, 6.0)

    is_large = effective_radius > 0.2
    gradient_upper_dex = xp.where(is_large, large_upper_dex, small_upper_dex)
    gradient_lower_dex = xp.where(is_large, large_lower_dex, small_lower_dex)

    is_steep_gradient = mass_to_light_gradient > 0.5
    upper_dex = xp.where(is_steep_gradient, gradient_upper_dex, standard_upper_dex)
    lower_dex = xp.where(is_steep_gradient, gradient_lower_dex, standard_lower_dex)

    return upper_dex, lower_dex, total_cses, sample_points


def sersic_total_light_from(effective_radius, sersic_index, xp=np):
    r"""
    The total light of a Sersic profile of unit `intensity`, integrated to infinity:

    .. math::

        L = 2 \pi n R_{\rm e}^2 \, e^{b_n} \, b_n^{-2n} \, \Gamma(2n)

    It does not depend on the axis ratio, because the effective radius is that of a circle with the
    same area as the half-light ellipse.

    Parameters
    ----------
    effective_radius
        The effective (half-light) radius in arcseconds.
    sersic_index
        The Sersic index.
    xp
        The array module (`numpy` or `jax.numpy`).
    """
    if xp is np:
        from scipy.special import gammaln
    else:
        from jax.scipy.special import gammaln

    sersic_constant = radial.sersic_constant(sersic_index)

    return (
        2.0
        * np.pi
        * sersic_index
        * effective_radius**2
        * xp.exp(
            sersic_constant
            - 2.0 * sersic_index * xp.log(sersic_constant)
            + gammaln(2.0 * sersic_index)
        )
    )


class AbstractSersic(MassProfile, MassProfileCSE, StellarProfile):
    r"""
    Abstract base class for Sérsic stellar mass profiles.

    The convergence of a Sérsic mass profile is proportional to the Sérsic surface
    brightness profile scaled by a constant mass-to-light ratio:

    .. math::

        \kappa(R) = \Upsilon \, I_e \exp\!\left\{
            -b_n \left[\left(\frac{R}{R_e}\right)^{1/n} - 1\right]
        \right\}

    where :math:`\Upsilon` is the mass-to-light ratio (``mass_to_light_ratio``),
    :math:`I_e` is the intensity at the effective radius (``intensity``),
    :math:`R_e` is the effective (half-light) radius (``effective_radius``), :math:`n` is
    the Sérsic index (``sersic_index``), and :math:`b_n` is a constant that ensures the
    effective radius encloses half the total luminosity (approximated by a polynomial in
    :math:`n`).

    Deflection angles and the lensing potential are computed via a cored-steep-ellipsoid
    (CSE) decomposition following Oguri (2021).

    References
    ----------
    - Sérsic 1963, Boletin de la Asociacion Argentina de Astronomia, 6, 41
    - Oguri 2021, PASP, 133, 074504  (arXiv:2106.11464)
    """

    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        ell_comps: Tuple[float, float] = (0.0, 0.0),
        intensity: float = 0.1,
        effective_radius: float = 0.6,
        sersic_index: float = 0.6,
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
            Overall intensity normalisation :math:`I_e` at the effective radius
            (electrons per second).
        effective_radius
            The effective (half-light) radius :math:`R_e` in arcseconds.
        sersic_index
            The Sérsic index :math:`n` controlling profile concentration
            (lower -> less concentrated, higher -> more concentrated).
        mass_to_light_ratio
            The mass-to-light ratio :math:`\Upsilon` in solar units.
        """
        super(AbstractSersic, self).__init__(centre=centre, ell_comps=ell_comps)
        super(MassProfile, self).__init__(centre=centre, ell_comps=ell_comps)
        self.mass_to_light_ratio = mass_to_light_ratio
        self.intensity = intensity
        self.effective_radius = effective_radius
        validate.validate_sersic_index(sersic_index=sersic_index)
        self.sersic_index = sersic_index

    def convergence_amplitude(self):
        r"""
        The amplitude multiplying the unit Sersic function in this profile's convergence,
        :math:`\Upsilon I_e` (the mass-to-light ratio times the intensity).

        A stellar profile with another normalisation (for example one set by an aperture
        mass) overrides this method; the CSE decomposition of the convergence reads it.
        `convergence_func` applies the same amplitude as `mass_to_light_ratio` times
        `image_2d_via_radii_from` (that is, times `intensity`), keeping the order of its
        multiplications, so an override must be consistent with `intensity` there too.
        """
        return self.mass_to_light_ratio * self._mass_intensity

    def deflections_yx_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        return self.deflections_2d_via_cse_from(grid=grid, xp=xp, **kwargs)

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
            self.eccentric_radii_grid_from(grid=grid, xp=xp, **kwargs), xp=xp
        )

    def convergence_func(self, grid_radius: float, xp=np) -> float:
        # Mass-to-light ratio times (intensity times the Sersic function): the same amplitude as
        # `convergence_amplitude`, multiplied in this order so its values do not change in the last bits
        # (declare-once refactor, decision D1, 2026-11-30).
        # Named explicitly, because a light and mass profile's own `image_2d_via_radii_from` is that of its light.
        return self.mass_to_light_ratio * AbstractSersic.image_2d_via_radii_from(
            self, grid_radius, xp=xp
        )

    def potential_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        The lensing potential, from the same CSE decomposition as the deflections, so that
        its gradient is `deflections_yx_2d_from`.
        """
        return self.potential_2d_via_cse_from(grid=grid, xp=xp, **kwargs)

    def image_2d_via_radii_from(self, radius: np.ndarray, xp=np):
        """
        Returns the intensity of the profile at a given radius.

            Parameters
            ----------
            radius
                The distance from the centre of the profile.
        """
        return self._mass_intensity * radial.sersic(
            radii=radius,
            effective_radius=self.effective_radius,
            sersic_index=self.sersic_index,
            sersic_constant=self.sersic_constant,
            xp=xp,
        )

    def cse_spec(self, grid_radii: np.ndarray, xp=np) -> CSESpec:
        """
        The convergence is decomposed into CSEs fitted to the Sersic function of the
        axis-ratio-scaled effective radius, over the range and with the numbers of CSEs and
        sample points that `cse_settings_from` gives for this Sersic index.
        """
        upper_dex, lower_dex, total_cses, sample_points = cse_settings_from(
            effective_radius=self.effective_radius,
            sersic_index=self.sersic_index,
            sersic_constant=self.sersic_constant,
            mass_to_light_gradient=0.0,
            xp=xp,
        )

        scaled_effective_radius = self.effective_radius / xp.sqrt(self.axis_ratio(xp))
        radii_min = scaled_effective_radius / 10.0**lower_dex
        radii_max = scaled_effective_radius * 10.0**upper_dex

        def sersic_2d(r):
            return self.convergence_amplitude() * radial.sersic(
                radii=r,
                effective_radius=scaled_effective_radius,
                sersic_index=self.sersic_index,
                sersic_constant=self.sersic_constant,
                xp=xp,
            )

        return CSESpec(
            func=sersic_2d,
            radii_min=radii_min,
            radii_max=radii_max,
            total_cses=total_cses,
            sample_points=sample_points,
        )

    @property
    def sersic_constant(self):
        """A parameter derived from Sersic index which ensures that effective radius contains 50% of the profile's
        total integrated light.
        """
        return radial.sersic_constant(self.sersic_index)

    @property
    def ellipticity_rescale(self):
        return 1.0 - ((1.0 - self.axis_ratio()) / 2.0)

    @property
    def elliptical_effective_radius(self):
        """
        The effective_radius of a Sersic light profile is defined as the circular effective radius. This is the \
        radius within which a circular aperture contains half the profiles's total integrated light. For elliptical \
        systems, this won't robustly capture the light profile's elliptical shape.

        The elliptical effective radius instead describes the major-axis radius of the ellipse containing \
        half the light, and may be more appropriate for highly flattened systems like disk galaxies.
        """
        return self.effective_radius / np.sqrt(self.axis_ratio())


class Sersic(AbstractSersic, MassProfileCSE):
    r"""
    Elliptical Sérsic stellar mass profile.

    Inherits the full Sérsic convergence and CSE deflection-angle machinery from
    :class:`AbstractSersic`.  The convergence is:

    .. math::

        \kappa(R) = \Upsilon \, I_e \exp\!\left\{
            -b_n \left[\left(\frac{R}{R_e}\right)^{1/n} - 1\right]
        \right\}

    where :math:`R` is the elliptical radius, :math:`\Upsilon` is the mass-to-light
    ratio, :math:`I_e` is the intensity at the effective radius :math:`R_e`, and
    :math:`b_n` is determined from the Sérsic index :math:`n`.

    References
    ----------
    - Sérsic 1963, Boletin de la Asociacion Argentina de Astronomia, 6, 41
    - Oguri 2021, PASP, 133, 074504  (arXiv:2106.11464)
    """

    pass

    def stellar_mass_solar_masses(
        self, redshift_object, redshift_source, cosmology=None, xp=np
    ):
        """
        The total stellar mass of the profile in solar masses, its convergence integrated to infinity.

        Parameters
        ----------
        redshift_object
            The redshift of the galaxy.
        redshift_source
            The redshift of the source.
        cosmology
            The cosmology; that of this profile if not given (see `cosmology_in_use`).
        xp
            The array module (`numpy` or `jax.numpy`).
        """
        from autogalaxy.profiles.mass.dark import mcr_util

        return (
            self.mass_to_light_ratio
            * self._mass_intensity
            * sersic_total_light_from(
                effective_radius=self.effective_radius,
                sersic_index=self.sersic_index,
                xp=xp,
            )
            * mcr_util.critical_surface_density_arcsec2_from(
                redshift_object=redshift_object,
                redshift_source=redshift_source,
                cosmology=cosmology or self.cosmology_in_use,
                xp=xp,
            )
        )


class SersicSph(Sersic, fixed={"ell_comps": (0.0, 0.0)}):
    r"""
    Spherical Sérsic stellar mass profile.

    A special case of :class:`Sersic` with no ellipticity (:math:`q = 1`).  The
    convergence is evaluated on a circular radial grid:

    .. math::

        \kappa(r) = \Upsilon \, I_e \exp\!\left\{
            -b_n \left[\left(\frac{r}{R_e}\right)^{1/n} - 1\right]
        \right\}

    References
    ----------
    - Sérsic 1963, Boletin de la Asociacion Argentina de Astronomia, 6, 41
    """
