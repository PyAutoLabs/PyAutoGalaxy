from typing import Tuple

from autogalaxy.cosmology.model import LensingCosmology
from autogalaxy.profiles.mass.abstract.backend import xp_from
from autogalaxy.profiles.mass.dark import mcr_util
from autogalaxy.profiles.mass.stellar.sersic import Sersic, sersic_total_light_from


class SersicStellarMass(Sersic):
    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        ell_comps: Tuple[float, float] = (0.0, 0.0),
        intensity: float = 1.0,
        effective_radius: float = 0.6,
        sersic_index: float = 4.0,
        stellar_mass: float = 1.0e11,
        redshift_object: float = 0.5,
        redshift_source: float = 1.0,
        cosmology: LensingCosmology = None,
    ):
        r"""
        Elliptical Sersic stellar mass profile set by its total stellar mass in solar masses.

        `stellar_mass` replaces the `mass_to_light_ratio` of :class:`Sersic`, which follows as

        .. math::

            \Upsilon = \frac{M_*}{\Sigma_{\rm cr} \, L},

        where :math:`L` is the total light of the profile (see `sersic_total_light_from`) and
        :math:`\Sigma_{\rm cr}` the critical surface density in solar masses per arcsec^2, for the two
        redshifts and the cosmology.

        The total is the integral of the convergence to infinity. The deflection angles are computed
        from an approximation to the convergence, whose total differs from it by up to 2% for a
        `sersic_index` of 6 and by less for lower values.

        The `intensity` cancels out of the mass: it changes `mass_to_light_ratio` but not the
        convergence. It is an argument so that the light and mass profile which inherits from
        this one can share it with its light, and is fixed to 1.0 by default in a model which
        uses this profile for the mass only.

        Parameters
        ----------
        centre
            The (y,x) arc-second coordinates of the profile centre.
        ell_comps
            The first and second ellipticity components of the elliptical coordinate system.
        intensity
            Overall intensity normalisation at the effective radius (electrons per second),
            which has no effect on the mass.
        effective_radius
            The effective (half-light) radius in arcseconds.
        sersic_index
            The Sersic index controlling profile concentration (lower -> less concentrated,
            higher -> more concentrated).
        stellar_mass
            The total stellar mass, in solar masses.
        redshift_object
            The redshift of the galaxy, used to convert its mass to angular units.
        redshift_source
            The redshift of the source, used to compute the critical surface density.
        cosmology
            The cosmology used to convert the stellar mass to lensing units. If it is not input, that of the
            `Tracer` the profile is in is used (see `profiles.mass.abstract.cosmology`).
        """
        super().__init__(
            centre=centre,
            ell_comps=ell_comps,
            intensity=intensity,
            effective_radius=effective_radius,
            sersic_index=sersic_index,
        )

        self.stellar_mass = stellar_mass
        self.redshift_object = redshift_object
        self.redshift_source = redshift_source
        self.cosmology = cosmology

        # `stellar_mass` and `intensity` only multiply the result, so when they alone are traced the
        # light is a constant.
        light = sersic_total_light_from(
            effective_radius=effective_radius,
            sersic_index=sersic_index,
            xp=xp_from(effective_radius, sersic_index),
        )

        self.mass_to_light_ratio = stellar_mass / (
            mcr_util.critical_surface_density_arcsec2_from(
                redshift_object=redshift_object,
                redshift_source=redshift_source,
                cosmology=cosmology,
                xp=xp_from(redshift_object, redshift_source, cosmology),
            )
            * intensity
            * light
        )
