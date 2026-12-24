from typing import Tuple

from autogalaxy.profiles.mass.abstract.backend import xp_from
from autogalaxy.profiles.mass.dark.nfw import NFWSph
from autogalaxy.cosmology.model import Planck15
from autogalaxy.profiles.mass.dark import mcr_util


def kappa_s_and_scale_radius(
    virial_mass,
    concentration,
    virial_overdens,
    redshift_object,
    redshift_source,
):
    """
    Computes kappa_s and scale radius for an NFW halo given virial mass and concentration.

    No astropy.units required. JAX-traceable: when any input is a JAX array or tracer the
    computation uses ``jax.numpy``, otherwise NumPy.

    Assumes:
    - virial_mass in Msun
    - critical_density in Msun / kpc^3
    - critical_surface_density in Msun / kpc^2
    - kpc_per_arcsec in kpc / arcsec
    """

    xp = xp_from(
        virial_mass, concentration, virial_overdens, redshift_object, redshift_source
    )

    # Msun / kpc^3, Msun / kpc^2, kpc / arcsec
    cosmic_average_density, critical_surface_density, kpc_per_arcsec = (
        mcr_util.lensing_units_from(
            redshift_object=redshift_object,
            redshift_source=redshift_source,
            cosmology=Planck15(),
            xp=xp,
        )
    )

    # Virial radius r_vir in kpc
    virial_radius = (
        virial_mass / (virial_overdens * cosmic_average_density * (4.0 * xp.pi / 3.0))
    ) ** (1.0 / 3.0)

    # Characteristic overdensity factor
    de_c = (
        virial_overdens
        / 3.0
        * (
            concentration**3
            / (xp.log(1.0 + concentration) - concentration / (1.0 + concentration))
        )
    )

    # Scale radius in kpc
    scale_radius_kpc = virial_radius / concentration

    # Characteristic density rho_s in Msun / kpc^3
    rho_s = cosmic_average_density * de_c

    # Dimensionless lensing normalization
    kappa_s = rho_s * scale_radius_kpc / critical_surface_density

    # Scale radius in arcsec
    scale_radius = scale_radius_kpc / kpc_per_arcsec

    return kappa_s, scale_radius, virial_radius


class NFWVirialMassConcSph(NFWSph):
    """
    The spherical NFW profile parameterised by its virial mass and concentration.

    For an overdensity of 200, use :class:`NFWM200Sph` in new models: with `c200=concentration` it gives
    the same halo.
    """

    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        virial_mass: float = 1e12,
        concentration: float = 10,
        virial_overdens: float = 200,
        redshift_object: float = 0.5,
        redshift_source: float = 1.0,
    ):
        """
        Spherical NFW profile initialized with the mass and concentration of the halo.

        Parameters
        ----------
        centre
            The (y,x) arc-second coordinates of the profile centre.
        virial_mass
            The virial mass of the dark matter halo.
        concentration
            The concentration of the dark matter halo.
        virial_overdens
            The virial overdensity.
        """
        self.virial_mass = virial_mass
        self.concentration = concentration
        self.virial_overdens = virial_overdens

        (
            kappa_s,
            scale_radius,
            virial_radius,
        ) = kappa_s_and_scale_radius(
            virial_mass=virial_mass,
            concentration=concentration,
            virial_overdens=virial_overdens,
            redshift_object=redshift_object,
            redshift_source=redshift_source,
        )

        super().__init__(centre=centre, kappa_s=kappa_s, scale_radius=scale_radius)
