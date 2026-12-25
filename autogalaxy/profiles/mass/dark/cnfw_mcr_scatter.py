from autogalaxy.cosmology.model import LensingCosmology
from autogalaxy.profiles.mass.dark.cnfw import cNFW, cNFWSph

from autogalaxy.profiles.mass.dark import mcr_util


def _cnfw_ludlow_native_from(
    mass_at_200: float = 1e9,
    scatter_sigma: float = 0.0,
    f_c: float = 0.01,
    redshift_object: float = 0.5,
    redshift_source: float = 1.0,
    cosmology: LensingCosmology = None,
):
    """
    The cored NFW `kappa_s`, `scale_radius` and `core_radius` of a halo of mass `mass_at_200`, with its
    concentration from the Ludlow mass-concentration relation shifted by `scatter_sigma` and its core
    radius the fraction `f_c` of its scale radius.

    Parameters
    ----------
    mass_at_200
        The mass of the halo within the radius enclosing 200 times the critical density of the Universe
        at its redshift, in solar masses.
    scatter_sigma
        The scatter of the concentration about the Ludlow mass-concentration relation, in units of its
        standard deviation (0.15 dex): the log10 concentration is shifted by `0.15 * scatter_sigma`.
    f_c
        The core radius as a fraction of the scale radius.
    redshift_object
        The redshift of the halo, used to convert its physical mass and radii to arc-seconds.
    redshift_source
        The redshift of the source, used to compute the critical surface density.
    cosmology
        The cosmology used to convert the halo's physical units to lensing units. If it is not input, that of the
        `Tracer` the profile is in is used (see `profiles.mass.abstract.cosmology`).
    """
    (
        kappa_s,
        scale_radius,
        core_radius,
        radius_at_200,
    ) = mcr_util.kappa_s_scale_radius_and_core_radius_for_ludlow(
        mass_at_200=mass_at_200,
        scatter_sigma=scatter_sigma,
        f_c=f_c,
        redshift_object=redshift_object,
        redshift_source=redshift_source,
        cosmology=cosmology,
    )

    return {
        "kappa_s": kappa_s,
        "scale_radius": scale_radius,
        "core_radius": core_radius,
    }


class cNFWMCRScatterLudlow(cNFW, native_from=_cnfw_ludlow_native_from):
    """
    The elliptical cored NFW profile parameterised by its mass at 200 times the critical density, with its
    concentration given by the Ludlow mass-concentration relation and an input scatter.

    In new models use :class:`cNFWM200`, which gives the same halo with
    `c200=Ludlow16(scatter_sigma=...)`.
    """


class cNFWMCRScatterLudlowSph(cNFWSph, native_from=_cnfw_ludlow_native_from):
    """
    The spherical cored NFW profile parameterised by its mass at 200 times the critical density, with its
    concentration given by the Ludlow mass-concentration relation and an input scatter.

    In new models use :class:`cNFWM200Sph`, which gives the same halo with
    `c200=Ludlow16(scatter_sigma=...)`.
    """
