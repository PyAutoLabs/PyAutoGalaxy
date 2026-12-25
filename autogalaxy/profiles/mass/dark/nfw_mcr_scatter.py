from autogalaxy.cosmology.model import LensingCosmology
from autogalaxy.profiles.mass.dark.nfw import NFWSph
from autogalaxy.profiles.mass.dark.nfw import NFW

from autogalaxy.profiles.mass.dark import mcr_util


def _nfw_ludlow_native_from(
    mass_at_200: float = 1e9,
    scatter_sigma: float = 0.0,
    redshift_object: float = 0.5,
    redshift_source: float = 1.0,
    cosmology: LensingCosmology = None,
):
    """
    The NFW `kappa_s` and `scale_radius` of a halo of mass `mass_at_200`, with its concentration from
    the Ludlow mass-concentration relation shifted by `scatter_sigma`.

    Parameters
    ----------
    mass_at_200
        The mass of the halo within the radius enclosing 200 times the critical density of the Universe
        at its redshift, in solar masses.
    scatter_sigma
        The scatter of the concentration about the Ludlow mass-concentration relation, in units of its
        standard deviation (0.15 dex): the log10 concentration is shifted by `0.15 * scatter_sigma`.
    redshift_object
        The redshift of the halo, used to convert its physical mass and radii to arc-seconds.
    redshift_source
        The redshift of the source, used to compute the critical surface density.
    cosmology
        The cosmology used to convert the halo's physical units to lensing units. If it is not input, that of the
        `Tracer` the profile is in is used (see `profiles.mass.abstract.cosmology`).
    """
    kappa_s, scale_radius, radius_at_200 = mcr_util.kappa_s_and_scale_radius_for_ludlow(
        mass_at_200=mass_at_200,
        scatter_sigma=scatter_sigma,
        redshift_object=redshift_object,
        redshift_source=redshift_source,
        cosmology=cosmology,
    )

    return {"kappa_s": kappa_s, "scale_radius": scale_radius}


class NFWMCRScatterLudlowSph(NFWSph, native_from=_nfw_ludlow_native_from):
    """
    The spherical NFW profile parameterised by its mass at 200 times the critical density, with its
    concentration given by the Ludlow mass-concentration relation and an input scatter.

    In new models use :class:`NFWM200Sph`, which gives the same halo with
    `c200=Ludlow16(scatter_sigma=...)`.
    """


class NFWMCRScatterLudlow(NFW, native_from=_nfw_ludlow_native_from):
    """
    The elliptical NFW profile parameterised by its mass at 200 times the critical density, with its
    concentration given by the Ludlow mass-concentration relation and an input scatter.

    In new models use :class:`NFWM200`, which gives the same halo with
    `c200=Ludlow16(scatter_sigma=...)`.
    """
