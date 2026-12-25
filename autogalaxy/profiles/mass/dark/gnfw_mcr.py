from autogalaxy.cosmology.model import LensingCosmology
from autogalaxy.profiles.mass.dark.gnfw import gNFW

from autogalaxy.profiles.mass.dark import mcr_util


def _gnfw_ludlow_native_from(
    mass_at_200: float = 1e9,
    redshift_object: float = 0.5,
    redshift_source: float = 1.0,
    inner_slope: float = 1.0,
    cosmology: LensingCosmology = None,
):
    """
    The gNFW `kappa_s`, `scale_radius` and `inner_slope` of a halo of mass `mass_at_200` (its 3D mass
    inside r200 for every `inner_slope`), with its concentration c = r200 / r_s from the Ludlow et al. 2016
    mass-concentration relation, so that `inner_slope=1` gives the `NFWMCRLudlow` halo (see
    `mcr_util.kappa_s_and_scale_radius_for_ludlow_gnfw`).

    Parameters
    ----------
    mass_at_200
        The mass of the halo within the radius enclosing 200 times the critical density of the Universe
        at its redshift, in solar masses.
    redshift_object
        The redshift of the halo, used to convert its physical mass and radii to arc-seconds.
    redshift_source
        The redshift of the source, used to compute the critical surface density.
    inner_slope
        The inner logarithmic density slope gamma of the gNFW profile (gamma < 3).
    cosmology
        The cosmology used to convert the halo's physical units to lensing units. If it is not input, that of the
        `Tracer` the profile is in is used (see `profiles.mass.abstract.cosmology`).
    """
    kappa_s, scale_radius, radius_at_200 = (
        mcr_util.kappa_s_and_scale_radius_for_ludlow_gnfw(
            mass_at_200=mass_at_200,
            scatter_sigma=0.0,
            redshift_object=redshift_object,
            redshift_source=redshift_source,
            cosmology=cosmology,
            inner_slope=inner_slope,
        )
    )

    return {
        "kappa_s": kappa_s,
        "inner_slope": inner_slope,
        "scale_radius": scale_radius,
    }


class gNFWMCRLudlow(gNFW, native_from=_gnfw_ludlow_native_from):
    """
    Elliptical gNFW profile whose `kappa_s` and `scale_radius` follow from `mass_at_200`
    through the Ludlow et al. 2016 mass-concentration relation.

    The 3D mass inside r200 equals `mass_at_200` for every `inner_slope`, so a prior on
    `mass_at_200` is a prior on M200. The Ludlow concentration is taken as c = r200 / r_s, so
    `scale_radius` does not depend on `inner_slope` and `inner_slope=1` gives the
    `NFWMCRLudlow` halo (see `mcr_util.kappa_s_and_scale_radius_for_ludlow_gnfw`).

    In new models use :class:`gNFWM200`, which gives the same halo.
    """
