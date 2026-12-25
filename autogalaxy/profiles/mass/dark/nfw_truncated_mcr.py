from typing import Tuple

from autogalaxy.cosmology.model import LensingCosmology
from autogalaxy.profiles.mass.dark.nfw_truncated import NFWTruncatedSph
from autogalaxy.profiles.mass.dark.nfw_truncated_mcr_scatter import (
    NFWTruncatedMCRScatterLudlowSph,
)

from autogalaxy.profiles.mass.dark import mcr_util


class NFWTruncatedMCRDuffySph(NFWTruncatedSph):
    """
    The spherical truncated NFW profile parameterised by its mass at 200 times the critical density, with
    its concentration given by the Duffy et al. (2008) mass-concentration relation, truncated at twice the
    radius enclosing 200 times the critical density.

    In new models use :class:`NFWTruncatedM200Sph`, which gives the same halo with `c200=Duffy08()`.
    """

    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        mass_at_200: float = 1e9,
        redshift_object: float = 0.5,
        redshift_source: float = 1.0,
        cosmology: LensingCosmology = None,
    ):
        """
        Input m200: The m200 of the NFW part of the corresponding tNFW part. Unit: M_sun.
        """

        self.mass_at_200 = mass_at_200
        self.redshift_object = redshift_object
        self.redshift_source = redshift_source
        self.cosmology = cosmology

        (
            kappa_s,
            scale_radius,
            radius_at_200,
        ) = mcr_util.kappa_s_and_scale_radius_for_duffy(
            mass_at_200=mass_at_200,
            redshift_object=redshift_object,
            redshift_source=redshift_source,
            cosmology=cosmology,
        )

        super().__init__(
            centre=centre,
            kappa_s=kappa_s,
            scale_radius=scale_radius,
            truncation_radius=2.0
            * mcr_util.radius_at_200_arcsec_from(
                radius_at_200=radius_at_200,
                redshift_object=redshift_object,
                cosmology=cosmology,
            ),
        )


class NFWTruncatedMCRLudlowSph(
    NFWTruncatedMCRScatterLudlowSph, fixed={"scatter_sigma": 0.0}
):
    """
    Input m200: The m200 of the NFW part of the corresponding tNFW part. Unit: M_sun.

    In new models use :class:`NFWTruncatedM200Sph`, which gives the same halo.
    """

