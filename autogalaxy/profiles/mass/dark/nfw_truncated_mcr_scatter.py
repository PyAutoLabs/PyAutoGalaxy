from typing import Tuple

from autogalaxy.profiles.mass.dark.nfw_truncated import NFWTruncatedSph

from autogalaxy.profiles.mass.dark import mcr_util


class NFWTruncatedMCRScatterLudlowSph(NFWTruncatedSph):
    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        mass_at_200: float = 1e9,
        scatter_sigma: float = 0.0,
        redshift_object: float = 0.5,
        redshift_source: float = 1.0,
    ):
        """
        The spherical truncated NFW profile parameterised by its mass at 200 times the critical density, with
        its concentration given by the Ludlow mass-concentration relation and an input scatter, truncated at twice
        the radius enclosing 200 times the critical density.

        Parameters
        ----------
        centre
            The (y,x) arc-second coordinates of the profile centre.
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
        """
        self.mass_at_200 = mass_at_200
        self.scatter_sigma = scatter_sigma
        self.redshift_object = redshift_object
        self.redshift_source = redshift_source

        (
            kappa_s,
            scale_radius,
            radius_at_200,
        ) = mcr_util.kappa_s_and_scale_radius_for_ludlow(
            mass_at_200=mass_at_200,
            scatter_sigma=scatter_sigma,
            redshift_object=redshift_object,
            redshift_source=redshift_source,
        )

        super().__init__(
            centre=centre,
            kappa_s=kappa_s,
            scale_radius=scale_radius,
            truncation_radius=2.0
            * mcr_util.radius_at_200_arcsec_from(
                radius_at_200=radius_at_200, redshift_object=redshift_object
            ),
        )
