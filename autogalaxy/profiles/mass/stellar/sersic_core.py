import numpy as np
from typing import Tuple

import autoarray as aa

from autogalaxy.profiles.mass.abstract.cse import CSESpec
from autogalaxy.profiles.mass.stellar.sersic import Sersic, cse_settings_from
from autogalaxy.profiles import radial


class SersicCore(Sersic):
    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        ell_comps: Tuple[float, float] = (0.0, 0.0),
        effective_radius: float = 0.6,
        sersic_index: float = 4.0,
        radius_break: float = 0.01,
        intensity: float = 0.05,
        gamma: float = 0.25,
        alpha: float = 3.0,
        mass_to_light_ratio: float = 1.0,
    ):
        """
        The elliptical cored-Sersic light profile.

        Parameters
        ----------
        centre
            The (y,x) arc-second coordinates of the profile centre.
        ell_comps
            The first and second ellipticity components of the elliptical coordinate system.
        intensity
            Overall intensity normalisation of the light profile (units are dimensionless and derived from the data
            the light profile's image is compared too, which is expected to be electrons per second).
        effective_radius
            The circular radius containing half the light of this profile.
        sersic_index
            Controls the concentration of the profile (lower -> less concentrated, higher -> more concentrated).
        radius_break
            The break radius separating the inner power-law (with logarithmic slope gamma) and outer Sersic function.
        intensity
            The intensity at the break radius.
        gamma
            The logarithmic power-law slope of the inner core profiles
        alpha :
            Controls the sharpness of the transition between the inner core / outer Sersic profiles.
        """

        super().__init__(
            centre=centre,
            ell_comps=ell_comps,
            intensity=intensity,
            effective_radius=effective_radius,
            sersic_index=sersic_index,
            mass_to_light_ratio=mass_to_light_ratio,
        )

        self.radius_break = radius_break
        self.intensity = intensity
        self.alpha = alpha
        self.gamma = gamma

    def cse_spec(self, grid_radii: np.ndarray, xp=np) -> CSESpec:
        """
        The convergence is decomposed into CSEs fitted to the core-Sersic function, over the
        range and with the numbers of CSEs and sample points of the Sersic profile.

        The function is fitted with unit normalisation, so a mass-to-light ratio or
        intensity of zero gives zero deflections.
        """
        upper_dex, lower_dex, total_cses, sample_points = cse_settings_from(
            effective_radius=self.effective_radius,
            sersic_index=self.sersic_index,
            sersic_constant=self.sersic_constant,
            mass_to_light_gradient=0.0,
            xp=xp,
        )

        # The CSEs are functions of the major-axis radius r, the convergence of the
        # eccentric radius sqrt(q) r.
        sqrt_axis_ratio = xp.sqrt(self.axis_ratio(xp))
        scaled_effective_radius = self.effective_radius / sqrt_axis_ratio

        def sersic_core_2d(r):
            return radial.sersic_core(
                radii=sqrt_axis_ratio * r,
                intensity_prime=1.0,
                effective_radius=self.effective_radius,
                sersic_index=self.sersic_index,
                sersic_constant=self.sersic_constant,
                radius_break=self.radius_break,
                alpha=self.alpha,
                gamma=self.gamma,
                xp=xp,
            )

        return CSESpec(
            func=sersic_core_2d,
            radii_min=scaled_effective_radius / 10.0**lower_dex,
            radii_max=scaled_effective_radius * 10.0**upper_dex,
            total_cses=total_cses,
            sample_points=sample_points,
            amplitude=self.mass_to_light_ratio * SersicCore.intensity_prime(self, xp),
        )

    def image_2d_via_radii_from(self, grid_radii: np.ndarray, xp=np):
        """
        Calculate the intensity of the cored-Sersic light profile on a grid of radial coordinates.

        Parameters
        ----------
        grid_radii
            The radial distance from the centre of the profile. for each coordinate on the grid.
        """
        return radial.sersic_core(
            radii=grid_radii.array,
            intensity_prime=SersicCore.intensity_prime(self, xp),
            effective_radius=self.effective_radius,
            sersic_index=self.sersic_index,
            sersic_constant=self.sersic_constant,
            radius_break=self.radius_break,
            alpha=self.alpha,
            gamma=self.gamma,
            xp=xp,
        )

    def convergence_func(self, grid_radius: float, xp=np) -> float:
        # `intensity_prime` is named explicitly, because a light and mass profile's own one is that of its light.
        # The same profile as `radial.sersic_core` times the mass-to-light ratio, written in another algebraic form
        # ((R^alpha + R_b^alpha) / R_e^alpha)^(1 / (alpha n)). Kept as it is so its values do not change in the last
        # bits (declare-once refactor, decision D1, 2026-11-30).
        return (
            self.mass_to_light_ratio
            * SersicCore.intensity_prime(self, xp=xp)
            * (1.0 + (self.radius_break / grid_radius.array) ** self.alpha)
            ** (self.gamma / self.alpha)
            * xp.exp(
                -self.sersic_constant
                * (
                    (grid_radius.array**self.alpha + self.radius_break**self.alpha)
                    / self.effective_radius**self.alpha
                )
                ** (1.0 / (self.sersic_index * self.alpha))
            )
        )

    def stellar_mass_solar_masses(
        self, redshift_object, redshift_source, cosmology=None, xp=np
    ):
        raise NotImplementedError(
            "The total stellar mass is not available for a cored Sersic profile."
        )

    def intensity_prime(self, xp=np):
        """Overall intensity normalisation in the rescaled Core-Sersic light profiles (electrons per second)"""
        return radial.sersic_core_intensity_prime(
            intensity=self._mass_intensity,
            effective_radius=self.effective_radius,
            sersic_index=self.sersic_index,
            sersic_constant=self.sersic_constant,
            radius_break=self.radius_break,
            alpha=self.alpha,
            gamma=self.gamma,
            xp=xp,
        )


class SersicCoreSph(SersicCore, fixed={"ell_comps": (0.0, 0.0)}):
    """
    The spherical cored-Sersic stellar mass profile.
    """
