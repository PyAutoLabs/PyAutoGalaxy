class StellarProfile:
    """
    A mass profile whose mass follows a light profile: its convergence is a mass-to-light ratio times an
    `intensity` times the shape of the light.

    The mass normally uses the profile's `intensity`. A light and mass profile made from a linear one (for example
    the `lmp.Sersic` in a result's tracer, made from the `lmp_linear.Sersic` that was fitted) has two: the
    `intensity` the inversion solved for, which normalises its light, and the `mass_intensity` the deflection angles
    of the fit were computed with, which normalises its mass.
    """

    mass_intensity = None

    @property
    def _mass_intensity(self):
        """
        The intensity that normalises the mass: `mass_intensity` if it is set, otherwise `intensity`.
        """
        if self.mass_intensity is None:
            return self.intensity

        return self.mass_intensity
