from autogalaxy.profiles.light.snr.abstract import LightProfileSNR
from autogalaxy.profiles.light import standard as lp


class Gaussian(
    lp.Gaussian, LightProfileSNR, fixed={"intensity": 0.0}, after_init=LightProfileSNR
):
    """
    The elliptical Gaussian light profile, whose intensity is set to give its brightest pixel an input signal-to-noise ratio in a simulation.
    """


class GaussianSph(
    lp.GaussianSph,
    LightProfileSNR,
    fixed={"intensity": 0.0},
    after_init=LightProfileSNR,
):
    """
    The spherical Gaussian light profile, whose intensity is set to give its brightest pixel an input signal-to-noise ratio in a simulation.
    """
