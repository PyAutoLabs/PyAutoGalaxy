from autogalaxy.profiles.light.snr.abstract import LightProfileSNR
from autogalaxy.profiles.light import standard as lp


class Sersic(
    lp.Sersic, LightProfileSNR, fixed={"intensity": 0.0}, after_init=LightProfileSNR
):
    """
    The elliptical Sersic light profile, whose intensity is set to give its brightest pixel an input signal-to-noise ratio in a simulation.
    """


class SersicSph(
    lp.SersicSph, LightProfileSNR, fixed={"intensity": 0.0}, after_init=LightProfileSNR
):
    """
    The spherical Sersic light profile, whose intensity is set to give its brightest pixel an input signal-to-noise ratio in a simulation.
    """
