from autogalaxy.profiles.light.snr.abstract import LightProfileSNR
from autogalaxy.profiles.light import standard as lp


class Chameleon(
    lp.Chameleon, LightProfileSNR, fixed={"intensity": 0.0}, after_init=LightProfileSNR
):
    """
    The elliptical Chameleon light profile, whose intensity is set to give its brightest pixel an input signal-to-noise ratio in a simulation.
    """


class ChameleonSph(
    lp.ChameleonSph,
    LightProfileSNR,
    fixed={"intensity": 0.0},
    after_init=LightProfileSNR,
):
    """
    The spherical Chameleon light profile, whose intensity is set to give its brightest pixel an input signal-to-noise ratio in a simulation.
    """
