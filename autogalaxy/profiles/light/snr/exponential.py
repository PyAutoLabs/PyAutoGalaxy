from autogalaxy.profiles.light.snr.abstract import LightProfileSNR
from autogalaxy.profiles.light import standard as lp


class Exponential(
    lp.Exponential,
    LightProfileSNR,
    fixed={"intensity": 0.0},
    after_init=LightProfileSNR,
):
    """
    The elliptical Exponential light profile, whose intensity is set to give its brightest pixel an input signal-to-noise ratio in a simulation.
    """


# Starts at the standard profile's default intensity of 0.1, not at 0.0 like every other signal-to-noise
# profile (its hand-written constructor did not pass `intensity`). `set_intensity_from` overwrites it before use.
class ExponentialSph(
    lp.ExponentialSph,
    LightProfileSNR,
    fixed={"intensity": 0.1},
    after_init=LightProfileSNR,
):
    """
    The spherical Exponential light profile, whose intensity is set to give its brightest pixel an input signal-to-noise ratio in a simulation.
    """
