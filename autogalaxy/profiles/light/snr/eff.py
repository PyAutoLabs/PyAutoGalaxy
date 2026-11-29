from autogalaxy.profiles.light.snr.abstract import LightProfileSNR
from autogalaxy.profiles.light import standard as lp


class ElsonFreeFall(
    lp.ElsonFreeFall,
    LightProfileSNR,
    fixed={"intensity": 0.0},
    after_init=LightProfileSNR,
):
    """
    The elliptical Elson, Fall and Freeman (EFF) light profile, whose intensity is set to give its brightest pixel an input signal-to-noise ratio in a simulation.
    """


class ElsonFreeFallSph(
    lp.ElsonFreeFallSph,
    LightProfileSNR,
    fixed={"intensity": 0.0},
    after_init=LightProfileSNR,
):
    """
    The spherical Elson, Fall and Freeman (EFF) light profile, whose intensity is set to give its brightest pixel an input signal-to-noise ratio in a simulation.
    """
