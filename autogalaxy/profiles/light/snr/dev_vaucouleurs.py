from autogalaxy.profiles.light.snr.abstract import LightProfileSNR
from autogalaxy.profiles.light import standard as lp


class DevVaucouleurs(
    lp.DevVaucouleurs,
    LightProfileSNR,
    fixed={"intensity": 0.0},
    after_init=LightProfileSNR,
):
    """
    The elliptical DevVaucouleurs light profile, whose intensity is set to give its brightest pixel an input signal-to-noise ratio in a simulation.
    """


class DevVaucouleursSph(
    lp.DevVaucouleursSph,
    LightProfileSNR,
    fixed={"intensity": 0.0},
    after_init=LightProfileSNR,
):
    """
    The spherical DevVaucouleurs light profile, whose intensity is set to give its brightest pixel an input signal-to-noise ratio in a simulation.
    """
