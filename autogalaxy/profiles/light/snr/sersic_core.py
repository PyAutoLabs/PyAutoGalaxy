from autogalaxy.profiles.light.snr.abstract import LightProfileSNR
from autogalaxy.profiles.light import standard as lp


# The signal-to-noise cored Sersic breaks at 0.01, not at the standard profile's 0.025.
class SersicCore(
    lp.SersicCore,
    LightProfileSNR,
    fixed={"intensity": 0.0},
    defaults={"radius_break": 0.01},
    after_init=LightProfileSNR,
):
    """
    The elliptical cored Sersic light profile, whose intensity is set to give its brightest pixel an input signal-to-noise ratio in a simulation.
    """
