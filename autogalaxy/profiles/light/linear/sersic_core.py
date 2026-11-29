from autogalaxy.profiles.light.linear.abstract import LightProfileLinear
from autogalaxy.profiles.light import standard as lp


# The linear cored Sersic breaks at 0.01, not at the standard profile's 0.025.
class SersicCore(
    lp.SersicCore,
    LightProfileLinear,
    fixed={"intensity": 1.0},
    defaults={"radius_break": 0.01},
):
    """
    The elliptical cored Sersic light profile, whose intensity is solved for by the linear inversion.
    """


class SersicCoreSph(SersicCore, fixed={"ell_comps": (0.0, 0.0)}):
    """
    The spherical cored Sersic light profile, whose intensity is solved for by the linear inversion.
    """
