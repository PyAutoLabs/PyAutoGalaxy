from autogalaxy.profiles.light.linear.abstract import LightProfileLinear
from autogalaxy.profiles.light import standard as lp


class SersicCore(lp.SersicCore, LightProfileLinear, fixed={"intensity": 1.0}):
    """
    The elliptical cored Sersic light profile, whose intensity is solved for by the linear inversion.
    """


class SersicCoreSph(SersicCore, fixed={"ell_comps": (0.0, 0.0)}):
    """
    The spherical cored Sersic light profile, whose intensity is solved for by the linear inversion.
    """
