from autogalaxy.profiles.light.linear.abstract import LightProfileLinear
from autogalaxy.profiles.light import standard as lp


class Sersic(lp.Sersic, LightProfileLinear, fixed={"intensity": 1.0}):
    """
    The elliptical Sersic light profile, whose intensity is solved for by the linear inversion.
    """


class SersicSph(Sersic, fixed={"ell_comps": (0.0, 0.0)}):
    """
    The spherical Sersic light profile, whose intensity is solved for by the linear inversion.
    """
