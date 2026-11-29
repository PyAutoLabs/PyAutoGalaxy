from autogalaxy.profiles.light.linear.abstract import LightProfileLinear
from autogalaxy.profiles.light import standard as lp


class Exponential(lp.Exponential, LightProfileLinear, fixed={"intensity": 1.0}):
    """
    The elliptical Exponential light profile, whose intensity is solved for by the linear inversion.
    """


class ExponentialSph(Exponential, fixed={"ell_comps": (0.0, 0.0)}):
    """
    The spherical Exponential light profile, whose intensity is solved for by the linear inversion.
    """
