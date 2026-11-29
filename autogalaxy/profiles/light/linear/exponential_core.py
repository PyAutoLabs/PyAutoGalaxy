from autogalaxy.profiles.light.linear.abstract import LightProfileLinear
from autogalaxy.profiles.light import standard as lp


class ExponentialCore(lp.ExponentialCore, LightProfileLinear, fixed={"intensity": 1.0}):
    """
    The elliptical cored Exponential light profile, whose intensity is solved for by the linear inversion.
    """


class ExponentialCoreSph(ExponentialCore, fixed={"ell_comps": (0.0, 0.0)}):
    """
    The spherical cored Exponential light profile, whose intensity is solved for by the linear inversion.
    """
