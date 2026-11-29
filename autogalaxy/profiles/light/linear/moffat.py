from autogalaxy.profiles.light.linear.abstract import LightProfileLinear
from autogalaxy.profiles.light import standard as lp


class Moffat(lp.Moffat, LightProfileLinear, fixed={"intensity": 1.0}):
    """
    The elliptical Moffat light profile, whose intensity is solved for by the linear inversion.
    """


class MoffatSph(Moffat, fixed={"ell_comps": (0.0, 0.0)}):
    """
    The spherical Moffat light profile, whose intensity is solved for by the linear inversion.
    """
