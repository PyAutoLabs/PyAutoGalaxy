from autogalaxy.profiles.light.linear.abstract import LightProfileLinear
from autogalaxy.profiles.light import standard as lp


class Gaussian(lp.Gaussian, LightProfileLinear, fixed={"intensity": 1.0}):
    """
    The elliptical Gaussian light profile, whose intensity is solved for by the linear inversion.
    """


class GaussianSph(Gaussian, fixed={"ell_comps": (0.0, 0.0)}):
    """
    The spherical Gaussian light profile, whose intensity is solved for by the linear inversion.
    """
