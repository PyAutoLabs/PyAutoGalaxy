from autogalaxy.profiles.light.linear.abstract import LightProfileLinear
from autogalaxy.profiles.light import standard as lp


class SersicMultipole(lp.SersicMultipole, LightProfileLinear, fixed={"intensity": 1.0}):
    """
    The elliptical Sersic light profile with m=3 and m=4 multipole perturbations, whose intensity is solved for by the linear inversion.
    """
