from autogalaxy.profiles.light.linear.abstract import LightProfileLinear
from autogalaxy.profiles.light import standard as lp


class PointSource(lp.PointSource, LightProfileLinear, fixed={"intensity": 1.0}):
    """
    A point source of light, whose total flux is solved for by the linear inversion.
    """
