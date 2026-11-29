from autogalaxy.profiles.light.linear.abstract import LightProfileLinear
from autogalaxy.profiles.light import standard as lp


class DevVaucouleurs(lp.DevVaucouleurs, LightProfileLinear, fixed={"intensity": 1.0}):
    """
    The elliptical DevVaucouleurs light profile, whose intensity is solved for by the linear inversion.
    """


class DevVaucouleursSph(DevVaucouleurs, fixed={"ell_comps": (0.0, 0.0)}):
    """
    The spherical DevVaucouleurs light profile, whose intensity is solved for by the linear inversion.
    """
