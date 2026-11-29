from autogalaxy.profiles.light import standard as lp

from autogalaxy.profiles.light.linear.abstract import LightProfileLinear


class ShapeletExponential(
    lp.ShapeletExponential, LightProfileLinear, fixed={"intensity": 1.0}
):
    """
    Shapelets where the basis function is defined according to a Exponential (r,theta) grid of coordinates, whose
    intensity is solved for by the linear inversion.
    """


class ShapeletExponentialSph(ShapeletExponential, fixed={"ell_comps": (0.0, 0.0)}):
    """
    Spherical shapelets where the basis function is defined according to a Exponential (r,theta) grid of coordinates, whose
    intensity is solved for by the linear inversion.
    """
