
from autogalaxy.profiles.light.standard.sersic import Sersic


class Exponential(Sersic, fixed={"sersic_index": 1.0}):
    """
    The elliptical exponential profile.

    This is a specific case of the elliptical Sersic profile where `sersic_index=1.0`.
    """


class ExponentialSph(Exponential, fixed={"ell_comps": (0.0, 0.0)}):
    """
    The spherical exponential profile.

    This is a specific case of the elliptical Sersic profile where `sersic_index=1.0`.
    """

