
from autogalaxy.profiles.light.standard.sersic import Sersic


class DevVaucouleurs(Sersic, fixed={"sersic_index": 4.0}):
    """
    The elliptical Dev Vaucouleurs light profile.

    This is a specific case of the elliptical Sersic profile where `sersic_index=4.0`.
    """


class DevVaucouleursSph(DevVaucouleurs, fixed={"ell_comps": (0.0, 0.0)}):
    """
    The spherical Dev Vaucouleurs light profile.

    This is a specific case of the elliptical Sersic profile where `sersic_index=4.0`.
    """

