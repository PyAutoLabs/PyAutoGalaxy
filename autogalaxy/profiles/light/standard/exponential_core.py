
from autogalaxy.profiles.light.standard.sersic_core import SersicCore


class ExponentialCore(
    SersicCore, fixed={"sersic_index": 1.0}, defaults={"radius_break": 0.01}
):
    """
    The elliptical cored-Exponential light profile.
    """


class ExponentialCoreSph(ExponentialCore, fixed={"ell_comps": (0.0, 0.0)}):
    """
    The spherical cored-Exponential light profile.
    """

