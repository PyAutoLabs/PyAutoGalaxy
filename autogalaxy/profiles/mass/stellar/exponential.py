
from autogalaxy.profiles.mass.stellar.sersic import Sersic


class Exponential(Sersic, fixed={"sersic_index": 1.0}):
    r"""
    Elliptical exponential stellar mass profile.

    A special case of the :class:`Sersic` mass profile with Sérsic index :math:`n = 1`,
    corresponding to an exponential disc surface brightness profile:

    .. math::

        \kappa(R) = \Upsilon \, I_e \exp\!\left(-b_1 \left[\frac{R}{R_e} - 1\right]\right)

    where :math:`b_1 \approx 1.678` ensures :math:`R_e` is the half-light radius.
    This profile is commonly used to model disc-dominated galaxies.
    """


class ExponentialSph(Exponential, fixed={"ell_comps": (0.0, 0.0)}):
    r"""
    Spherical exponential stellar mass profile.

    A special case of :class:`Exponential` with no ellipticity (:math:`q = 1`),
    i.e., a :class:`Sersic` profile with :math:`n = 1` evaluated on a circular grid:

    .. math::

        \kappa(r) = \Upsilon \, I_e \exp\!\left(-b_1 \left[\frac{r}{R_e} - 1\right]\right)
    """

