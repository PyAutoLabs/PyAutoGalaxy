
from autogalaxy.profiles.mass.stellar.sersic import Sersic


class DevVaucouleurs(Sersic, fixed={"sersic_index": 4.0}):
    r"""
    Elliptical de Vaucouleurs stellar mass profile (de Vaucouleurs 1948).

    A special case of the :class:`Sersic` mass profile with Sérsic index :math:`n = 4`,
    corresponding to the classical de Vaucouleurs :math:`R^{1/4}` surface brightness law
    that describes the light distribution of massive elliptical galaxies:

    .. math::

        \kappa(R) = \Upsilon \, I_e \exp\!\left\{
            -b_4 \left[\left(\frac{R}{R_e}\right)^{1/4} - 1\right]
        \right\}

    where :math:`b_4 \approx 7.669` ensures :math:`R_e` is the half-light radius.

    References
    ----------
    - de Vaucouleurs 1948, Ann. Astrophys., 11, 247
    """


class DevVaucouleursSph(DevVaucouleurs, fixed={"ell_comps": (0.0, 0.0)}):
    r"""
    Spherical de Vaucouleurs stellar mass profile.

    A special case of :class:`DevVaucouleurs` with no ellipticity (:math:`q = 1`),
    i.e., a :class:`Sersic` profile with :math:`n = 4` evaluated on a circular grid:

    .. math::

        \kappa(r) = \Upsilon \, I_e \exp\!\left\{
            -b_4 \left[\left(\frac{r}{R_e}\right)^{1/4} - 1\right]
        \right\}

    References
    ----------
    - de Vaucouleurs 1948, Ann. Astrophys., 11, 247
    """

