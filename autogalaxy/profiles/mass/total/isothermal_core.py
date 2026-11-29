
from autogalaxy.profiles.mass.total.power_law_core import PowerLawCore
from autogalaxy.profiles.mass.total.power_law_core import PowerLawCoreSph


class IsothermalCore(PowerLawCore, fixed={"slope": 2.0}):
    r"""Cored elliptical isothermal (SIE with core) mass profile.

    The convergence of the cored isothermal ellipsoid is:

    .. math::

        \kappa(R) = \frac{\theta_{\rm E}}{2\sqrt{R^2 + s^2}}

    where :math:`\theta_{\rm E}` is the Einstein radius, :math:`R` is the
    elliptical radius, and :math:`s` is the core radius.  In the limit
    :math:`s \to 0` this reduces to the standard SIE.

    Parameters
    ----------
    centre : (float, float)
        (y, x) arc-second coordinates of the profile centre.
    ell_comps : (float, float)
        Ellipticity components (e1, e2) of the elliptical coordinate system.
    einstein_radius : float
        Einstein radius in arcseconds.
    core_radius : float
        Core radius :math:`s` in arcseconds.

    Notes
    -----
    The deflections and potential are those of ``PowerLawCore`` with slope 2, computed by a fixed
    Gauss-Legendre quadrature in ``xp``, so NumPy and JAX (``jax.jit`` / ``jax.grad``) give the same
    values (PyAutoGalaxy#778). The spherical form's deflections are closed-form; its potential is the
    same quadrature. At the centre the deflection and the potential are 0.

    References
    ----------
    Kormann, Schneider & Bartelmann (1994), A&A, 284, 285.
    Keeton (2001), arXiv:astro-ph/0102341.
    """


class IsothermalCoreSph(PowerLawCoreSph, fixed={"slope": 2.0}):
    r"""Cored spherical isothermal (SIS with core) mass profile.

    The convergence of the cored spherical isothermal is:

    .. math::

        \kappa(r) = \frac{\theta_{\rm E}}{2\sqrt{r^2 + s^2}}

    where :math:`\theta_{\rm E}` is the Einstein radius, :math:`r` is the
    circular projected radius, and :math:`s` is the core radius.  This is
    the spherical special case of :class:`IsothermalCore`.

    Parameters
    ----------
    centre : (float, float)
        (y, x) arc-second coordinates of the profile centre.
    einstein_radius : float
        Einstein radius in arcseconds.
    core_radius : float
        Core radius :math:`s` in arcseconds.

    References
    ----------
    Kormann, Schneider & Bartelmann (1994), A&A, 284, 285.
    Keeton (2001), arXiv:astro-ph/0102341.
    """

