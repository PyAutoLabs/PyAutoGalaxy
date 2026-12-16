import numpy as np
from typing import Tuple

from autogalaxy.profiles import radial
from autogalaxy.profiles.mass.abstract.backend import xp_from
from autogalaxy.profiles.mass.stellar.sersic import Sersic

# The nodes of the aperture quadrature, in the radial variable and in the polar angle.
TOTAL_RADII = 64
TOTAL_ANGLES = 64


def sersic_light_within_circle_from(
    radius, axis_ratio, effective_radius, sersic_index, xp=np
):
    r"""
    The light of an elliptical Sersic profile of unit `intensity` inside a circle about its
    centre.

    This has no closed form for an elliptical profile, so it is computed by a quadrature
    with fixed nodes, which JAX can trace and differentiate, in polar coordinates
    :math:`(r, \phi)` about the major axis. The substitution
    :math:`r = \theta u^4` makes the cusp of the profile, :math:`(r / R_e)^{1/n}`, smooth
    enough for a Gauss-Legendre rule in :math:`u`. The integrand has the same values in the
    four quadrants, so the angles are the midpoints of equal intervals of one quadrant,
    which is a periodic trapezoid rule with four times as many angles over the circle.

    Parameters
    ----------
    radius
        The radius :math:`\theta` of the circle in arc-seconds.
    axis_ratio
        The axis ratio of the profile.
    effective_radius
        The effective radius :math:`R_e` of the profile in arc-seconds.
    sersic_index
        The Sersic index :math:`n` of the profile.
    xp
        The array module (`numpy` or `jax.numpy`).
    """
    nodes, weights = np.polynomial.legendre.leggauss(TOTAL_RADII)
    nodes = 0.5 * (nodes + 1.0)
    weights = 0.5 * weights
    angles = 0.5 * np.pi * (np.arange(TOTAL_ANGLES) + 0.5) / TOTAL_ANGLES

    # The radius at which the profile is evaluated is that of `eccentric_radii_grid_from`.
    eccentric_radii = (
        radius
        * xp.asarray(nodes**4)[:, None]
        * xp.sqrt(
            axis_ratio * xp.asarray(np.cos(angles) ** 2)
            + xp.asarray(np.sin(angles) ** 2) / axis_ratio
        )[None, :]
    )

    image = radial.sersic(
        radii=eccentric_radii,
        effective_radius=effective_radius,
        sersic_index=sersic_index,
        sersic_constant=radial.sersic_constant(sersic_index),
        xp=xp,
    )

    # r dr = 4 theta^2 u^7 du
    return (
        8.0
        * np.pi
        * radius**2
        * xp.sum(xp.asarray(weights * nodes**7) * xp.mean(image, axis=1))
    )


class SersicApertureMass(Sersic):
    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        ell_comps: Tuple[float, float] = (0.0, 0.0),
        intensity: float = 1.0,
        effective_radius: float = 0.6,
        sersic_index: float = 0.6,
        mass_ap: float = 1.0,
        theta_ap: float = 1.0,
    ):
        r"""
        Elliptical Sersic stellar mass profile normalised by its projected mass inside a
        circular aperture.

        `mass_ap` replaces the `mass_to_light_ratio` of :class:`Sersic`. It is the mass
        inside a circle of radius `theta_ap` about the profile's centre, in angular units,

        .. math::

            m_{\rm ap} = \frac{M(<\theta_{\rm ap})}{\Sigma_{\rm cr} D_{\rm d}^2}
            = \pi \theta_{\rm ap}^2 \bar{\kappa}(<\theta_{\rm ap}),

        and the mass-to-light ratio follows as :math:`\Upsilon = m_{\rm ap} / L(<\theta_{\rm ap})`,
        where :math:`L` is the light inside the same circle (see
        `sersic_light_within_circle_from`). `theta_ap` is a fixed aperture, normally near the
        Einstein radius, not a parameter to fit.

        In a model of stars and dark matter with total aperture mass :math:`m_{\rm ap}` and
        dark fraction :math:`f_{\rm dm}`, the stars have `mass_ap` equal to
        :math:`(1 - f_{\rm dm}) m_{\rm ap}` and the halo (for example
        :class:`gNFWApertureMassSph`) has :math:`f_{\rm dm} m_{\rm ap}`, with the same
        `theta_ap` and centre.

        The `intensity` cancels out of the mass: it changes `mass_to_light_ratio` but not the
        convergence. It is an argument so that the light and mass profile which inherits from
        this one can share it with its light, and is fixed to 1.0 by default in a model which
        uses this profile for the mass only.

        Parameters
        ----------
        centre
            The (y,x) arc-second coordinates of the profile centre.
        ell_comps
            The first and second ellipticity components of the elliptical coordinate system.
        intensity
            Overall intensity normalisation at the effective radius (electrons per second),
            which has no effect on the mass.
        effective_radius
            The effective (half-light) radius in arcseconds.
        sersic_index
            The Sersic index controlling profile concentration (lower -> less concentrated,
            higher -> more concentrated).
        mass_ap
            The projected mass inside the aperture in angular units (arcsec^2),
            M / (Sigma_cr D_d^2) = pi theta_ap^2 times the mean convergence inside `theta_ap`.
        theta_ap
            The radius in arc-seconds of the circular aperture, a fixed value which is
            normally near the Einstein radius of the lens.
        """
        super().__init__(
            centre=centre,
            ell_comps=ell_comps,
            intensity=intensity,
            effective_radius=effective_radius,
            sersic_index=sersic_index,
        )

        self.mass_ap = mass_ap
        self.theta_ap = theta_ap

        # `mass_ap` and `intensity` only multiply the result, so when they alone are traced the light
        # is a constant.
        xp = xp_from(*ell_comps, effective_radius, sersic_index, theta_ap)

        light = sersic_light_within_circle_from(
            radius=theta_ap,
            axis_ratio=self.axis_ratio(xp),
            effective_radius=effective_radius,
            sersic_index=sersic_index,
            xp=xp,
        )

        self.mass_to_light_ratio = mass_ap / (intensity * light)
