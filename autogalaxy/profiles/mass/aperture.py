import numpy as np
from typing import Tuple

import autoarray as aa

# The number of points on each circle, and the fractional half-width of the central difference that gives
# the convergence on the ring.
TOTAL_ANGLES = 64
RING_EPS = 2.0e-3


def _mean_radial_deflections_from(mass_obj, radii, centre, xp=np):
    """
    The mean radial deflection angle on each circle of radius `radii` about `centre`, from a
    single deflection call.
    """
    angles = 2.0 * np.pi * (np.arange(TOTAL_ANGLES) + 0.5) / TOTAL_ANGLES
    directions = xp.asarray(np.stack((np.sin(angles), np.cos(angles)), axis=-1))

    grid = xp.stack((centre[0], centre[1])) + radii[:, None, None] * directions[None]

    deflections = mass_obj.deflections_yx_2d_from(
        grid=aa.Grid2DIrregular(values=xp.reshape(grid, (-1, 2)), xp=xp), xp=xp
    )
    deflections = getattr(deflections, "array", deflections)
    deflections = xp.reshape(deflections, (-1, TOTAL_ANGLES, 2))

    return xp.mean(xp.sum(deflections * directions[None], axis=-1), axis=1)


def ring_mass_from(
    mass_obj, radius: float, centre: Tuple[float, float] = (0.0, 0.0), xp=np
):
    """
    Returns the projected mass inside a circle from the deflection angles on it alone, as
    `ring_mass_and_convergence_from` does, without the two further circles that the
    convergence needs.

    Parameters
    ----------
    mass_obj
        Any object with a `deflections_yx_2d_from(grid, xp)` method (a mass profile or a galaxy).
    radius
        The radius of the circle in arc-seconds.
    centre
        The (y,x) arc-second coordinates of the centre of the circle.
    xp
        The array module (`numpy` or `jax.numpy`).
    """
    radial_deflections = _mean_radial_deflections_from(
        mass_obj=mass_obj, radii=xp.asarray([radius]), centre=centre, xp=xp
    )

    return np.pi * radius * radial_deflections[0]


def ring_mass_and_convergence_from(
    mass_obj, radius: float, centre: Tuple[float, float] = (0.0, 0.0), xp=np
):
    r"""
    Returns the projected mass inside a circle and the mean convergence on it, from the
    deflection angles alone.

    By Gauss's theorem the projected mass inside a circle of radius :math:`\theta` is

    .. math::

        m(\theta) = \pi \theta \langle \alpha_r \rangle(\theta)

    where :math:`\langle \alpha_r \rangle` is the mean radial deflection on the circle, and
    the mean convergence on the circle is

    .. math::

        \bar{\kappa}_{\rm ring}(\theta) =
        \frac{1}{2 \theta} \frac{{\rm d}(r \langle \alpha_r \rangle)}{{\rm d}r}.

    The derivative is a central difference between circles of radius
    :math:`\theta (1 \pm 0.002)`, so its relative error is of order :math:`10^{-6}`. The
    three circles have 64 points each and are evaluated in a single deflection call.

    The centre, the radius and the parameters of the mass can all be JAX tracers.

    Parameters
    ----------
    mass_obj
        Any object with a `deflections_yx_2d_from(grid, xp)` method (a mass profile or a galaxy).
    radius
        The radius of the circle in arc-seconds.
    centre
        The (y,x) arc-second coordinates of the centre of the circle.
    xp
        The array module (`numpy` or `jax.numpy`).

    Returns
    -------
    mass
        The projected mass inside the circle in angular units (arcsec^2), the integral of the convergence.
    convergence
        The mean convergence on the circle.
    """
    radii = radius * xp.asarray([1.0 - RING_EPS, 1.0, 1.0 + RING_EPS])

    radial_deflections = _mean_radial_deflections_from(
        mass_obj=mass_obj, radii=radii, centre=centre, xp=xp
    )

    mass = np.pi * radius * radial_deflections[1]
    convergence = (
        radii[2] * radial_deflections[2] - radii[0] * radial_deflections[0]
    ) / (2.0 * radius * (radii[2] - radii[0]))

    return mass, convergence
