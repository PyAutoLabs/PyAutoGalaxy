import copy
import numpy as np
from typing import Tuple

import autoarray as aa

from autogalaxy.profiles.mass.abstract.abstract import MassProfile


class PointMass(MassProfile):
    r"""
    Point mass lens profile.

    A point mass produces a convergence that is a Dirac delta function at the lens
    centre, a logarithmic potential, and a deflection angle that falls off as
    :math:`1/r`:

    .. math::

        \kappa(\boldsymbol{\theta}) = \pi \theta_E^2 \, \delta^{(2)}(\boldsymbol{\theta})

    .. math::

        \psi(\boldsymbol{\theta}) = \theta_E^2 \ln r

    .. math::

        \boldsymbol{\alpha}(\boldsymbol{\theta}) = \frac{\theta_E^2}{r}\,\hat{r}

    where :math:`\theta_E` is the Einstein radius (``einstein_radius``) and :math:`r`
    is the angular distance from the lens centre.

    This profile is used to represent compact objects such as black holes or stars.
    In practice the convergence grid value at the centre pixel is set to zero; the
    point-mass nature is captured entirely through the deflection and potential.

    The deflection and potential are evaluated without softening. At exactly the centre,
    where the deflection diverges along a direction-dependent limit and the potential tends
    to :math:`-\infty`, both are 0 by convention (PyAutoGalaxy#769), and the JAX gradient
    there is finite (a double-`where` on :math:`r^2`).
    """

    def __init__(
        self, centre: Tuple[float, float] = (0.0, 0.0), einstein_radius: float = 1.0
    ):
        r"""
        Parameters
        ----------
        centre
            The (y,x) arc-second coordinates of the profile centre.
        einstein_radius
            The Einstein radius :math:`\theta_E` of the point mass (arcseconds).
        """
        super().__init__(centre=centre, ell_comps=(0.0, 0.0))
        self.einstein_radius = einstein_radius

    def convergence_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        return xp.zeros(grid.shape[0])

    @aa.decorators.to_array
    @aa.decorators.transform
    def potential_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        r"""
        The potential :math:`\theta_E^2 \ln r`, with no softening. Its true limit at the centre is
        :math:`-\infty`; by convention it is 0 at exactly r = 0 (PyAutoGalaxy#769), where r^2 is replaced by 1
        before the logarithm and the value selected afterwards, so the JAX gradient is finite there.
        """
        y = xp.asarray(grid.array[:, 0])
        x = xp.asarray(grid.array[:, 1])
        radius_squared = y**2 + x**2
        is_centre = radius_squared == 0.0
        radius_squared_safe = xp.where(is_centre, 1.0, radius_squared)
        potential = 0.5 * self.einstein_radius**2 * xp.log(radius_squared_safe)
        return xp.where(is_centre, 0.0, potential)

    @aa.decorators.to_vector_yx
    @aa.decorators.transform
    def deflections_yx_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        r"""
        The deflections :math:`\theta_E^2 \boldsymbol{\theta} / r^2`, with no softening. At exactly r = 0,
        where they diverge along a direction-dependent limit, they are 0 by convention (the symmetric average,
        PyAutoGalaxy#769); r^2 is replaced by 1 there before the division and the value selected afterwards
        (a double-`where`), so the JAX gradient is finite.
        """
        y = xp.asarray(grid.array[:, 0])
        x = xp.asarray(grid.array[:, 1])
        radius_squared = y**2 + x**2
        is_centre = radius_squared == 0.0
        radius_squared_safe = xp.where(is_centre, 1.0, radius_squared)
        alpha = xp.where(is_centre, 0.0, self.einstein_radius**2 / radius_squared_safe)
        return xp.stack((alpha * y, alpha * x), axis=-1)

    @property
    def is_point_mass(self):
        return True
