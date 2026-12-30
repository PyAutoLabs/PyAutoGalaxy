from typing import Tuple

import numpy as np

import autoarray as aa
from autoarray.validate import is_concrete_scalar

from autogalaxy import convert, exc
from autogalaxy.profiles import validate
from autogalaxy.profiles.mass.abstract.abstract import MassProfile
from autogalaxy.profiles.mass.total.elliptical_multipole_util import (
    OrdinaryFourierMultipole,
    WeightedFourierMultipole,
)


class PowerLawMultipoleElliptical(MassProfile):
    r"""Elliptical multipole perturbation to an elliptical power-law total mass distribution.

    This profile provides only the multipole perturbation. It must be combined with a
    :class:`PowerLaw` profile which shares the same ``centre``, ``ell_comps``, ``einstein_radius``
    and ``slope``; in a model-fit, tie these four parameters of the two profiles together.

    The perturbation follows the ellipse of the :class:`PowerLaw`, so a constant amplitude distorts
    every isodensity contour by the same fraction of its size. The multipole convergence is:

    .. math::

        \kappa_m(R, \varphi) = \frac{1}{2}
            \left(\frac{\theta_{\rm E}}{R}\right)^{\gamma - 1}
            k_m \cos\!\bigl(m(\varphi + \phi - \phi_m)\bigr), \qquad
        R = \sqrt{q x^2 + y^2 / q}, \qquad
        \varphi = \arctan\!\frac{y}{q x}

    where :math:`x` and :math:`y` are along the major and minor axes of the ellipse, :math:`q` is its
    axis ratio, :math:`\varphi` is its eccentric angle, :math:`\phi` is its position angle
    (``angle()``), :math:`\gamma` is the power-law slope and :math:`\theta_{\rm E}` is the Einstein
    radius in the intermediate-axis convention (``einstein_radius_intermediate_from``). The amplitude
    :math:`k_m` and angle :math:`\phi_m` are parameterised via:

    .. math::

        \mathrm{multipole\_comps} =
            \bigl(k_m \sin(m \phi_m),\, k_m \cos(m \phi_m)\bigr)

    **The angle is referenced to the sky**, counter-clockwise from the positive x-axis, like the angle
    of :class:`PowerLawMultipole`. For a circular profile the components of the two have the same meaning,
    and for ``m=3`` and ``m=4`` their convergence and deflections are identical. For an ellipse,
    :math:`\phi_m` is the position angle of the major axis plus the eccentric angle of the multipole
    from that axis, :math:`\varphi_m = \phi_m - \phi`, so it is the direction on the sky only along the
    axes of the ellipse. The shape of the contours depends on :math:`\varphi_m`, which
    ``k_m_and_varphi_m_from`` returns: for ``m=4``, 0 degrees is disky and 45 degrees is boxy.

    The components are not defined relative to the major axis because its direction is ambiguous by 180
    degrees, which reverses an ``m=1`` or ``m=3`` multipole, and is undefined for a circle. With the
    definition above the mass distribution varies continuously with ``ell_comps`` and
    ``multipole_comps``, including where ``angle()`` jumps from 135 to -45 degrees and at a circle.

    **The amplitude is not a fractional distortion of the isodensity contours.** Relative to the
    :class:`PowerLaw` convergence :math:`\kappa_{\rm PL}`,

    .. math::

        \frac{\kappa_m}{\kappa_{\rm PL}} =
            \frac{k_m \cos\!\bigl(m(\varphi + \phi - \phi_m)\bigr)}{3 - \gamma}

    so a small amplitude changes the radius of an isodensity contour by at most the fraction
    :math:`k_m / [(3 - \gamma)(\gamma - 1)]`. The total convergence is positive everywhere if the
    amplitudes of all multipoles added to the :class:`PowerLaw` satisfy
    :math:`\sum_m |k_m| < 3 - \gamma`. This is sufficient, and is not checked by the profile.

    The convergence of an ``m=4`` multipole can have a non-zero mean in a circle if the ellipse is not
    circular, so this multipole can change the mass enclosed by a circle.

    Most of the deflection of an ``m=1`` multipole can be reproduced by moving the centre of the mass
    distribution and the source, so in a model-fit its components are degenerate with ``centre``.

    Parameters
    ----------
    centre : (float, float)
        (y, x) arc-second coordinates of the profile centre (shared with the base :class:`PowerLaw`).
    ell_comps : (float, float)
        Ellipticity components (e1, e2) of the ellipse (shared with the base :class:`PowerLaw`).
    einstein_radius : float
        Einstein radius in arcseconds, in the convention of :class:`PowerLaw` (shared with the base
        :class:`PowerLaw`).
    slope : float
        Logarithmic density slope :math:`\gamma` (shared with the base :class:`PowerLaw`), which must
        satisfy 1 < slope < 3.
    multipole_comps : (float, float)
        The components :math:`(k_m \sin(m \phi_m),\, k_m \cos(m \phi_m))` that encode the multipole
        amplitude and angle. ``convert.multipole_comps_from(k_m=k_m, phi_m=phi_m, m=m)`` returns them
        from an amplitude and an angle in degrees.
    m : int
        Multipole order, which must be 1, 3 or 4.
    truncation : int
        The highest harmonic kept in the Fourier series of the deflections and potential.
    projection_grid : int
        The number of angles used to compute the Fourier coefficients, at least 4 * (truncation + 1).
    method : str
        The solver of the deflections and potential, ``"ordinary"`` (a Fourier series) or
        ``"weighted"`` (a weighted Fourier series). They solve the same equations; the convergence does not
        depend on the choice.

    Notes
    -----
    The convergence is exact, whereas the deflections and potential are truncated series. With the
    default ``truncation`` and ``projection_grid`` the accuracy of both methods was checked for axis
    ratios of 0.3 and above and slopes from 1.2 to 2.8, where the error is below 2e-7 of the largest
    value at the same radius. More elongated ellipses need more harmonics and have not been checked.

    The deflections and potential are computed with code derived from ``eplmp`` by Leon Roman Ecker
    (MIT license, reproduced in ``elliptical_multipole_util.py``).

    Examples
    --------

    mass = al.mp.PowerLaw(
        centre=(0.0, 0.0),
        ell_comps=(-0.1, 0.2),
        einstein_radius=1.0,
        slope=2.2
    )

    multipole = al.mp.PowerLawMultipoleElliptical(
        centre=(0.0, 0.0),
        ell_comps=(-0.1, 0.2),
        einstein_radius=1.0,
        slope=2.2,
        multipole_comps=(0.01, 0.02),
        m=4
    )

    galaxy = al.Galaxy(
        redshift=0.5,
        mass=mass,
        multipole=multipole
    )

    grid=al.Grid2D.uniform(shape_native=(10, 10), pixel_scales=0.1)

    deflections = galaxy.deflections_yx_2d_from(
        grid=grid
    )
    """

    latent_parameters = {
        (
            "multipole_comps_0",
            "multipole_comps_1",
        ): convert.multipole_k_m_phi_m_dict_from
    }

    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        ell_comps: Tuple[float, float] = (0.0, 0.0),
        einstein_radius: float = 1.0,
        slope: float = 2.0,
        multipole_comps: Tuple[float, float] = (0.0, 0.0),
        m: int = 4,
        truncation: int = 96,
        projection_grid: int = 2048,
        method: str = "ordinary",
    ):
        super().__init__(centre=centre, ell_comps=ell_comps)

        if method not in ("ordinary", "weighted"):
            raise ValueError("method must be 'ordinary' or 'weighted'.")
        if m not in (1, 3, 4):
            raise ValueError("Only m=1,3,4 are supported.")
        if int(truncation) != truncation or truncation < 4:
            raise ValueError("truncation must be an integer >= 4.")
        if int(projection_grid) != projection_grid or projection_grid < 4 * (
            truncation + 1
        ):
            raise ValueError("projection_grid must be an integer >= 4*(truncation+1).")
        if is_concrete_scalar(slope) and (not np.isfinite(slope) or not 1 < slope < 3):
            raise exc.ModelParameterException("slope must satisfy 1 < slope < 3.")
        if is_concrete_scalar(einstein_radius) and (
            not np.isfinite(einstein_radius) or einstein_radius <= 0
        ):
            raise exc.ModelParameterException(
                "einstein_radius must be positive and finite."
            )

        self.m = int(m)
        self.einstein_radius = einstein_radius
        self.slope = slope
        self.multipole_comps = multipole_comps
        self.truncation = int(truncation)
        self.projection_grid = int(projection_grid)
        self.method = method

    def __model_valid__(self, xp=np):
        """
        Whether the `slope` and `einstein_radius` are also ones which the constructor accepts (see
        `EllProfile.__model_valid__`).
        """
        is_valid = xp.logical_and(
            validate.is_valid_in_range(
                getattr(self, "slope", None), lower=1.0, upper=3.0, xp=xp
            ),
            validate.is_valid_in_range(
                getattr(self, "einstein_radius", None), lower=0.0, upper=np.inf, xp=xp
            ),
        )
        return xp.logical_and(super().__model_valid__(xp=xp), is_valid)

    def einstein_radius_intermediate_from(self, xp=np):
        r"""
        The Einstein radius in the intermediate-axis convention the multipole formulae are written in.

        The ``einstein_radius`` of this profile follows the convention of :class:`PowerLaw`, so that the two
        can share it. The conversion is the one given in :class:`PowerLawIntermediate`,
        :math:`\theta_{\rm E} = \sqrt{q} \, [2 / (1 + q)]^{1 / (\gamma - 1)} \, \theta_{\rm PL}`.

        Parameters
        ----------
        xp
            Numerical backend module, typically ``numpy`` or ``jax.numpy``.
        """
        axis_ratio = self.axis_ratio(xp=xp)
        return (
            self.einstein_radius
            * xp.sqrt(axis_ratio)
            * (2.0 / (1.0 + axis_ratio)) ** (1.0 / (self.slope - 1.0))
        )

    def _ellipse_frame_comps_from(self, xp=np):
        """
        The multipole components with their angle measured from the major axis, as the solvers use them.

        This subtracts ``angle()`` from the angle of the multipole. The grid is rotated by the same
        ``angle()``, so where it jumps by 180 degrees the two changes cancel.

        Parameters
        ----------
        xp
            Numerical backend module, typically ``numpy`` or ``jax.numpy``.
        """
        m_angle = self.m * self.angle_radians(xp=xp)
        cos, sin = xp.cos(m_angle), xp.sin(m_angle)
        comp_sin, comp_cos = self.multipole_comps

        return comp_sin * cos - comp_cos * sin, comp_cos * cos + comp_sin * sin

    def k_m_and_varphi_m_from(self, xp=np) -> Tuple[float, float]:
        """
        The amplitude of the multipole and its eccentric angle from the major axis, in degrees.

        These describe the shape of the isodensity contours. For ``m=4``, angles of 0 and 45 degrees are
        disky and boxy contours for a positive amplitude. For ``m=1`` and ``m=3`` the angle depends on which
        end of the major axis it is measured from, so it jumps where ``angle()`` does.

        Parameters
        ----------
        xp
            Numerical backend module, typically ``numpy`` or ``jax.numpy``.
        """
        return convert.multipole_k_m_and_phi_m_from(
            multipole_comps=self._ellipse_frame_comps_from(xp=xp), m=self.m, xp=xp
        )

    def _solver(self):
        """
        The solver selected by ``method``, set up for this profile's truncation and projection grid.
        """
        cls = (
            WeightedFourierMultipole
            if self.method == "weighted"
            else OrdinaryFourierMultipole
        )
        return cls(truncation=self.truncation, projection_grid=self.projection_grid)

    def _solver_parameters_from(self, xp=np):
        """
        This profile's parameters under the names and conventions of the solvers.
        """
        a_sin, a_cos = self._ellipse_frame_comps_from(xp=xp)

        return dict(
            m=self.m,
            q=self.axis_ratio(xp=xp),
            gamma=self.slope,
            theta_E=self.einstein_radius_intermediate_from(xp=xp),
            a_sin=a_sin,
            a_cos=a_cos,
        )

    @staticmethod
    def _safe_coordinates_from(grid, x_centre: float, xp=np):
        """
        The (x, y) coordinates of a grid in the frame of the ellipse, with the exact centre replaced by
        the point ``(x_centre, 0)``, and a mask which is ``True`` at the exact centre.

        The polar angle and its derivatives are undefined at the centre. Moving the centre before they are
        computed, and selecting the result afterwards where a value at the centre is defined (a
        double-`where`), makes the value and JAX gradient finite there (PyAutoGalaxy#769).
        """
        y = grid.array[:, 0]
        x = grid.array[:, 1]
        is_centre = (x == 0.0) & (y == 0.0)
        return xp.where(is_centre, x_centre, x), y, is_centre

    @aa.over_sample
    @aa.decorators.to_array
    @aa.decorators.transform
    def convergence_2d_from(
        self, grid: aa.type.Grid2DLike, xp=np, **kwargs
    ) -> np.ndarray:
        """
        Returns the two dimensional projected convergence on a grid of (y,x) arc-second coordinates.

        The convergence diverges at the centre, as it does for :class:`PowerLaw`. The radius is limited to the
        solver's minimum radius of 1e-12", so at exactly the centre this returns the large but finite value at
        that distance along the major axis, with a finite JAX gradient.

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the convergence is computed on.
        """
        solver = self._solver()
        x, y, _ = self._safe_coordinates_from(grid=grid, x_centre=solver.r_min, xp=xp)

        return solver.convergence(x, y, xp=xp, **self._solver_parameters_from(xp=xp))

    @aa.decorators.to_array
    @aa.decorators.transform
    def potential_2d_from(
        self, grid: aa.type.Grid2DLike, xp=np, **kwargs
    ) -> np.ndarray:
        """
        Calculate the potential on a grid of (y,x) arc-second coordinates, which is 0 at exactly the centre.

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the potential is computed on.
        """
        x, y, is_centre = self._safe_coordinates_from(grid=grid, x_centre=1.0, xp=xp)

        potential = self._solver().potential(
            x, y, xp=xp, **self._solver_parameters_from(xp=xp)
        )

        return xp.where(is_centre, 0.0, potential)

    @aa.decorators.to_vector_yx
    @aa.decorators.transform(rotate_back=True)
    def deflections_yx_2d_from(
        self, grid: aa.type.Grid2DLike, xp=np, **kwargs
    ) -> np.ndarray:
        """
        Calculate the deflection angles on a grid of (y,x) arc-second coordinates.

        Depending on ``m`` and ``slope``, the deflection goes to 0, tends to a non-zero limit or diverges
        towards the centre; by convention it is 0 at exactly the centre (PyAutoGalaxy#769).

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the deflection angles are computed on.
        """
        x, y, is_centre = self._safe_coordinates_from(grid=grid, x_centre=1.0, xp=xp)

        deflections_x, deflections_y = self._solver().deflection(
            x, y, xp=xp, **self._solver_parameters_from(xp=xp)
        )
        deflections = xp.stack((deflections_y, deflections_x), axis=-1)

        return xp.where(is_centre[:, None], 0.0, deflections)

    def convergence_func(self, grid_radius, xp=np):
        """
        The mean convergence in a circle, as a function of its radius.

        This is zero for ``m=1`` and ``m=3``. For ``m=4`` it is the n=0 term of the Fourier series of the
        convergence in the polar angle, which is not zero in general.

        Parameters
        ----------
        grid_radius
            The radial distances from the profile centre at which the mean convergence is evaluated.
        """
        radii = grid_radius.array if hasattr(grid_radius, "array") else grid_radius
        radii = xp.asarray(radii)

        if self.m != 4:
            return xp.zeros_like(radii)

        parameters = self._solver_parameters_from(xp=xp)
        theta_e = parameters.pop("theta_E")
        _, cosine, _ = self._solver().coefficients(xp=xp, **parameters)

        return 0.5 * (theta_e / radii) ** (self.slope - 1.0) * cosine[0]
