import numpy as np
from typing import Tuple

import autoarray as aa

from autogalaxy import convert, exc
from autoarray.validate import is_concrete_scalar

from autogalaxy.profiles.mass.abstract.abstract import MassProfile
from autogalaxy.profiles.mass.total import PowerLaw


def radial_and_angle_grid_from(
    grid: aa.type.Grid2DLike, centre: Tuple[float, float] = (0.0, 0.0), xp=np
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Converts the input grid of Cartesian (y,x) coordinates to their correspond radial and polar grids.

    Parameters
    ----------
    grid
        The grid of (y,x) arc-second coordinates that are converted to radial and polar values.
    centre
        The centre of the multipole profile.

    Returns
    -------
    The radial and polar coordinate grids of the input (y,x) Cartesian grid.
    """
    y, x = grid.array.T

    x_shifted = xp.subtract(x, centre[1])
    y_shifted = xp.subtract(y, centre[0])

    radial_grid = xp.sqrt(x_shifted**2 + y_shifted**2)

    angle_grid = xp.arctan2(y_shifted, x_shifted)

    return radial_grid, angle_grid


class PowerLawMultipole(MassProfile):
    r"""Angular multipole perturbation to a power-law total mass distribution.

    This profile provides only the multipole perturbation; it must be combined
    with a :class:`PowerLaw` profile that shares the same ``einstein_radius`` and
    ``slope`` parameters.  The multipole convergence is:

    .. math::

        \kappa_m(r, \phi) = \frac{1}{2}
            \left(\frac{\theta_{\rm E}}{r}\right)^{\gamma - 1}
            k_m \cos\!\bigl(m(\phi - \phi_m)\bigr)

    where :math:`m` is the multipole order, :math:`\gamma` is the power-law slope,
    :math:`k_m` is the multipole amplitude, and :math:`\phi_m` is the multipole
    orientation angle.  The amplitude and angle are parameterised via ellipticity
    components :math:`(\epsilon_1^{\rm mp},\, \epsilon_2^{\rm mp})`:

    .. math::

        k_m = \sqrt{{\epsilon_1^{\rm mp}}^2 + {\epsilon_2^{\rm mp}}^2}, \qquad
        \phi_m = \frac{1}{m} \arctan\!\frac{\epsilon_2^{\rm mp}}{\epsilon_1^{\rm mp}}

    The convergence integrates to zero over all angular positions, so the net mass
    contribution is zero.

    The ``m=1, slope=2`` combination is not supported by this power-law
    expression: its denominator vanishes. The isothermal dipole requires a
    separate logarithmic potential (Chu et al. 2013, equations 5, 8 and 9).
    Concrete parameters are rejected at construction. For a free/traced slope,
    constrain its support to exclude 2 when using ``m=1``; constructor guards
    do not impose constraints inside a JAX trace.

    For ``m=1`` the deflections include a constant, which grows as the slope approaches 2.
    It moves the whole source plane, so the centre of a source needs a prior wide enough
    for it. :class:`PowerLawMultipoleElliptical` has another constant.

    Parameters
    ----------
    m : int
        Multipole order (e.g. 4 for the quadrupole-like ``m=4`` mode).
    centre : (float, float)
        (y, x) arc-second coordinates of the profile centre.
    einstein_radius : float
        Einstein radius in arcseconds (shared with the base :class:`PowerLaw`).
    slope : float
        Logarithmic density slope :math:`\gamma` (shared with the base :class:`PowerLaw`).
    multipole_comps : (float, float)
        Ellipticity-like components :math:`(\epsilon_1^{\rm mp},\, \epsilon_2^{\rm mp})`
        that encode the multipole amplitude and orientation.

    References
    ----------
    Chu, Lin, Li & Kang (2013), ApJ, 765, 134.  arXiv:1302.5482
    Evans & Witt (2003), MNRAS, 345, 1351.

    Examples
    --------

    mass = al.mp.PowerLaw(
        centre=(0.0, 0.0),
        ell_comps=(-0.1, 0.2),
        einstein_radius=1.0,
        slope=2.2
    )

    multipole = al.mp.PowerLawMultipole(
        centre=(0.0, 0.0),
        einstein_radius=1.0,
        slope=2.2,
        multipole_comps=(0.3, 0.2)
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
        ("multipole_comps_0", "multipole_comps_1"): convert.multipole_k_m_phi_m_dict_from
    }

    def __init__(
        self,
        m=4,
        centre: Tuple[float, float] = (0.0, 0.0),
        einstein_radius: float = 1.0,
        slope: float = 2.0,
        multipole_comps: Tuple[float, float] = (0.0, 0.0),
    ):
        super().__init__(centre=centre, ell_comps=(0.0, 0.0))

        self.m = int(m)
        if self.m == 1 and is_concrete_scalar(slope) and slope == 2.0:
            raise exc.ModelParameterException(
                "PowerLawMultipole m=1 / slope=2 is degenerate: the power-law "
                "denominator vanishes. The isothermal dipole requires a separate "
                "logarithmic potential; exclude slope=2 from a free m=1 model."
            )

        self.einstein_radius = einstein_radius
        self.slope = slope

        self.multipole_comps = multipole_comps

    def __model_valid__(self, xp=np):
        """
        Whether the constructor also accepts the `slope`, which cannot be 2 for m = 1 (see
        `EllProfile.__model_valid__`).
        """
        is_valid = super().__model_valid__(xp=xp)

        if getattr(self, "m", None) != 1:
            return is_valid

        return xp.logical_and(is_valid, getattr(self, "slope", None) != 2.0)

    def k_m_and_angle_m_from(self, xp=np) -> Tuple[float, float]:
        """
        Return the multipole normalization ``k_m`` and orientation angle ``angle_m``.

        The multipole normalization and angle are computed from the multipole component
        parameters ``(epsilon_1, epsilon_2)`` using
        :func:`convert.multipole_k_m_and_phi_m_from`. The returned angle is converted
        from degrees to radians.

        The numerical backend can be selected via the ``xp`` argument, allowing this
        method to be used with both NumPy and JAX (e.g. inside ``jax.jit``-compiled
        code).

        Parameters
        ----------
        xp
            Numerical backend module, typically ``numpy`` or ``jax.numpy``.

        Returns
        -------
        k_m
            The multipole normalization.
        angle_m
            The multipole orientation angle in radians.
        """
        k_m, angle_m = convert.multipole_k_m_and_phi_m_from(
            multipole_comps=self.multipole_comps, m=self.m, xp=xp
        )
        angle_m *= xp.asarray(np.pi / 180.0)

        return k_m, angle_m

    def get_shape_angle(
        self,
        base_profile: PowerLaw,
    ) -> float:
        """
        The shape angle is the offset between the angle of the ellipse and the angle of the multipole,
        this defines the shape that the multipole takes.

        In the case of the m=4 multipole, angles of 0 indicate pure diskiness, angles +- 45
        indicate pure boxiness.

        Parameters
        ----------
        base_profile
            The base power-law mass profile that is perturbed by the multipole.

        Returns
        -------
        The angle between the ellipse and the multipole, in degrees, between +- 180/m.
        """

        angle = (
            convert.angle_from(base_profile.ell_comps)
            - convert.multipole_k_m_and_phi_m_from(self.multipole_comps, self.m)[1]
        )
        while angle < -180 / self.m:
            angle += 360 / self.m
        while angle > 180 / self.m:
            angle -= 360 / self.m

        return angle

    def jacobian(
        self, a_r: np.ndarray, a_angle: np.ndarray, polar_angle_grid: np.ndarray, xp=np
    ) -> Tuple[np.ndarray, Tuple]:
        """
        The Jacobian transformation from polar to cartesian coordinates.

        Parameters
        ----------
        a_r
            Ask Aris
        a_angle
            Ask Aris
        polar_angle_grid
            The polar angle coordinates of the input (y,x) Cartesian grid of coordinates.
        """
        return (
            a_r * xp.sin(polar_angle_grid) + a_angle * xp.cos(polar_angle_grid),
            a_r * xp.cos(polar_angle_grid) - a_angle * xp.sin(polar_angle_grid),
        )

    def _polar_terms_from(self, grid: aa.type.Grid1D2DLike, xp=np) -> Tuple:
        """
        The terms which the deflection angles and the potential share, for a grid in the frame of the profile.

        The radius is replaced by 1 at exactly the centre, where the caller selects the value (see
        `deflections_yx_2d_from`).

        Returns
        -------
        cos(phi), sin(phi), cos(m (phi - angle_m)), sin(m (phi - angle_m)), the radial term of the deflection
        angles, the radius and whether each coordinate is exactly the centre.
        """
        y = grid.array[:, 0]
        x = grid.array[:, 1]

        radius_squared = x**2 + y**2
        is_centre = radius_squared == 0.0
        radius_safe = xp.sqrt(xp.where(is_centre, 1.0, radius_squared))

        cos_phi = x / radius_safe
        sin_phi = y / radius_safe

        # cos(m phi) and sin(m phi) from (cos phi + i sin phi)^m.
        exp_m_phi = (cos_phi + 1j * sin_phi) ** self.m
        cos_m_phi = xp.real(exp_m_phi)
        sin_m_phi = xp.imag(exp_m_phi)

        k_m, angle_m = self.k_m_and_angle_m_from(xp=xp)

        cos_m_angle_m = xp.cos(self.m * angle_m)
        sin_m_angle_m = xp.sin(self.m * angle_m)

        # cos(m (phi - angle_m)) and sin(m (phi - angle_m)).
        cos_m_delta = cos_m_phi * cos_m_angle_m + sin_m_phi * sin_m_angle_m
        sin_m_delta = sin_m_phi * cos_m_angle_m - cos_m_phi * sin_m_angle_m

        radial_term = (
            self.einstein_radius ** (self.slope - 1.0)
            * radius_safe ** (2.0 - self.slope)
            / (self.m**2.0 - (3.0 - self.slope) ** 2.0)
            * k_m
        )

        return (
            cos_phi,
            sin_phi,
            cos_m_delta,
            sin_m_delta,
            radial_term,
            radius_safe,
            is_centre,
        )

    @aa.decorators.to_vector_yx
    @aa.decorators.transform
    def deflections_yx_2d_from(
        self, grid: aa.type.Grid1D2DLike, xp=np, **kwargs
    ) -> np.ndarray:
        r"""
        Calculate the deflection angles on a grid of (y,x) arc-second coordinates.

        The polar angle enters only through :math:`\cos\phi`, :math:`\sin\phi` and
        :math:`e^{i m \phi} = ((x + i y) / r)^m`, which are formed directly from the Cartesian coordinates
        rather than through ``arctan2``. The deflection scales as :math:`r^{2 - \gamma}` with a direction-dependent
        amplitude, so at the centre it tends to a direction-dependent limit (``slope = 2``), diverges or goes to 0;
        by convention it is 0 at exactly the centre (PyAutoGalaxy#769). The radius is replaced by 1 there before
        the square root and the power, and the deflection selected afterwards (a double-`where`), so value and JAX
        gradient are finite at the centre.

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the deflection angles are computed on.
        """
        cos_phi, sin_phi, cos_m_delta, sin_m_delta, radial_term, _, is_centre = (
            self._polar_terms_from(grid=grid, xp=xp)
        )

        a_r = -(3.0 - self.slope) * radial_term * cos_m_delta
        a_angle = self.m * radial_term * sin_m_delta

        deflections = xp.stack(
            (
                a_r * sin_phi + a_angle * cos_phi,
                a_r * cos_phi - a_angle * sin_phi,
            ),
            axis=-1,
        )

        return xp.where(is_centre[:, None], 0.0, deflections)

    @aa.over_sample
    @aa.decorators.to_array
    @aa.decorators.transform
    def convergence_2d_from(
        self, grid: aa.type.Grid1D2DLike, xp=np, **kwargs
    ) -> np.ndarray:
        """
        Returns the two dimensional projected convergence on a grid of (y,x) arc-second coordinates.

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the convergence is computed on.
        """
        r, angle = radial_and_angle_grid_from(grid=grid, xp=xp)
        k_m, angle_m = self.k_m_and_angle_m_from(xp=xp)

        return (
            1.0
            / 2.0
            * (self.einstein_radius / r) ** (self.slope - 1)
            * k_m
            * xp.cos(self.m * (angle - angle_m))
        )

    def convergence_func(self, grid_radius, xp=np):
        """
        The radial (azimuthally-averaged) convergence of a pure multipole perturbation is
        identically zero — the `cos(m(phi - phi_m))` term integrates to zero over angle for
        `m >= 1`, so the multipole adds no net azimuthally-symmetric mass.

        This hook is reached only by radial integration (`mass_integral` ->
        `mass_angular_within_circle_from`); returning the zero monopole means a pure
        multipole correctly encloses zero net mass. `.array` is unwrapped first so the
        return is a plain array rather than an `aa.ArrayIrregular`.
        """
        radii = grid_radius.array if hasattr(grid_radius, "array") else grid_radius
        return xp.zeros_like(radii)

    @aa.decorators.to_array
    @aa.decorators.transform
    def potential_2d_from(
        self, grid: aa.type.Grid2DLike, xp=np, **kwargs
    ) -> np.ndarray:
        r"""
        Calculate the potential on a grid of (y,x) arc-second coordinates, which is 0 at exactly the centre.

        The potential is :math:`\psi(r, \phi) = r^{3 - \gamma} F(\phi)`, so it follows from the radial deflection
        angle as :math:`\psi = r \, \alpha_r / (3 - \gamma)`.

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the potential is computed on.
        """
        _, _, cos_m_delta, _, radial_term, radius, is_centre = self._polar_terms_from(
            grid=grid, xp=xp
        )

        return xp.where(is_centre, 0.0, -radius * radial_term * cos_m_delta)
