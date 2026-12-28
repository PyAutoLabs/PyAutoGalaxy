import numpy as np

from typing import Tuple

import autoarray as aa

from autogalaxy.profiles.mass.abstract.abstract import MassProfile
from autogalaxy.profiles.mass.abstract.mge import (
    MGEDecomposer,
    _clamped_axis_ratio_from,
    _is_circular,
    _near_circular_from,
    _quadrature_sum_from,
    _sigmas_at_clamp_from,
    _spherical_mge_deflections_from,
    _wofz_masked,
)
from autogalaxy.profiles.mass.stellar.abstract import StellarProfile
from autogalaxy.profiles import radial


class Gaussian(MassProfile, StellarProfile):
    r"""
    Elliptical Gaussian stellar mass profile.

    The convergence of the Gaussian mass profile is proportional to the Gaussian surface
    brightness scaled by a mass-to-light ratio:

    .. math::

        \kappa(R) = \Upsilon \, \frac{I}{2\pi\sigma^2}
                    \exp\!\left(-\frac{R^2}{2\sigma^2}\right)

    where :math:`\Upsilon` is the mass-to-light ratio (``mass_to_light_ratio``),
    :math:`I` is the overall intensity normalisation (``intensity``), :math:`\sigma` is
    the Gaussian width (``sigma``), and :math:`R` is the elliptical radius
    :math:`R^2 = x^2 + y^2/q^2` with axis ratio :math:`q`.

    Deflection angles are computed analytically via the Faddeeva (scaled complementary
    error) function :math:`w(z)` following Shajib (2019).

    References
    ----------
    - Shajib 2019, MNRAS, 488, 1387  (arXiv:1906.08263)
    """

    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        ell_comps: Tuple[float, float] = (0.0, 0.0),
        intensity: float = 0.1,
        sigma: float = 1.0,
        mass_to_light_ratio: float = 1.0,
    ):
        r"""
        Parameters
        ----------
        centre
            The (y,x) arc-second coordinates of the profile centre.
        ell_comps
            The first and second ellipticity components of the elliptical coordinate system.
        intensity
            Overall intensity normalisation :math:`I` of the Gaussian (electrons per second).
        sigma
            The Gaussian width :math:`\sigma` in arcseconds.
        mass_to_light_ratio
            The mass-to-light ratio :math:`\Upsilon` in solar units.
        """

        super(MassProfile, self).__init__(centre=centre, ell_comps=ell_comps)
        self.mass_to_light_ratio = mass_to_light_ratio
        self.intensity = intensity
        self.sigma = sigma

    def deflections_yx_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        Calculate the deflection angles at a given set of arc-second gridded coordinates.

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the deflection angles are computed on.

        """
        return self.deflections_2d_via_analytic_from(grid=grid, xp=xp, **kwargs)

    @aa.decorators.to_vector_yx
    @aa.decorators.transform(rotate_back=True)
    def deflections_2d_via_analytic_from(
        self, grid: aa.type.Grid2DLike, xp=np, **kwargs
    ):
        """
        Calculate the deflection angles at a given set of arc-second gridded coordinates.

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the deflection angles are computed on.

        """

        return self._deflections_in_frame_from(grid=grid, xp=xp)

    def _deflections_in_frame_from(self, grid: aa.type.Grid2DLike, xp=np):
        """
        The (y,x) deflection angles on a ``grid`` already in the profile's reference
        frame (centred and rotated), without the transform decorators.

        Shared by ``deflections_2d_via_analytic_from`` and ``potential_2d_from`` so the
        potential is the exact line integral of the same deflection field.
        """
        if _is_circular(self.ell_comps):
            # A circular Gaussian has an exact real radial form -- take it instead of
            # the complex Faddeeva evaluated at the q = 0.9999 clamp. The predicate
            # reads the literal `ell_comps`, which stays a Python float tuple under a
            # trace, so this is not a data-dependent branch and JAX takes it too.
            return _spherical_mge_deflections_from(
                grid=grid,
                amps=xp.atleast_1d(self.mass_to_light_ratio * self._mass_intensity),
                sigmas=xp.atleast_1d(self.sigma),
                xp=xp,
            )

        axis_ratio = self.axis_ratio(xp)

        if xp is np:
            q, sigma = axis_ratio, self.sigma
        else:
            q = _clamped_axis_ratio_from(axis_ratio, xp=xp)
            sigma = _sigmas_at_clamp_from(
                sigmas=self.sigma, axis_ratio=axis_ratio, xp=xp
            )

        deflections = (
            self.mass_to_light_ratio
            * self._mass_intensity
            * sigma
            * xp.sqrt((2 * xp.pi) / (1.0 - q**2.0))
            * self.zeta_from(grid=grid, xp=xp, axis_ratio=q, sigma=sigma)
        )
        deflections = xp.vstack((-1.0 * xp.imag(deflections), xp.real(deflections))).T

        if xp is np:
            return deflections

        return _near_circular_from(
            elliptical=deflections,
            circular=_spherical_mge_deflections_from(
                grid=grid,
                amps=xp.atleast_1d(self.mass_to_light_ratio * self._mass_intensity),
                sigmas=xp.atleast_1d(self.sigma / xp.sqrt(axis_ratio)),
                xp=xp,
            ),
            axis_ratio=axis_ratio,
            xp=xp,
        )

    @aa.over_sample
    @aa.decorators.to_array
    @aa.decorators.transform
    def convergence_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """Calculate the projected convergence at a given set of arc-second gridded coordinates.

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the convergence is computed on.

        """
        return self.convergence_func(
            self.eccentric_radii_grid_from(grid=grid, xp=xp, **kwargs), xp=xp
        )

    def convergence_func(self, grid_radius: float, xp=np) -> float:
        # Named explicitly, because a light and mass profile's own `image_2d_via_radii_from` is that of its light.
        return self.mass_to_light_ratio * Gaussian.image_2d_via_radii_from(
            self, grid_radius, xp=xp
        )

    @aa.over_sample
    @aa.decorators.to_array
    @aa.decorators.transform
    def potential_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        The lensing potential, as the line integral of the analytic deflection field
        from the centre to each grid point,

            psi(x, y) = integral_0^1 alpha(t x, t y) . (x, y) dt,

        with the 20-node Gauss-Legendre rule of ``MGEDecomposer``. A Gaussian is its own
        one-term MGE, so this needs one Faddeeva evaluation per node rather than a
        decomposition into many Gaussians. The potential is zero at the centre.
        """
        y = xp.asarray(grid.array[:, 0], dtype=xp.float64)
        x = xp.asarray(grid.array[:, 1], dtype=xp.float64)

        def node_terms_from(node, weight):
            t = 0.5 * (1.0 + node)
            scaled_grid = aa.Grid2DIrregular(values=xp.stack([t * y, t * x], axis=-1))
            deflections = self._deflections_in_frame_from(grid=scaled_grid, xp=xp)
            return (0.5 * weight * (deflections[:, 0] * y + deflections[:, 1] * x),)

        (potential,) = _quadrature_sum_from(
            node_terms_from,
            nodes=MGEDecomposer._GL_NODES_20,
            weights=MGEDecomposer._GL_WEIGHTS_20,
            initial=(xp.zeros(y.shape[0], dtype=xp.float64),),
            xp=xp,
        )

        return potential

    def image_2d_via_radii_from(self, grid_radii: np.ndarray, xp=np):
        """Calculate the intensity of the Gaussian light profile on a grid of radial coordinates.

        Parameters
        ----------
        grid_radii
            The radial distance from the centre of the profile. for each coordinate on the grid.

        Note: sigma is divided by sqrt(q) here.
        """
        return xp.multiply(
            self._mass_intensity,
            radial.gaussian(
                radii=grid_radii.array,
                sigma=self.sigma,
                axis_ratio=self.axis_ratio(xp),
                xp=xp,
            ),
        )

    def axis_ratio(self, xp=np):
        """
        The axis ratio, clamped at `_AXIS_RATIO_CLAMP` on the NumPy path and for a profile
        with literal `ell_comps = (0.0, 0.0)`.

        It is not clamped for other `ell_comps` on the JAX path. The convergence is
        regular at an axis ratio of 1, and clamping it there gives a wrong gradient with
        respect to `ell_comps` (see `_near_circular_from`). The deflections apply the
        clamp where they need it.
        """
        axis_ratio = super().axis_ratio(xp=xp)

        if xp is np or _is_circular(self.ell_comps):
            return _clamped_axis_ratio_from(axis_ratio, xp=xp)

        return axis_ratio

    def zeta_from(
        self, grid: aa.type.Grid2DLike, xp=np, axis_ratio=None, sigma=None
    ):
        """
        The elliptical Faddeeva term of the deflections, at the profile's own axis ratio
        and width unless others are passed.
        """
        axis_ratio = self.axis_ratio(xp) if axis_ratio is None else axis_ratio
        sigma = self.sigma if sigma is None else sigma

        q = xp.asarray(axis_ratio, dtype=xp.float64)
        q2 = q * q

        y = xp.asarray(grid.array[:, 0], dtype=xp.float64)
        x = xp.asarray(grid.array[:, 1], dtype=xp.float64)

        ind_pos_y = y >= 0

        scale = q / (
            xp.asarray(sigma, dtype=xp.float64)
            * xp.sqrt(xp.asarray(2.0, dtype=xp.float64) * (1.0 - q2))
        )

        xs = x * scale
        ys = xp.abs(y) * scale

        z1 = xs + 1j * ys
        z2 = q * xs + 1j * ys / q

        exp_term = xp.exp(-(xs * xs) * (1.0 - q2) - (ys * ys) * (1.0 / q2 - 1.0))

        if xp is np:
            w2 = _wofz_masked(z2, exp_term)
        else:
            w2 = self.wofz(z2, xp=xp)

        core = -1j * (self.wofz(z1, xp=xp) - exp_term * w2)

        return xp.where(ind_pos_y, core, xp.conj(core))

    # One Faddeeva body for the whole library: `staticmethod` is load-bearing, a
    # bare assignment would bind `self` as `z` at the `self.wofz(z1, xp=xp)` call.
    wofz = staticmethod(MGEDecomposer.wofz)
