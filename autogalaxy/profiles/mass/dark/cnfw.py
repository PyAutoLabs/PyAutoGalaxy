import numpy as np

from typing import Tuple

from autogalaxy.profiles.mass.dark.abstract import AbstractgNFW
from autogalaxy.profiles.mass.abstract.mge import MGEDecomposer

import autoarray as aa
from autogalaxy.profiles import validate


def _F_and_dev_F_small_from(theta, radius, is_small, xp=np):
    r"""
    ``F_func_from`` and ``dev_F_func_from`` for ``0 < theta < radius / 2``, in a form free of
    cancellation (PyAutoGalaxy#769).

    With :math:`R` = ``radius``, :math:`S = \sqrt{R^2 - \theta^2}`,
    :math:`A = {\rm arccosh}(R / \theta) = \ln((R + S) / \theta)` (so that
    :math:`{\rm arctanh}\sqrt{(R - \theta) / (R + \theta)} = A / 2`) and
    :math:`d = R - S = \theta^2 / (R + S)`, the inner closed forms are exactly

    .. math::

        F = R \left[ -R \ln\left(1 - \frac{d}{2R}\right) + d A \right], \qquad
        \frac{\partial F}{\partial R} = 2 \left[ -R \ln\left(1 - \frac{d}{2R}\right)
        - \frac{d^2 A}{2 S} \right],

    in which every term is :math:`O(\theta^2)` or :math:`O(\theta^2 \ln\theta)` and nothing
    cancels. Points outside ``is_small`` are evaluated at ``theta = radius / 4`` (inside the
    domain) and must be discarded by the caller, so the JAX gradient is finite everywhere.
    """
    theta_small = xp.where(is_small, theta, 0.25 * radius)
    S = xp.sqrt((radius - theta_small) * (radius + theta_small))
    d = theta_small**2 / (radius + S)
    A = xp.log((radius + S) / theta_small)
    log_term = -radius * xp.log1p(-d / (2.0 * radius))

    F_small = radius * (log_term + d * A)
    dev_F_small = 2.0 * (log_term - d**2 * A / (2.0 * S))

    return F_small, dev_F_small


def F_func_from(theta, radius, xp=np):
    """
    The cNFW projected-mass function ``F(theta; radius)`` of Shajib (2019) used by the cNFW
    deflections, for ``theta > 0``.

    The inner (``theta < radius``) and outer (``theta > radius``) closed forms are each
    evaluated on a ``theta`` inside their own domain (the other branch's points are swapped for
    a safe value first), and ``theta == radius`` uses their common limit. Evaluating a branch
    outside its domain gives NaN there, and although ``where`` discards that value, its NaN
    gradient still reaches JAX's ``grad``.

    For ``0 < theta < radius / 2`` the inner closed form, which subtracts two terms of size
    ``radius**2 ln(2 radius / theta)`` to leave ``O(theta**2 ln theta)``, is replaced by the
    exact rearrangement of ``_F_and_dev_F_small_from``. ``F`` tends to 0 as ``theta -> 0`` and is
    exactly 0 at ``theta = 0``.
    """
    is_small = (theta > 0) & (theta < 0.5 * radius)
    is_inner = (theta >= 0.5 * radius) & (theta < radius)
    is_edge = theta == radius
    is_outer = theta > radius

    F_small, _ = _F_and_dev_F_small_from(theta, radius, is_small, xp=xp)

    theta_inner = xp.where(is_inner, theta, 0.75 * radius)
    theta_outer = xp.where(is_outer, theta, 2.0 * radius)
    theta_edge = xp.where(is_edge, theta, radius)

    F_inner = radius / 2 * xp.log(2 * radius / theta_inner) - xp.sqrt(
        radius**2 - theta_inner**2
    ) * xp.arctanh(xp.sqrt((radius - theta_inner) / (radius + theta_inner)))

    F_outer = radius / 2 * xp.log(2 * radius / theta_outer) + xp.sqrt(
        theta_outer**2 - radius**2
    ) * xp.arctan(xp.sqrt((theta_outer - radius) / (theta_outer + radius)))

    # Both closed forms meet at radius / 2 * ln(2) with slope 1 / 2 in theta; the added
    # (theta - radius) is zero in value and gives the edge branch that slope.
    F_edge = radius / 2 * xp.log(2 * radius / theta_edge) + (theta_edge - radius)

    F = theta * 0.0
    F = xp.where(is_inner, F_inner, F)
    F = xp.where(is_edge, F_edge, F)
    F = xp.where(is_outer, F_outer, F)

    return xp.where(is_small, F_small, 2 * radius * F)


def dev_F_func_from(theta, radius, xp=np):
    """
    The derivative of ``F_func_from`` with respect to ``radius``, for ``theta > 0``.

    Each closed form is evaluated on a ``theta`` inside its own domain, as in ``F_func_from``,
    so that its JAX gradient is finite everywhere. Below ``radius / 2`` it uses the
    cancellation-free form of ``_F_and_dev_F_small_from``, and it is exactly 0 at ``theta = 0``.
    """
    is_small = (theta > 0) & (theta < 0.5 * radius)
    is_inner = (theta >= 0.5 * radius) & (theta < radius)
    is_edge = theta == radius
    is_outer = theta > radius

    _, dev_F_small = _F_and_dev_F_small_from(theta, radius, is_small, xp=xp)

    theta_inner = xp.where(is_inner, theta, 0.75 * radius)
    theta_outer = xp.where(is_outer, theta, 2.0 * radius)

    dev_F_inner = radius * xp.log(2 * radius / theta_inner) - (
        2 * radius**2 - theta_inner**2
    ) / xp.sqrt(radius**2 - theta_inner**2) * xp.arctanh(
        xp.sqrt((radius - theta_inner) / (radius + theta_inner))
    )

    dev_F_outer = radius * xp.log(2 * radius / theta_outer) + (
        theta_outer**2 - 2 * radius**2
    ) / xp.sqrt(theta_outer**2 - radius**2) * xp.arctan(
        xp.sqrt((theta_outer - radius) / (theta_outer + radius))
    )

    dev_F = theta * 0.0
    dev_F = xp.where(is_inner, dev_F_inner, dev_F)
    # Both closed forms meet at radius * (ln(2) - 1 / 2) with slope 1 / 3 in theta; the
    # added (theta - radius) / 3 is zero in value and gives the edge branch that slope.
    theta_edge = xp.where(is_edge, theta, radius)
    dev_F_edge = radius * (xp.log(2) - 1 / 2) + (theta_edge - radius) / 3.0
    dev_F = xp.where(is_edge, dev_F_edge, dev_F)
    dev_F = xp.where(is_outer, dev_F_outer, dev_F)

    return xp.where(is_small, dev_F_small, 2 * dev_F)


class cNFW(AbstractgNFW):
    r"""
    Elliptical cored NFW (cNFW) dark matter halo profile.

    The three-dimensional density profile introduces a constant-density core of
    radius :math:`r_c` that suppresses the central cusp of the standard NFW profile:

    .. math::

        \rho(r) = \frac{\rho_0 \, r_s^3}{(r + r_c)(r + r_s)^2}

    where :math:`r_c` is the core radius (``core_radius``) and :math:`r_s` is the
    scale radius (``scale_radius``).  In the limit :math:`r_c \to 0` the profile
    approaches the standard NFW density.

    The convergence and deflection angles are computed via a Multi-Gaussian
    Expansion (MGE) decomposition following Shajib (2019).

    References
    ----------
    - Read, Agertz & Collins 2016, MNRAS, 459, 2573
    - Shajib 2019, MNRAS, 488, 1387  (arXiv:1906.08263)
    """

    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        ell_comps: Tuple[float, float] = (0.0, 0.0),
        kappa_s: float = 0.05,
        scale_radius: float = 1.0,
        core_radius: float = 0.01,
    ):
        r"""
        Parameters
        ----------
        centre
            The (y,x) arc-second coordinates of the profile centre.
        ell_comps
            The first and second ellipticity components of the elliptical coordinate system.
        kappa_s
            The overall normalization of the dark matter halo
            (:math:`\kappa_s = \rho_0 D_d r_s / \Sigma_{\rm crit}`).
        scale_radius
            The cored NFW scale radius :math:`r_s`, as an angle on the sky in arcseconds.
        core_radius
            The cored NFW core radius :math:`r_c`, as an angle on the sky in arcseconds.
        """

        super().__init__(centre=centre, ell_comps=ell_comps)

        self.kappa_s = kappa_s
        validate.validate_scale_radius(scale_radius=scale_radius)
        self.scale_radius = scale_radius
        self.core_radius = core_radius

    def deflections_yx_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        return self.deflections_2d_via_mge_from(grid=grid, xp=xp, **kwargs)

    def deflections_2d_via_mge_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        radii_min = self.scale_radius / 1000.0
        radii_max = self.scale_radius * 200.0
        log_sigmas = xp.linspace(xp.log(radii_min), xp.log(radii_max), 20)
        sigmas = xp.exp(log_sigmas)

        mge_decomp = MGEDecomposer(mass_profile=self)

        deflections_via_mge = mge_decomp.deflections_2d_via_mge_from(
            grid=grid,
            xp=xp,
            sigma_log_list=sigmas,
            ellipticity_convention="major",
            three_D=True,
        )
        return deflections_via_mge

    def density_3d_func(self, r, xp=np):

        rho_at_scale_radius = (
            self.kappa_s / self.scale_radius
        )  # density parameter of 3D gNFW

        return (
            rho_at_scale_radius
            * self.scale_radius**3.0
            * (r.array + self.core_radius) ** (-1.0)
            * (r.array + self.scale_radius) ** (-2.0)
        )

    def convergence_func(self, grid_radius, xp=np):
        """
        Radial projected convergence kappa(r), reusing the MGE-of-3D-density decomposition
        (the same machinery `convergence_2d_from` uses with `three_D=True`) evaluated at the
        radial coordinate `grid_radius`.

        cNFW has no closed-form radial convergence helper, so this delegates to the MGE
        Gaussian sum. This hook is reached by `MGEDecomposer.decompose_convergence_via_mge`
        (`three_D=False`, not used by cNFW) and by radial mass integration (`mass_integral`
        -> `mass_angular_within_circle_from` -> Einstein radius).

        The result is the q-independent radial profile (like `NFW.convergence_func`):
        ellipticity is re-introduced by the MGE machinery elsewhere, so no `sigmas_factor`
        rescale is applied (`sigmas_factor=1.0`). Verified to match `convergence_2d_from` for
        the spherical case and to be q-independent for the elliptical case.
        """
        radii = (
            grid_radius.array
            if hasattr(grid_radius, "array")
            else xp.asarray(grid_radius)
        )
        # Track scalar input so we return a scalar (matching other `convergence_func`
        # implementations). `mass_integral` -> scipy.quad feeds scalar radii and a length-1
        # array return would warn (and eventually error) on the array->scalar conversion.
        scalar_input = xp.ndim(radii) == 0
        radii = xp.atleast_1d(radii)
        radii_min = self.scale_radius / 1000.0
        radii_max = self.scale_radius * 200.0
        sigmas = xp.exp(xp.linspace(xp.log(radii_min), xp.log(radii_max), 20))
        mge_decomp = MGEDecomposer(mass_profile=self)
        convergence = mge_decomp._convergence_2d_via_mge_from(
            grid_radii=radii,
            xp=xp,
            sigma_log_list=sigmas,
            three_D=True,
            sigmas_factor=1.0,
        )
        return convergence[0] if scalar_input else convergence

    @aa.over_sample
    @aa.decorators.to_array
    @aa.decorators.transform
    def convergence_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        radii_min = self.scale_radius / 1000.0
        radii_max = self.scale_radius * 200.0
        sigmas = xp.exp(xp.linspace(xp.log(radii_min), xp.log(radii_max), 20))
        mge_decomp = MGEDecomposer(mass_profile=self)
        return mge_decomp.convergence_2d_via_mge_from(
            grid=grid,
            xp=xp,
            sigma_log_list=sigmas,
            ellipticity_convention="major",
            three_D=True,
        )

    @aa.over_sample
    @aa.decorators.to_array
    @aa.decorators.transform
    def potential_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        radii_min = self.scale_radius / 1000.0
        radii_max = self.scale_radius * 200.0
        sigmas = xp.exp(xp.linspace(xp.log(radii_min), xp.log(radii_max), 20))
        mge_decomp = MGEDecomposer(mass_profile=self)
        return mge_decomp.potential_2d_via_mge_from(
            grid=grid,
            xp=xp,
            sigma_log_list=sigmas,
            ellipticity_convention="major",
            three_D=True,
        )


class cNFWSph(cNFW):
    r"""
    Spherical cored NFW (cNFW) dark matter halo profile.

    A special case of :class:`cNFW` with no ellipticity (:math:`q = 1`).  The 3-D
    density and projected convergence follow the same cored-NFW expressions with
    an analytic deflection-angle formula available for the spherical case:

    .. math::

        \rho(r) = \frac{\rho_0 \, r_s^3}{(r + r_c)(r + r_s)^2}

    References
    ----------
    - Read, Agertz & Collins 2016, MNRAS, 459, 2573
    """

    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        kappa_s: float = 0.05,
        scale_radius: float = 1.0,
        core_radius: float = 0.01,
    ):
        r"""
        Parameters
        ----------
        centre
            The (y,x) arc-second coordinates of the profile centre.
        kappa_s
            The overall normalization of the dark matter halo
            (:math:`\kappa_s = \rho_0 D_d r_s / \Sigma_{\rm crit}`).
        scale_radius
            The cored NFW scale radius :math:`r_s`, as an angle on the sky in arcseconds.
        core_radius
            The cored NFW core radius :math:`r_c`, as an angle on the sky in arcseconds.
        """

        super().__init__(centre=centre, ell_comps=(0.0, 0.0))

        self.kappa_s = kappa_s
        validate.validate_scale_radius(scale_radius=scale_radius)
        self.scale_radius = scale_radius
        self.core_radius = core_radius

    @aa.decorators.to_vector_yx
    @aa.decorators.transform
    def deflections_yx_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        Calculate the deflection angles on a grid of (y,x) arc-second coordinates.

        The input grid of (y,x) coordinates are transformed to a coordinate system centred on the profile centre with
        and rotated based on the position angle defined from its `ell_comps` (this is described fully below).

        The numerical backend can be selected via the ``xp`` argument, allowing this
        method to be used with both NumPy and JAX (e.g. inside ``jax.jit``-compiled
        code). This is described fully later in this example.

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the deflection angles are computed on.
        xp
            The numerical backend to use, either `numpy` or `jax.numpy`.
        """
        theta, _ = self._safe_radial_grid_from(grid=grid, xp=xp)

        # deflection = grid * alpha(r) / r. The profile is cored, so alpha(r) / r has a finite
        # limit (the mean convergence at the centre), used at r = 0: the deflection is 0 there
        # and its JAX gradient is that limit.
        deflection_over_radius = self.deflection_over_radius_from(
            theta,
            (self.kappa_s, self.scale_radius, self.core_radius),
            xp,
        )

        return xp.multiply(deflection_over_radius[:, None], grid.array)

    def F_func(self, theta, radius, xp=np):
        return F_func_from(theta, radius, xp=xp)

    def dev_F_func(self, theta, radius, xp=np):
        return dev_F_func_from(theta, radius, xp=xp)

    # (kappa_s, scale_radius, core_radius) of a masked-out `vmapped_deflections_from` slot;
    # the default of ones would put scale_radius == core_radius and divide by zero.
    vmapped_padding_params = (0.0, 1.0, 0.1)

    @staticmethod
    def deflection_over_radius_from(r, params, xp):
        r"""
        The radial deflection of the spherical cNFW divided by the radius, :math:`\alpha(r) / r`.

        The bracket below is :math:`O(r^2)` at small radius and is evaluated without cancellation
        (``F_func_from``, ``dev_F_func_from``), so :math:`\alpha(r)` goes continuously to 0 like
        :math:`r` (there is no clamp on the radius). At :math:`r = 0` exactly its limit,

        .. math::

            \frac{4 \kappa_s r_s^2}{(r_s - r_c)^2} \left[ \frac{1}{2} \ln\frac{r_s}{r_c}
            - \frac{r_s - r_c}{2 r_s} \right],

        the mean convergence at the centre, is returned through a double-``where``, so the value
        and its JAX gradient are finite there.
        """
        kappa_s, scale_radius, core_radius = params[0], params[1], params[2]
        is_positive = r > 0.0
        theta_safe = xp.where(is_positive, r, 1.0)
        factor = 4.0 * kappa_s * scale_radius**2 / (scale_radius - core_radius) ** 2
        bracket = (
            F_func_from(r, scale_radius, xp=xp)
            - F_func_from(r, core_radius, xp=xp)
            - (scale_radius - core_radius) * dev_F_func_from(r, scale_radius, xp=xp)
        )
        limit_at_centre = factor * (
            0.5 * xp.log(scale_radius / core_radius)
            - (scale_radius - core_radius) / (2.0 * scale_radius)
        )
        return xp.where(is_positive, factor * bracket / theta_safe**2, limit_at_centre)

    @staticmethod
    def radial_deflection_from(r, params, xp):
        """
        The radial deflection of the spherical cNFW at radius ``r``: continuous to 0 at the
        centre and exactly 0 at ``r = 0``, with a finite JAX gradient there.
        """
        return r * cNFWSph.deflection_over_radius_from(r, params, xp)

    @aa.over_sample
    @aa.decorators.to_array
    @aa.decorators.transform
    def convergence_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        radii_min = self.scale_radius / 1000.0
        radii_max = self.scale_radius * 200.0
        sigmas = xp.exp(xp.linspace(xp.log(radii_min), xp.log(radii_max), 20))
        mge_decomp = MGEDecomposer(mass_profile=self)
        return mge_decomp.convergence_2d_via_mge_from(
            grid=grid,
            xp=xp,
            sigma_log_list=sigmas,
            ellipticity_convention="major",
            three_D=True,
        )

    @aa.over_sample
    @aa.decorators.to_array
    @aa.decorators.transform
    def potential_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        radii_min = self.scale_radius / 1000.0
        radii_max = self.scale_radius * 200.0
        sigmas = xp.exp(xp.linspace(xp.log(radii_min), xp.log(radii_max), 20))
        mge_decomp = MGEDecomposer(mass_profile=self)
        return mge_decomp.potential_2d_via_mge_from(
            grid=grid,
            xp=xp,
            sigma_log_list=sigmas,
            ellipticity_convention="major",
            three_D=True,
        )
