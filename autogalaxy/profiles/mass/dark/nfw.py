import numpy as np
from typing import Tuple

import autoarray as aa

from autogalaxy import convert
from autogalaxy.profiles.mass.dark.gnfw import gNFW
from autogalaxy.profiles.mass.abstract.cse import CSESpec, MassProfileCSE

from autogalaxy.profiles.mass.dark import nfw_hk24_util
from autogalaxy.profiles.mass.dark import nfw_elliptical_util
from autogalaxy.profiles.mass.dark.abstract import nfw_h_over_x_from

# Radius (units of r_s) below which the convergence and shear are evaluated at (CENTRE_FLOOR, 0) in the
# profile frame. Both diverge like ln(1 / r) at the centre; the closed-form convergence and the quadrature
# shear are accurate to ~1e-15 relative down to this radius (the quadrature returns NaN by ~1e-200 r_s), and
# the floor keeps the value and its JAX gradient finite at the exact centre.
CENTRE_FLOOR = 1.0e-15


def _floor_centre(x1, x2, xp=np):
    """Move points within ``CENTRE_FLOOR`` of the centre (unit profile frame) to ``(CENTRE_FLOOR, 0)``."""
    centre = x1 * x1 + x2 * x2 < CENTRE_FLOOR * CENTRE_FLOOR
    return xp.where(centre, CENTRE_FLOOR, x1), xp.where(centre, 0.0, x2)


class NFW(gNFW, MassProfileCSE, fixed={"inner_slope": 1.0}):
    r"""
    Elliptical Navarro-Frenk-White (NFW) dark matter halo profile.

    The NFW profile is the special case of the generalised NFW with inner slope
    :math:`\gamma = 1`.  The projected surface mass density (convergence) is:

    .. math::

        \kappa_{\rm NFW}(x) = 2 \kappa_s \, g(x), \qquad x = \frac{\xi}{r_s}

    where :math:`\xi` is the elliptical radius, :math:`r_s` is the scale radius,
    :math:`\kappa_s = \rho_s r_s / \Sigma_{\rm crit}` is the dimensionless
    characteristic convergence, and

    .. math::

        g(x) = \begin{cases}
            \dfrac{1 - \tfrac{1}{\sqrt{1-x^2}}\,\mathrm{arccosh}(1/x)}{x^2 - 1}
            & x < 1 \\[6pt]
            \dfrac{1}{3} & x = 1 \\[6pt]
            \dfrac{1 - \tfrac{1}{\sqrt{x^2-1}}\,\arccos(1/x)}{x^2 - 1}
            & x > 1
        \end{cases}

    Deflection angles are computed analytically via the Heyrovský & Karamazov (2024)
    formalism, or alternatively via a cored-steep-ellipsoid (CSE) decomposition
    following Oguri (2021).

    References
    ----------
    - Navarro, Frenk & White 1996, ApJ, 462, 563
    - Navarro, Frenk & White 1997, ApJ, 490, 493
    - Oguri 2021, PASP, 133, 074504  (arXiv:2106.11464)
    - Heyrovský & Karamazov 2024 (arXiv:2407.xxxxx)
    """

    def _e_autolens(self, xp=np):
        """
        The ellipticity magnitude sqrt(e1^2 + e2^2). `sqrt` has a NaN JAX gradient at
        ell_comps = (0, 0), so traced components are nudged off the origin there
        (`convert._nudge_off_origin`, PyAutoGalaxy#774); values are unchanged.
        """
        ell_comps_1 = convert._nudge_off_origin(
            self.ell_comps[0], self.ell_comps[1], xp=xp
        )
        return xp.sqrt(ell_comps_1**2 + self.ell_comps[0] ** 2)

    def deflections_yx_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        return self.deflections_2d_via_analytic_from(grid=grid, xp=xp, **kwargs)

    @aa.decorators.to_vector_yx
    @aa.decorators.transform(rotate_back=True)
    def deflections_2d_via_analytic_from(
        self, grid: aa.type.Grid2DLike, xp=np, **kwargs
    ):
        """
        Analytic deflection angles of Heyrovsky & Karamazov 2024 (Eqs. 30 & 31), evaluated in the
        cancellation-free form of `nfw_elliptical_util.nfw_frame` (PyAutoGalaxy#819).

        The closed form, as written, is 0/0 at the two foci (x', y') = (+-e r_s, 0) of the profile
        (e = 2 sqrt(eps) / (1 + eps)) and lost all its digits within ~1e-9 r_s of them; the kernel
        used here is accurate to a few ulp there, takes the analytic limit at the foci and is 0 at
        the centre. Under JAX (``xp`` is ``jax.numpy``) the kernel carries a ``jax.custom_jvp``
        whose position derivative is accurate next to the foci too (see
        `nfw_elliptical_util.nfw_frame_jax`); its values are the same, bit for bit.

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the deflection angles are computed on.
        """

        # q = (1 - eps) / (1 + eps); the HK24 eccentricity is e = sqrt(1 - q^2) = 2 sqrt(eps) / (1 + eps).
        e_autolens = self._e_autolens(xp=xp)
        e_hk24 = 2 * xp.sqrt(e_autolens) / (1 + e_autolens)

        # Define dimensionless length coords

        x1 = grid.array[:, 1] / self.scale_radius
        x2 = grid.array[:, 0] / self.scale_radius

        # For a circular profile (e = 0) the stable spherical form `nfw_h_over_x_from` is used, as
        # before (the elliptical kernel reduces to it at q = 1, but this keeps e = 0 bit-identical),
        # and the elliptical kernel is evaluated at a safe q so its unused branch stays finite. The
        # spherical branch's centre (r = 0) is moved to a harmless point and zeroed afterwards.
        is_circular = e_hk24 == 0.0
        q = xp.where(is_circular, 0.5, (1.0 - e_autolens) / (1.0 + e_autolens))

        if xp is np:
            deflection_x, deflection_y = nfw_elliptical_util.nfw_frame(x1, x2, q, xp=np)
        else:
            deflection_x, deflection_y = nfw_elliptical_util.nfw_frame_jax(x1, x2, q)

        deflection_x = self.kappa_s * deflection_x
        deflection_y = self.kappa_s * deflection_y

        mask = x1**2 + x2**2 > 0.0
        x1_c = xp.where(mask, x1, 1.0)
        x2_c = xp.where(mask, x2, 0.0)
        radius = xp.sqrt(x1_c**2 + x2_c**2)
        circular_factor = xp.where(
            mask, 4 * self.kappa_s * nfw_h_over_x_from(radius, xp=xp) / radius, 0.0
        )
        deflection_x = xp.where(is_circular, circular_factor * x1_c, deflection_x)
        deflection_y = xp.where(is_circular, circular_factor * x2_c, deflection_y)

        return xp.multiply(self.scale_radius, xp.vstack((deflection_y, deflection_x)).T)

    def convergence_func(self, grid_radius: float, xp=np) -> float:
        grid_radius = (1.0 / self.scale_radius) * grid_radius.array + 0j
        return xp.real(
            2.0
            * self.kappa_s
            * xp.array(self.coord_func_g(grid_radius=grid_radius, xp=xp))
        )

    def cse_spec(self, grid_radii: np.ndarray, xp=np) -> CSESpec:
        """
        The convergence is decomposed into 30 CSEs fitted at 60 radii to the NFW
        convergence of equation (12) of Oguri 2021 (https://arxiv.org/abs/2106.11464),
        from 0.005 to the larger of 7.5 and the largest input radius.
        """
        radii_min = 0.005
        radii_max = xp.maximum(7.5, xp.max(grid_radii))

        def nfw_2d(r):
            grid_radius = (1.0 / self.scale_radius) * r + 0j
            return xp.real(
                2.0 * self.kappa_s * self.coord_func_g(grid_radius=grid_radius, xp=xp)
            )

        def radii_from(total):
            return xp.logspace(xp.log10(radii_min), xp.log10(radii_max), total)

        return CSESpec(
            func=nfw_2d,
            core_radii_from=radii_from,
            sample_radii_from=radii_from,
            total_cses=30,
            sample_points=60,
        )

    @aa.decorators.to_vector_yx
    @aa.decorators.transform
    def shear_yx_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        Analytic shear of Heyrovsky & Karamazov 2024 (Eqs. 35 & 36), replaced where it is inaccurate.

        The closed form is 0/0 at the two foci (x', y') = (+-e r_s, 0) of the profile, like the
        deflections (PyAutoGalaxy#819), and was wrong by orders of magnitude next to them (gamma_1 =
        -56 at a focus where kappa = 0.17). It is also 0/0 on the homoeoid xi = r_s, and the former
        clipping of |x'|, |y'| < 1e-6 r_s to 1e-6 r_s made it wrong on the minor axis inside the scale
        radius (gamma_1 5x too large at xi = r_s for q = 0.2). Now:

        - NumPy: the closed form on the unclipped coordinates, except where it is less accurate than
          ~1e-11 relative (measured, see `nfw_elliptical_util.shear_quadrature_region`): there the
          shear is the trace-free part of the position Jacobian from Keeton's (2001) 1-D integrals
          (`nfw_elliptical_util.shear_frame_quadrature`), which are regular at the foci.
        - JAX: for ``xi < XI_Q`` the same quadrature shear, the closed form beyond. Both branches are evaluated on safe inputs and then selected, so
          gradients stay finite.

        A circular profile uses the same rule (the quadrature is exact at q = 1; the closed form at
        e = 0 is 0/0 on the axes and loses all its digits near the centre). The shear diverges like
        ln(1 / r) at the centre of an elliptical profile; within ``CENTRE_FLOOR`` (1e-15) r_s of it the
        value at (``CENTRE_FLOOR``, 0) r_s in the profile frame is returned. Before PyAutoGalaxy#837
        every point within 1e-6 r_s of the centre in both coordinates returned the value at
        (1e-6, 1e-6) r_s (up to 57 % wrong at 1e-12 r_s), and the circular profile clipped each
        coordinate at 1e-6 r_s.

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the deflection angles are computed on.

        """

        # Convert e definitions:
        # from q = (1-e)/(1+e) to q = sqrt(1-e**2)

        e_autolens = self._e_autolens(xp=xp)
        e_hk24 = 2 * xp.sqrt(e_autolens) / (1 + e_autolens)

        # Define dimensionless length coords

        x1, x2 = _floor_centre(
            grid.array[:, 1] / self.scale_radius,
            grid.array[:, 0] / self.scale_radius,
            xp=xp,
        )

        q = (1.0 - e_autolens) / (1.0 + e_autolens)

        if xp is np:
            with np.errstate(divide="ignore", invalid="ignore"):
                g1, g2 = nfw_hk24_util.g1_g2_from(
                    x1=x1, x2=x2, e=e_hk24, k_s=self.kappa_s, xp=xp
                )
            use_quadrature = nfw_elliptical_util.shear_quadrature_region(x1, x2, q)
            if np.any(use_quadrature):
                g1_q, g2_q = nfw_elliptical_util.shear_frame_quadrature(
                    x1[use_quadrature], x2[use_quadrature], q, xp=np
                )
                g1 = np.array(g1, dtype=float)
                g2 = np.array(g2, dtype=float)
                g1[use_quadrature] = self.kappa_s * g1_q
                g2[use_quadrature] = self.kappa_s * g2_q
        else:
            xi = xp.sqrt(x1**2 + (x2 / q) ** 2)
            use_quadrature = xi < nfw_elliptical_util.XI_Q
            # Each branch on its own safe inputs (xi >= 3 for the closed form, xi < 2 for the
            # quadrature at q >= 0.2), so the unselected one has no NaN / inf gradient.
            g1_c, g2_c = nfw_hk24_util.g1_g2_from(
                x1=xp.where(use_quadrature, 3.0, x1),
                x2=xp.where(use_quadrature, 1.0, x2),
                e=e_hk24,
                k_s=self.kappa_s,
                xp=xp,
            )
            g1_q, g2_q = nfw_elliptical_util.shear_frame_quadrature(
                xp.where(use_quadrature, x1, 0.5),
                xp.where(use_quadrature, x2, 0.25),
                q,
                xp=xp,
            )
            g1 = xp.where(use_quadrature, self.kappa_s * g1_q, g1_c)
            g2 = xp.where(use_quadrature, self.kappa_s * g2_q, g2_c)

        # Rotation for shear

        shear_field = self.rotated_grid_from_reference_frame_from(
            grid=xp.vstack((g2, g1)).T, angle=self.angle(xp) * 2, xp=xp
        )

        return aa.VectorYX2DIrregular(values=shear_field, grid=grid)

    @aa.decorators.to_array
    @aa.decorators.transform
    def convergence_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        Analytic calculation convergence from Heyrovský & Karamazov 2024

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the deflection angles are computed on.

        Returns
        -------
        Convergence

        """

        # Convert e definitions:
        # from q = (1-e)/(1+e) to q = sqrt(1-e**2)

        e_autolens = self._e_autolens(xp=xp)
        e_hk24 = 2 * xp.sqrt(e_autolens) / (1 + e_autolens)

        # Define dimensionless length coords

        # The closed form is exact for every semi-major radius a > 0. Only the centre, where the
        # convergence diverges like ln(1 / a), is moved (see `CENTRE_FLOOR`); before
        # PyAutoGalaxy#837 each coordinate was clipped at 1e-6 r_s, which froze the convergence
        # within 1e-6 r_s of the centre and shifted it slightly on the profile's axes.

        x1, x2 = _floor_centre(
            grid.array[:, 1] / self.scale_radius,
            grid.array[:, 0] / self.scale_radius,
            xp=xp,
        )

        # Calculate convergence from nfw_HK24.py
        a = nfw_hk24_util.semi_major_axis_from(x1, x2, e_hk24, xp=xp)

        return nfw_hk24_util.kappa_from(k_s=self.kappa_s, a=a, xp=xp)


class NFWSph(NFW, fixed={"ell_comps": (0.0, 0.0)}):
    r"""
    Spherical Navarro-Frenk-White (NFW) dark matter halo profile.

    A special case of :class:`NFW` with no ellipticity (:math:`q = 1`).  The convergence
    is the standard NFW convergence evaluated on a circular radial grid:

    .. math::

        \kappa_{\rm NFW}(r) = 2 \kappa_s \, g(r/r_s)

    and the analytic deflection angle at projected radius :math:`r` is:

    .. math::

        \alpha(r) = \frac{4 \kappa_s r_s}{r/r_s}\,h(r/r_s)

    where :math:`h(x) = \ln(x/2) + f(x)` and :math:`f(x)` is the standard NFW
    auxiliary function.  The lensing potential is also available analytically.

    References
    ----------
    - Navarro, Frenk & White 1996, ApJ, 462, 563
    - Navarro, Frenk & White 1997, ApJ, 490, 493
    - Wright & Brainerd 2000, ApJ, 534, 34
    """

    def deflections_yx_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        return self.deflections_2d_via_analytic_from(grid=grid, xp=xp, **kwargs)

    @aa.decorators.to_vector_yx
    @aa.decorators.transform
    def deflections_2d_via_analytic_from(
        self, grid: aa.type.Grid2DLike, xp=np, **kwargs
    ):
        """
        Calculate the deflection angles at a given set of arc-second gridded coordinates.

        The radial deflection is :math:`\\alpha(r) = 4 \\kappa_s r_s h(x) / x` with :math:`x = r / r_s`,
        evaluated by ``nfw_h_over_x_from`` without cancellation down to the centre, where it goes
        continuously to 0 (like :math:`x \\ln(2/x)`) and is exactly 0 at :math:`r = 0`. The value and
        its JAX gradient are finite at the centre.

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the deflection angles are computed on.
        """
        radius, radius_safe = self._safe_radial_grid_from(grid=grid, xp=xp)

        deflection_grid = (
            4.0
            * self.kappa_s
            * self.scale_radius
            * nfw_h_over_x_from(radius / self.scale_radius, xp=xp)
        )

        return self._cartesian_grid_via_radial_safe_from(
            grid=grid, radius=deflection_grid, radius_safe=radius_safe, xp=xp
        )

    def deflection_func_sph(self, grid_radius, xp=np):
        # `coord_func_h` is real for a real radius and evaluated without cancellation at small
        # radii (`nfw_h_over_x_from`).
        return self.coord_func_h(grid_radius=grid_radius, xp=xp)

    @aa.over_sample
    @aa.decorators.to_array
    @aa.decorators.transform
    def potential_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        Calculate the potential at a given set of arc-second gridded coordinates.

        The potential is :math:`\\psi(r) = 2 \\kappa_s r_s^2 g(x)` with :math:`x = r / r_s`
        (``potential_func_sph``). It is finite everywhere, exactly 0 at the centre, and its JAX
        gradient is finite there.

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the deflection angles are computed on.

        """
        radius, _ = self._safe_radial_grid_from(grid=grid, xp=xp)

        return (
            2.0
            * self.scale_radius**2
            * self.kappa_s
            * self.potential_func_sph(radius / self.scale_radius, xp=xp)
        )

    @staticmethod
    def potential_func_sph(eta, xp=np):
        """
        The dimensionless spherical NFW potential g(x), with psi(r) = 2 kappa_s r_s^2 g(r / r_s),
        obtained by integrating the deflection field radially:

            g(x) = ln^2(x / 2) - arctanh^2(sqrt(1 - x^2))      (x < 1)
            g(x) = ln^2(x / 2) + arctan^2(sqrt(x^2 - 1))       (x > 1)

        with g(1) = ln^2(2). For x < 1 both squares diverge as x -> 0 (inf - inf at x = 0), so the
        difference is factorised with arctanh(s) = ln((1 + s) / x), s = sqrt(1 - x^2):

            g(x) = ln((1 + s) / 2) * ln(x^2 / (2 (1 + s))),

        where ln((1 + s) / 2) = log1p(-x^2 / (2 (1 + s))) has no cancellation. g goes to 0 like
        (x^2 / 2) ln(x) and is exactly 0 at x = 0 (PyAutoGalaxy#774). Each branch is evaluated on a
        safe input and then selected (a double-``where``), so the JAX gradient is finite at x = 0
        and at x = 1.

        Parameters
        ----------
        eta
            The radial distance in units of the scale radius, x = r / r_s.
        """
        eta = eta.array if hasattr(eta, "array") else eta

        below = (eta > 0.0) & (eta < 1.0)
        above = eta > 1.0

        x_below = xp.where(below, eta, 0.5)
        s = xp.sqrt(1.0 - x_below**2)
        g_below = xp.log1p(-(x_below**2) / (2.0 * (1.0 + s))) * xp.log(
            x_below**2 / (2.0 * (1.0 + s))
        )

        x_above = xp.where(above, eta, 2.0)
        g_above = xp.log(x_above / 2.0) ** 2 + xp.arctan(xp.sqrt(x_above**2 - 1.0)) ** 2

        g_at_one = xp.where(eta == 0.0, 0.0, np.log(2.0) ** 2)

        return xp.where(below, g_below, xp.where(above, g_above, g_at_one))
