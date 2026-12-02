import functools

import numpy as np
from typing import Tuple

import autoarray as aa

from autogalaxy.profiles.mass.abstract.abstract import MassProfile


def _pfaff_coefficient_ratio(n, half_t):
    """
    The ratio :math:`c_n = b_{n+1} / b_n = (n + t/2) / (n + 2 - t/2)` of successive coefficients of
    :math:`{}_2F_1(1, t/2; 2 - t/2; v)`, and its derivative with respect to :math:`t / 2`,
    :math:`2 (n + 1) / (n + 2 - t/2)^2`.
    """
    denominator = n + 2.0 - half_t
    return (n + half_t) / denominator, 2.0 * (n + 1.0) / denominator**2


def _pfaff_series_numpy(v, half_t, n_terms):
    """
    The first ``n_terms`` terms of :math:`\\sum_n b_n v^n`, summed forward from :math:`b_0 = 1`.
    """
    v = np.asarray(v)
    term = np.ones_like(v)
    total = np.ones_like(v)

    for n in range(n_terms - 1):
        ratio, _ = _pfaff_coefficient_ratio(n, half_t)
        term *= v
        term *= ratio
        total += term

    return total


@functools.lru_cache(maxsize=None)
def _pfaff_series_jax():
    """
    Returns the JAX form of `_pfaff_series_numpy`, a rolled `jax.lax.fori_loop` over the static term
    count, with a `jax.custom_jvp` rule.

    Without the rule, reverse-mode differentiation through the loop stores every iterate and replays
    the loop backwards, which made gradients about 3x slower (150 vs 50 ms for 1e4 points on one
    CPU core). The rule instead sums the derivatives with respect to ``v`` and ``t / 2`` alongside
    the series in one forward loop
    (:math:`\\partial_v (b_{n+1} v^{n+1}) = c_n (b_n v^n + v\\, \\partial_v (b_n v^n))` and
    :math:`\\partial_{t/2} (b_{n+1} v^{n+1}) = c_n v\\, \\partial_{t/2} (b_n v^n) + c_n' v\\, b_n v^n`).
    The series is holomorphic in ``v``, so its JVP is ``dS/dv * dv`` for complex tangents.
    """
    import jax

    def body(with_derivatives):
        def step(n, carry):
            half_t, v, term, total = carry[:4]
            ratio, ratio_derivative = _pfaff_coefficient_ratio(n, half_t)
            new_term = ratio * v * term
            carry_out = (half_t, v, new_term, total + new_term)
            if with_derivatives:
                term_v, total_v, term_t, total_t = carry[4:]
                new_term_v = ratio * (term + v * term_v)
                new_term_t = ratio * v * term_t + ratio_derivative * v * term
                carry_out += (
                    new_term_v,
                    total_v + new_term_v,
                    new_term_t,
                    total_t + new_term_t,
                )
            return carry_out

        return step

    @functools.partial(jax.custom_jvp, nondiff_argnums=(2,))
    def series(v, half_t, n_terms):
        one = jax.numpy.ones_like(v)
        carry = jax.lax.fori_loop(0, n_terms - 1, body(False), (half_t, v, one, one))
        return carry[3]

    @series.defjvp
    def series_jvp(n_terms, primals, tangents):
        v, half_t = primals
        dv, dhalf_t = tangents
        one = jax.numpy.ones_like(v)
        zero = jax.numpy.zeros_like(v)
        carry = jax.lax.fori_loop(
            0,
            n_terms - 1,
            body(True),
            (half_t, v, one, one, zero, zero, zero, zero),
        )
        total, total_v, total_t = carry[3], carry[5], carry[7]
        return total, total_v * dv + total_t * dhalf_t

    return series


class PowerLawBroken(MassProfile):
    r"""Broken elliptical power-law mass profile with inner and outer slopes.

    The convergence has a power-law form with different slopes inside and
    outside a break radius :math:`\theta_{\rm b}`, matched to be continuous
    at the break:

    .. math::

        \kappa(R) = \begin{cases}
            \kappa_{\rm b}
            \left(\dfrac{\theta_{\rm b}}{R}\right)^{\gamma_{\rm in}}
            & R \leq \theta_{\rm b} \\[6pt]
            \kappa_{\rm b}
            \left(\dfrac{\theta_{\rm b}}{R}\right)^{\gamma_{\rm out}}
            & R > \theta_{\rm b}
        \end{cases}

    where :math:`\gamma_{\rm in}` and :math:`\gamma_{\rm out}` are the inner and
    outer logarithmic slopes, :math:`\theta_{\rm b}` is the break radius, and
    :math:`\kappa_{\rm b}` is the convergence at the break radius (set by the
    normalisation condition on the Einstein radius).

    Parameters
    ----------
    centre : (float, float)
        (y, x) arc-second coordinates of the profile centre.
    ell_comps : (float, float)
        Ellipticity components (e1, e2) of the elliptical coordinate system.
    einstein_radius : float
        Einstein radius in arcseconds.
    inner_slope : float
        Logarithmic density slope :math:`\gamma_{\rm in}` inside the break radius.
    outer_slope : float
        Logarithmic density slope :math:`\gamma_{\rm out}` outside the break radius.
    break_radius : float
        Break radius :math:`\theta_{\rm b}` in arcseconds separating the two power-law regimes.

    References
    ----------
    Du, Metcalf & Barkana (2020), MNRAS, 495, 4209.
    """

    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        ell_comps: Tuple[float, float] = (0.0, 0.0),
        einstein_radius: float = 1.0,
        inner_slope: float = 1.5,
        outer_slope: float = 2.5,
        break_radius: float = 0.01,
    ):
        """
        Ell, homoeoidal mass model with an inner_slope
        and outer_slope, continuous in density across break_radius.
        Position angle is defined to be zero on x-axis and
        +ve angle rotates the lens anticlockwise

        The grid variable is a tuple of (theta_1, theta_2), where
        each theta_1, theta_2 is itself a 2D array of the x and y
        coordinates respectively.

        Parameters
        ----------
        centre
            The (y,x) arc-second coordinates of the profile centre.
        ell_comps
            The first and second ellipticity components of the elliptical coordinate system.
        einstein_radius
            The arc-second Einstein radius.
        inner_slope
            The logarithmic density slope of the profile inside the break radius.
        outer_slope
            The logarithmic density slope of the profile outside the break radius.
        break_radius
            The arc-second radius at which the slope changes from the inner to the outer slope.
        """

        super().__init__(centre=centre, ell_comps=ell_comps)

        self.einstein_radius = einstein_radius
        self.break_radius = break_radius
        self.inner_slope = inner_slope
        self.outer_slope = outer_slope

        # Parameter defined in the notes (slopes only, so plain arithmetic that also takes JAX tracers)
        self.dt = (2 - self.inner_slope) / (2 - self.outer_slope)

    def _xp_from_parameters(self):
        """
        numpy, unless any parameter is a JAX array/tracer (model-fitting under ``jax.jit``), for the
        attributes below that are read without an ``xp`` argument.
        """
        try:
            from jax import Array
            from jax.core import Tracer
        except Exception:
            return np

        values = (
            *self.ell_comps,
            self.einstein_radius,
            self.break_radius,
            self.inner_slope,
            self.outer_slope,
        )

        if any(isinstance(value, (Array, Tracer)) for value in values):
            import jax.numpy as jnp

            return jnp
        return np

    def einstein_radius_elliptical_from(self, xp=np):
        """
        The elliptical Einstein radius, :math:`\\sqrt{q}\\, \\theta_{\\rm E}`.

        It depends on the axis ratio and hence on ``ell_comps``, so it is computed where it is used, with
        ``xp``, rather than with NumPy in ``__init__``: that way ``ell_comps`` can be traced under
        ``jax.jit`` (the axis ratio nudges traced ``ell_comps`` off (0, 0), so its gradient is finite
        there, `convert._nudge_off_origin`).
        """
        return xp.sqrt(self.axis_ratio(xp)) * self.einstein_radius

    def nu_from(self, xp=np):
        """
        The ratio of the break radius to the elliptical Einstein radius, :math:`\\nu` in the notes.
        """
        return self.break_radius / self.einstein_radius_elliptical_from(xp=xp)

    def kB_from(self, xp=np):
        """
        The convergence at the break radius, :math:`\\kappa_{\\rm B}`, from the normalisation (eq. 5).

        Under JAX both cases are evaluated and selected with ``where`` (each is finite for any
        :math:`\\nu > 0`), so ``nu`` may be traced; NumPy keeps the branch.
        """
        nu = self.nu_from(xp=xp)

        kB_inner = (2 - self.inner_slope) / (
            (2 * nu**2) * (1 + self.dt * (nu ** (self.outer_slope - 2) - 1))
        )

        if xp is np:
            if nu < 1:
                return kB_inner
            return (2 - self.inner_slope) / (2 * nu**2)

        return xp.where(nu < 1, kB_inner, (2 - self.inner_slope) / (2 * nu**2))

    @property
    def einstein_radius_elliptical(self):
        return self.einstein_radius_elliptical_from(xp=self._xp_from_parameters())

    @property
    def nu(self):
        return self.nu_from(xp=self._xp_from_parameters())

    @property
    def kB(self):
        return self.kB_from(xp=self._xp_from_parameters())

    def _convergence(self, radii, xp=np):
        """
        Returns the dimensionless density kappa=Sigma/Sigma_c (eq. 1) as a function of the
        (elliptical or circular) radial coordinate `radii`.

        Shared by `convergence_2d_from` (which passes the elliptical radius) and the
        `convergence_func` hook (which passes the radial coordinate directly). `radii` is a
        plain array/scalar (callers unwrap `aa.ArrayIrregular` to `.array` first), so the
        boolean masks `(radii <= break_radius)` return raw numpy bool arrays.
        """

        kB = self.kB_from(xp=xp)

        # Inside break radius
        kappa_inner = kB * (self.break_radius / radii) ** self.inner_slope

        # Outside break radius
        kappa_outer = kB * (self.break_radius / radii) ** self.outer_slope

        return xp.where(radii <= self.break_radius, kappa_inner, kappa_outer)

    def convergence_func(self, grid_radius, xp=np):
        # Unwrap `aa.ArrayIrregular` -> plain array so `_convergence` returns a plain array
        # (matching e.g. `Isothermal.convergence_func`). `mass_integral` -> scipy.quad cannot
        # consume an `aa.ArrayIrregular` return.
        radii = grid_radius.array if hasattr(grid_radius, "array") else grid_radius
        return self._convergence(radii, xp=xp)

    @aa.over_sample
    @aa.decorators.to_array
    @aa.decorators.transform
    def convergence_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        Returns the dimensionless density kappa=Sigma/Sigma_c (eq. 1)
        """

        # Ell radius
        radius = xp.hypot(grid.array[:, 1] * self.axis_ratio(xp), grid.array[:, 0])

        return self._convergence(radius, xp=xp)

    def potential_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        The lensing potential is not available for the broken power law.

        It would be computed by decomposing the projected convergence into Gaussians via
        `potential_2d_via_mge_from` (`three_D=False`), but that decomposition integrates the
        convergence along a *complex* contour and therefore requires an analytic convergence
        profile. The broken power law's convergence is piecewise — a slope discontinuity at
        `break_radius` — so it is non-analytic and the MGE potential is numerically invalid
        (wrong by many orders of magnitude). A correct potential would integrate this
        profile's own analytic deflection field (eq. 18-19) along radial lines, which is not
        yet implemented.

        `convergence_2d_from`, `deflections_yx_2d_from`, and `convergence_func` (and hence the
        Einstein-radius / enclosed-mass integrals) are all available and correct.
        """
        raise NotImplementedError(
            "PowerLawBroken.potential_2d_from is not implemented: the MGE potential "
            "decomposition requires an analytic convergence profile, but the broken power "
            "law's convergence is piecewise (a kink at break_radius). Use deflections / "
            "convergence instead, or integrate the analytic deflections for the potential."
        )

    @aa.decorators.to_vector_yx
    @aa.decorators.transform(rotate_back=True)
    def deflections_yx_2d_from(self, grid, xp=np, max_terms=200, **kwargs):
        """
        Returns the complex deflection angle from eq. 18 and 19

        Each branch is evaluated only where it is used, on a safe input elsewhere, and the result
        selected with ``where`` (a double-`where`, PyAutoGalaxy#769):

        - eq. 19 (outside the break radius) contains the series in ``break_radius / z``, which
          overflows to inf for ``|z| << break_radius`` (it gave NaN for every r <~ 1e-5" when it was
          multiplied by a zero mask), so inside the break radius it is evaluated at the safe point
          ``z = 2 i break_radius`` instead;
        - eq. 18 (inside the break radius) divides by ``z``, so at the exact centre it is evaluated at
          ``z = 1`` instead. Inside the break radius the deflection scales as ``R ** (1 - inner_slope)``:
          it goes to 0 at the centre for an inner slope below 1, and otherwise tends to a
          direction-dependent limit or diverges. By convention it is 0 at exactly the centre (the
          symmetric average of that limit), with a finite JAX gradient.
        """

        axis_ratio = self.axis_ratio(xp)
        kB = self.kB_from(xp=xp)

        y = grid.array[:, 0]
        x = grid.array[:, 1]

        # Rotate coordinates
        z = x + 1j * y

        # Ell radius, on a safe input at the centre (where `hypot` has a NaN JAX gradient)
        R_squared = (x * axis_ratio) ** 2 + y**2
        is_centre = R_squared == 0.0
        R = xp.sqrt(xp.where(is_centre, 1.0, R_squared))

        is_outer = R_squared > self.break_radius**2

        # theta < break radius (eq. 18), on a safe z at the centre (z = 1, where R = q)
        z_inner = xp.where(is_centre, 1.0 + 0j, z)
        R_inner = xp.where(is_centre, axis_ratio, R)

        F1 = self.hyp2f1_series(
            self.inner_slope, axis_ratio, R_inner, z_inner, max_terms=max_terms, xp=xp
        )

        inner_part = (
            self._deflection_factors_from(z_inner, axis_ratio, kB)
            * F1
            * (self.break_radius / R_inner) ** (self.inner_slope - 2)
        )

        # theta > break radius (eq. 19), on a safe z inside the break radius
        z_outer = xp.where(is_outer, z, 2j * self.break_radius)
        R_outer = xp.where(is_outer, R, 2.0 * self.break_radius)

        # Hypergeometric functions
        # (in order of appearance in eq. 18 and 19)
        # These can also be computed with scipy.special.hyp2f1(), it's
        # much slower can be a useful test
        F2 = self.hyp2f1_series(
            self.inner_slope,
            axis_ratio,
            self.break_radius,
            z_outer,
            max_terms=max_terms,
            xp=xp,
        )
        F3 = self.hyp2f1_series(
            self.outer_slope, axis_ratio, R_outer, z_outer, max_terms=max_terms, xp=xp
        )
        F4 = self.hyp2f1_series(
            self.outer_slope,
            axis_ratio,
            self.break_radius,
            z_outer,
            max_terms=max_terms,
            xp=xp,
        )

        outer_part = self._deflection_factors_from(z_outer, axis_ratio, kB) * (
            F2
            + self.dt
            * (((self.break_radius / R_outer) ** (self.outer_slope - 2)) * F3 - F4)
        )

        # Combine and take the conjugate
        deflections = xp.where(is_outer, outer_part, inner_part)
        deflections = xp.where(is_centre, 0.0 + 0j, deflections).conjugate()

        return xp.vstack((xp.imag(deflections), xp.real(deflections))).T

    def _deflection_factors_from(self, z, axis_ratio, kB):
        """
        The factor common to eq. 18 and 19.
        """
        return (
            2 * kB * (self.break_radius**2) / (axis_ratio * z * (2 - self.inner_slope))
        )

    @staticmethod
    def hyp2f1_series(t, q, r, z, max_terms=200, xp=np):
        r"""
        Returns the hypergeometric function of eq. 26, :math:`F = {}_2F_1(1, 2 - t; 2 - t/2; u)`, for
        a radius ``r``, slope ``t``, axis ratio ``q`` and coordinates ``z``, where (eq. 25)

        .. math::

            u = \tfrac{1}{2} \left(1 - \sqrt{1 - \frac{1 - q^2}{q^2} \left(\frac{r}{z}\right)^2}\right).

        The Taylor series in :math:`u` itself converges only for :math:`|u| < 1` and slowly near it.
        On the minor axis :math:`u = (1 - 1/q) / 2`, so :math:`|u| > 1` once :math:`q < 1/3`
        (:math:`|e| > 0.5`), where that series diverges; truncated at 20 terms it was wrong by 2e-7
        at :math:`|e| = 0.4` and changed sign at :math:`|e| = 0.6` (PyAutoGalaxy#821).

        It is instead evaluated through the Pfaff transformation (Abramowitz & Stegun 15.3.4;
        DLMF 15.8.1),

        .. math::

            {}_2F_1(1, 2 - t; 2 - t/2; u) = \frac{1}{1 - u}\,
            {}_2F_1\left(1, \tfrac{t}{2}; 2 - \tfrac{t}{2}; v\right), \qquad v = \frac{u}{u - 1},

        whose series :math:`\sum_n b_n v^n`, with :math:`b_0 = 1` and
        :math:`b_{n+1} / b_n = (n + t/2) / (n + 2 - t/2)`, converges wherever :math:`|v| < 1`, i.e.
        :math:`\mathrm{Re}\,u < 1/2`. The principal square root has a non-negative real part, so
        :math:`\mathrm{Re}\,u \le 1/2` always, and this is the principal branch of
        :math:`{}_2F_1` (the same function as the :math:`u` series where that converges). Over the
        ellipse the largest :math:`|v|` is :math:`(1 - q) / (1 + q) = |e|`, on the minor axis, for
        both :math:`r = R` (F1, F3) and :math:`r = \theta_{\rm b} < R` (F2, F4), so the truncation
        error of :math:`N` terms falls as :math:`|e|^N` (times :math:`N^{t - 2}`, from
        :math:`b_n`). It is largest just outside the break radius on the minor axis, where
        :math:`F_3 - F_4` in eq. 19 cancels. With the default ``max_terms=200`` the deflections
        were measured (against a Keeton 2001 integral of the convergence, for slopes up to 2.9)
        to be accurate to about 6e-14 relative for :math:`|e| \le 0.818` (:math:`q \ge 0.1`);
        beyond that the series still converges but is truncated less accurately: 7e-12 at
        :math:`|e| = 0.85`, 3e-9 at 0.875 and 1e-6 at 0.9 (``max_terms=300`` gives 4e-11 at 0.9).

        The terms are summed forward, :math:`b_{n+1} v^{n+1} = c_n v\, b_n v^n` with
        :math:`c_n = b_{n+1} / b_n`, and under JAX as a rolled ``jax.lax.fori_loop`` over the static
        term count, so the traced program does not grow with ``max_terms``, with a ``custom_jvp``
        that sums the derivatives in the same loop (see `_pfaff_series_jax`).
        """

        # u from eq. 25, and the Pfaff variable v = u / (u - 1), |v| < 1 for Re u < 1/2
        q_ = (1 - q**2) / (q**2)
        u = 0.5 * (1 - xp.sqrt(1 - q_ * (r / z) ** 2))
        v = u / (u - 1)

        if xp is np:
            total = _pfaff_series_numpy(v, 0.5 * t, max_terms)
        else:
            total = _pfaff_series_jax()(
                v, xp.asarray(0.5 * t, dtype=v.real.dtype), max_terms
            )

        return total / (1 - u)


class PowerLawBrokenSph(PowerLawBroken, fixed={"ell_comps": (0.0, 0.0)}):
    r"""Broken spherical power-law mass profile with inner and outer slopes.

    The spherical limit of :class:`PowerLawBroken`.  The convergence is:

    .. math::

        \kappa(r) = \begin{cases}
            \kappa_{\rm b}
            \left(\dfrac{\theta_{\rm b}}{r}\right)^{\gamma_{\rm in}}
            & r \leq \theta_{\rm b} \\[6pt]
            \kappa_{\rm b}
            \left(\dfrac{\theta_{\rm b}}{r}\right)^{\gamma_{\rm out}}
            & r > \theta_{\rm b}
        \end{cases}

    where :math:`r` is the circular projected radius, :math:`\theta_{\rm b}` is
    the break radius, and :math:`\kappa_{\rm b}` is the convergence at the
    break radius.

    Parameters
    ----------
    centre : (float, float)
        (y, x) arc-second coordinates of the profile centre.
    einstein_radius : float
        Einstein radius in arcseconds.
    inner_slope : float
        Logarithmic density slope :math:`\gamma_{\rm in}` inside the break radius.
    outer_slope : float
        Logarithmic density slope :math:`\gamma_{\rm out}` outside the break radius.
    break_radius : float
        Break radius :math:`\theta_{\rm b}` in arcseconds separating the two power-law regimes.

    References
    ----------
    Du, Metcalf & Barkana (2020), MNRAS, 495, 4209.
    """
