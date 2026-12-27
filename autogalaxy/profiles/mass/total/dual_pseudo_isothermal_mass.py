import warnings
from typing import Optional, Tuple

import numpy as np

import autoarray as aa
from autogalaxy import convert
from autogalaxy.cosmology.model import (
    FlatLambdaCDM,
    LensingCosmology,
    default_cosmology,
)
from autogalaxy.profiles.mass.abstract.abstract import MassProfile
from autogalaxy.profiles.mass.abstract.backend import xp_from


def _b0_from_lenstool_sigma(
    sigma: float,
    redshift_object: float,
    redshift_source: float,
    cosmology: Optional[LensingCosmology] = None,
) -> float:
    """
    Convert Lenstool's fiducial velocity dispersion ``v_disp`` (sigma_LT, in km/s) to the
    dPIE lens strength ``b0`` in arcseconds.

    Lenstool stores ``b0 = 6 * pia_c2 * sigma_LT^2`` with ``pia_c2 = 648000 / c^2``
    (``constant.h``; c in km/s) and applies the distance ratio D_LS / D_S separately when
    computing deflections (``e_grad.c``). PyAutoGalaxy's ``b0`` is fully normalized, so the
    ratio is folded in here:

        b0 [arcsec] = 6 * 648000 * (sigma_LT / c)^2 * (D_LS / D_S)

    This is identical to ``4 * pi * (sigma_0 / c)^2 * D_LS / D_S`` (in radians) for the
    central velocity dispersion ``sigma_0 = sqrt(3/2) * sigma_LT`` — a Lenstool parameter
    convention (an E07-style b0 coefficient paired with the K93/L05 deflection amplitude),
    as quoted by Bergamini et al. (2019); see the :class:`dPIEMass` docstring.
    """
    c_km_s = 299792.458

    cosmology = cosmology or default_cosmology()

    xp = xp_from(redshift_object, redshift_source, cosmology)

    d_s = cosmology.angular_diameter_distance_to_earth_in_kpc_from(
        redshift=redshift_source, xp=xp
    )
    d_ls = cosmology.angular_diameter_distance_between_redshifts_in_kpc_from(
        redshift_0=redshift_object, redshift_1=redshift_source, xp=xp
    )

    return 6.0 * 648000.0 * (sigma / c_km_s) ** 2 * (d_ls / d_s)


def _cosmology_from_H0_Om0(
    H0: Optional[float], Om0: Optional[float], cosmology: Optional[LensingCosmology]
) -> Optional[LensingCosmology]:
    """
    The cosmology of a dPIE which is given the deprecated `H0` and `Om0`: the one they always gave, without massive
    neutrinos. If neither is given it is the `cosmology`.
    """
    if H0 is None and Om0 is None:
        return cosmology

    if cosmology is not None:
        raise ValueError(
            "A dPIE mass profile is given both a `cosmology` and the deprecated `H0` or `Om0`. Input only the "
            "`cosmology`."
        )

    warnings.warn(
        "The `H0` and `Om0` of the dPIE mass profiles are deprecated and will be removed. Remove them to use the "
        "cosmology of the `Tracer`, or input `cosmology=FlatLambdaCDM(H0=..., Om0=...)`.",
        FutureWarning,
        stacklevel=3,
    )

    return FlatLambdaCDM(
        H0=67.66 if H0 is None else H0,
        Om0=0.30966 if Om0 is None else Om0,
        m_nu=0.0,
    )


def _xp_from(*values):
    """
    numpy, unless any input is a JAX array/tracer — constructor arguments carry no
    ``xp`` threading, so when a free parameter arrives traced (model-fitting under
    ``jax.jit``) the backend must be inferred from the values themselves.
    """
    try:
        from jax import Array
        from jax.core import Tracer
    except Exception:
        return np

    if any(isinstance(value, (Array, Tracer)) for value in values):
        import jax.numpy as jnp

        return jnp

    return np


# Within this profile family, PIEMass, dPIEMassB0, and dPIEMassB0Sph are directly ported from Lenstool's C code, and have been thoroughly annotated and adapted for PyAutoLens.
# dPIEMass and dPIEMassSph (the default profiles) expose the same physics in Lenstool's native parameterization.
# The dPIEPotential and dPIEPotentialSph profiles are modified from the original `dPIEPotential` and `dPIEPotentialSph`, which were implemented to PyAutoLens by Jackson O'Donnell.


# e^2 = 1 - q^2 below which arctan(e w) / e and arctanh(e w) / e are evaluated from their Taylor
# series in e^2 w^2. Every w they are called with has |w| <= 1 / q, so e^2 w^2 < 1.1e-4 there and the
# series, truncated after the w^7 term, has a relative error below (e^2 w^2)^4 / 9 ~ 2e-17.
_PIE_SERIES_E2_MAX = 1.0e-4


def _arctan_e_over_e(w, e, e2, small, xp=np):
    """
    ``arctan(e w) / e``, regular at ``e = 0`` (where it is ``w``): the series
    ``w (1 - u / 3 + u^2 / 5 - u^3 / 7)``, ``u = e^2 w^2``, where ``small`` (``e^2`` below
    ``_PIE_SERIES_E2_MAX``), the closed form elsewhere. ``e`` is a safe non-zero value where
    ``small``, so the unselected branch, and its JAX derivative, stay finite.
    """
    u = -e2 * w * w
    series = w * (1.0 + u * (1.0 / 3.0 + u * (1.0 / 5.0 + u / 7.0)))
    return xp.where(small, series, xp.arctan(xp.where(small, 0.0, e * w)) / e)


def _arctanh_e_over_e(w, e, e2, small, xp=np):
    """``arctanh(e w) / e``, regular at ``e = 0``; see ``_arctan_e_over_e``."""
    u = e2 * w * w
    series = w * (1.0 + u * (1.0 / 3.0 + u * (1.0 / 5.0 + u / 7.0)))
    return xp.where(small, series, xp.arctanh(xp.where(small, 0.0, e * w)) / e)


def _pie_psi(x, y, q2, s, xp=np):
    """
    ``psi = sqrt(q^2 (s^2 + x^2) + y^2)``: the plain form wherever the sum does not underflow (so
    values are unchanged there), a form scaled by ``max(|x|, |y|, s)`` below ~1e-145, where a zero
    core (``s = 0``) would otherwise give ``psi = 0`` and a 0/0 for radii below ~1e-154.
    """
    psi2 = q2 * (s * s + x * x) + y * y
    plain = psi2 > 1.0e-290
    m = xp.maximum(xp.maximum(xp.abs(x), xp.abs(y)), s)
    ms = xp.where(m > 0.0, m, 1.0)
    scaled = ms * xp.sqrt(q2 * ((s / ms) ** 2 + (x / ms) ** 2) + (y / ms) ** 2)
    return xp.where(plain, xp.sqrt(xp.where(plain, psi2, 1.0)), scaled)


def _pie_geometry(eps, xp=np):
    """
    The constants of the unit cored isothermal ellipsoid (``_ci05``) for the Kassiola & Kovner
    ellipticity ``eps``: ``q = (1 - eps) / (1 + eps)``, ``e^2 = 1 - q^2 = 4 eps / (1 + eps)^2``, a safe
    ``e`` (1 where the series is used), the series switch, and the amplitude
    ``A = 2 q / (1 + q) = 1 - eps``.
    """
    q = (1.0 - eps) / (1.0 + eps)
    e2 = 4.0 * eps / ((1.0 + eps) * (1.0 + eps))
    small = e2 < _PIE_SERIES_E2_MAX
    e = xp.sqrt(xp.where(small, 1.0, e2))
    return q, e2, e, small, 1.0 - eps


def _ci05(x, y, eps, rcore, xp=np):
    """
    Returns the first derivatives of the lens potential as complex number I'* = (∂ψ/∂x + i ∂ψ/∂y) / E0 for PIEMass at any positions (x,y),
    the integral of Kassiola & Kovner (1993) Eq. 2.3.8 (their Eq. 4.1.2). Note here b0 (or called E0) is out of the `_ci05`.

    This is the unit (b0 = 1) cored isothermal ellipsoid. Kassiola & Kovner's Eq. 4.1.2 writes it as
    ``-i (1 - eps^2) / (2 sqrt(eps)) log(znum / zden)``; that form has a removable 0/0 on the minor axis
    at ``(x, y) = (0, 2 rcore sqrt(eps))``, where ``znum`` and ``zden`` vanish together (NaN exactly there,
    and an error ~ 1e-16 rcore / delta at distance delta), and at the centre of a zero-core profile.
    It is evaluated here in the equivalent arctan / arctanh form of the softened isothermal ellipsoid
    (Keeton 2001, "A catalog of mass models for gravitational lensing", Sec. 3), which has neither:
    with ``q = (1 - eps) / (1 + eps)``, core ``s = rcore (1 + eps)``, ``e = sqrt(1 - q^2)`` and
    ``psi = sqrt(q^2 (s^2 + x^2) + y^2)``,

        ∂ψ/∂x = (1 - eps) arctan(e x / (psi + s)) / e,
        ∂ψ/∂y = (1 - eps) arctanh(e y / (psi + q^2 s)) / e.

    Every argument is a bounded ratio of positive quantities, so nothing cancels anywhere. Small ``e^2``
    uses the Taylor series of arctan(e w) / e (``_arctan_e_over_e``), so ``eps = 0`` is exact (the circular
    PIE, ``(sqrt(r^2 + rcore^2) - rcore) / r^2 * (x + i y)``) and the ``eps`` derivative is finite there
    (PyAutoGalaxy#777). With ``rcore = 0`` it is the library's ``Isothermal`` (unit Einstein radius), whose
    centre is 0: the centre is evaluated on a safe input and set to 0 afterwards (a double-``where``, so
    the JAX gradient is finite).

    Parameters
    ----------
    eps
        The ellipticity of the corresponding profiles.
    rcore
        The inner core radius.
    Returns
    -------
    complex
        The value of the I'* term.
    """
    q, e2, e, small, amplitude = _pie_geometry(eps, xp=xp)

    is_degenerate_centre = (x == 0.0) & (y == 0.0) & (rcore == 0.0)
    x = xp.where(is_degenerate_centre, 1.0, x)

    s = rcore * (1.0 + eps)
    psi = _pie_psi(x, y, q * q, s, xp=xp)

    alpha_x = amplitude * _arctan_e_over_e(x / (psi + s), e, e2, small, xp=xp)
    alpha_y = amplitude * _arctanh_e_over_e(y / (psi + q * q * s), e, e2, small, xp=xp)

    zres = alpha_x + 1j * alpha_y

    return xp.where(is_degenerate_centre, 0.0, zres)


def _ci05f(x, y, eps, rcore, rcut, xp=np):
    """
    Returns the first derivatives of the lens potential as complex number I'* = (∂ψ/∂x + i ∂ψ/∂y) / (b0 * rs / (rs - ra)) for dPIEMass at any positions (x,y),
    which is the integral of Eq. 2.3.8 in  Kassiola & Kovner(1993).

    Note here (b0 * rs / (rs - ra)) is out of the `_ci05f`. The only difference of integral of Eq. 2.3.8 between dPIEMass and PIEMass is the \\kappa:
    \\kappa(r_{em})_{dPIEMass} = rs / (rs - ra) * (\\kappa_{PIEMass,ra} - \\kappa_{PIEMass,rs}), so

        I'*_{dPIEMass} = I'*_{PIEMass}(rcore) - I'*_{PIEMass}(rcut)

    with ``I'*_{PIEMass}`` the unit cored isothermal ellipsoid of ``_ci05``. Lenstool (``ci05f``) and this
    function before PyAutoGalaxy#819 took this as the logarithm of the ratio of the two Eq. 4.1.2
    arguments; that form is 0/0 on the minor axis at ``(0, 2 c sqrt(eps))`` for c = rcore and for c = rcut
    (NaN there, and wrong next to it) and NaN at the centre of a zero-core profile.

    Here the two arctan / arctanh pieces of ``_ci05`` are subtracted through the identities

        arctan(a) - arctan(b) = arctan((a - b) / (1 + a b)),     (a b >= 0 here)
        arctanh(a) - arctanh(b) = arctanh((a - b) / (1 - a b)),

    with ``a - b`` formed without cancellation (``psi_rcut - psi_rcore = q^2 (s_rcut^2 - s_rcore^2) /
    (psi_rcore + psi_rcut)``), so the difference keeps full relative precision far outside ``rcut``, where
    each piece tends to the same constant and their plain difference would lose ``log10(r / rcut)``
    digits. ``eps = 0`` is exact (the circular dPIE) and the zero-core centre is 0, as in ``_ci05``.

    Parameters
    ----------
    eps
        The ellipticity of the corresponding profiles.
    rcore
        The inner core radius.
    rcut
        The outer cut radius.
    Returns
    -------
    complex
        The value of the I'* term.
    """
    q, e2, e, small, amplitude = _pie_geometry(eps, xp=xp)
    q2 = q * q

    # Only the zero-core piece is singular at the centre (rcore < rcut, or rcut > 0 if swapped).
    is_degenerate_centre = (x == 0.0) & (y == 0.0) & (rcore * rcut == 0.0)
    x = xp.where(is_degenerate_centre, 1.0, x)

    s_a = rcore * (1.0 + eps)
    s_b = rcut * (1.0 + eps)
    ds = (rcut - rcore) * (1.0 + eps)  # s_b - s_a

    psi_a = _pie_psi(x, y, q2, s_a, xp=xp)
    psi_b = _pie_psi(x, y, q2, s_b, xp=xp)
    dpsi = q2 * ds * (s_a + s_b) / (psi_a + psi_b)  # psi_b - psi_a

    den_xa = psi_a + s_a
    den_xb = psi_b + s_b
    den_ya = psi_a + q2 * s_a
    den_yb = psi_b + q2 * s_b

    # zx_c = x / (psi_c + s_c), zy_c = y / (psi_c + q^2 s_c); their differences, without cancellation.
    zx_a = x / den_xa
    zx_b = x / den_xb
    zy_a = y / den_ya
    zy_b = y / den_yb
    dzx = x * (dpsi + ds) / (den_xa * den_xb)
    dzy = y * (dpsi + q2 * ds) / (den_ya * den_yb)

    wx = dzx / (1.0 + e2 * zx_a * zx_b)
    wy = dzy / (1.0 - e2 * zy_a * zy_b)

    alpha_x = amplitude * _arctan_e_over_e(wx, e, e2, small, xp=xp)
    alpha_y = amplitude * _arctanh_e_over_e(wy, e, e2, small, xp=xp)

    zres = alpha_x + 1j * alpha_y

    return xp.where(is_degenerate_centre, 0.0, zres)


# The lowest ellipticity the elliptical potential (`_pi05`) is evaluated at; it divides by sqrt(eps).
# Lenstool clamps the ellipticity to this value at setup (set_lens.c); `dPIEMassB0.potential_2d_from`
# interpolates to the circular potential below it. The Hessian (`_mdci05`, `_mdci05f`) is exact
# through eps = 0 and needs no floor.
_HESSIAN_POTENTIAL_MIN_ELLIP = 1.0e-5


def _pie_hessian_unit(x, y, q2, s, xp=np):
    """
    The second derivatives ``(psi_xx, psi_yy, psi_xy) / A`` of the unit cored isothermal ellipsoid
    (``_ci05``, amplitude ``A = 1 - eps`` divided out), for ``q^2`` and core ``s = rcore (1 + eps)``.

    Differentiating the arctan / arctanh deflections of ``_ci05`` (Keeton 2001, Sec. 3), both
    arguments' ``1 + u^2`` and ``1 - v^2`` reduce to the same positive denominator, and ``e`` cancels:

        psi_xx = A (q^2 s^2 + y^2 + s psi) / (psi D),
        psi_yy = A (s^2 + x^2 + s psi) / (psi D),
        psi_xy = -A x y / (psi D),
        D = (1 + q^2) s^2 + 2 s psi + x^2 + y^2,

    with ``psi = sqrt(q^2 (s^2 + x^2) + y^2)``. Every term is a sum of non-negative quantities, so there
    is no cancellation anywhere (in particular none at the minor-axis points ``(0, 2 rcore sqrt(eps))``
    where Kassiola & Kovner's Eq. 4.1.4 is 0/0) and ``eps = 0`` is exact (the circular PIE). Lengths are
    scaled by ``max(|x|, |y|, s)`` so nothing underflows at tiny radii of a zero core.

    A zero core (``s = 0``, the singular isothermal ellipsoid) diverges like ``1 / r`` at its centre,
    where the convergence is infinite and the direction undefined: the exact centre returns
    ``psi_xx = psi_yy = inf`` (so ``(psi_xx + psi_yy) / 2`` is the profile's infinite convergence, and
    the magnification there is 0) and ``psi_xy = 0``. It is evaluated on a safe input and set
    afterwards (a double-``where``, so the JAX gradient elsewhere is finite).
    """
    is_degenerate_centre = (x == 0.0) & (y == 0.0) & (s == 0.0)
    x = xp.where(is_degenerate_centre, 1.0, x)

    m = xp.maximum(xp.maximum(xp.abs(x), xp.abs(y)), s)
    xn = x / m
    yn = y / m
    sn = s / m

    psi = xp.sqrt(q2 * (sn * sn + xn * xn) + yn * yn)
    s_psi = sn * psi
    inv = 1.0 / (m * psi * ((1.0 + q2) * sn * sn + 2.0 * s_psi + xn * xn + yn * yn))

    hxx = (q2 * sn * sn + yn * yn + s_psi) * inv
    hyy = (sn * sn + xn * xn + s_psi) * inv
    hxy = -xn * yn * inv

    hxx = xp.where(is_degenerate_centre, xp.inf, hxx)
    hyy = xp.where(is_degenerate_centre, xp.inf, hyy)
    hxy = xp.where(is_degenerate_centre, 0.0, hxy)

    return hxx, hyy, hxy


def _pie_hessian_unit_difference(x, y, q2, s_a, s_b, ds, xp=np):
    """
    ``_pie_hessian_unit(s_a) - _pie_hessian_unit(s_b)`` (``ds = s_a - s_b``), formed without the
    cancellation of the plain difference far outside both cores, where each piece is ``~ 1 / r`` but
    their difference is ``~ s / r^2`` (so the plain difference loses ``log10(r / s)`` digits).

    Writing each piece as ``N_c / P_c`` with ``P_c = psi_c D_c``, every difference is built from ``ds``
    and ``psi_a - psi_b = q^2 ds (s_a + s_b) / (psi_a + psi_b)``:

        N_a / P_a - N_b / P_b = (N_a - N_b) / P_a - N_b (P_a - P_b) / (P_a P_b).

    Only for ``max(|x|, |y|) > max(s_a, s_b)`` (``_mdci05f`` selects it there): lengths are scaled by
    ``max(|x|, |y|)``. Closer in, the two pieces differ at O(1) and their plain difference is accurate,
    whereas this form cancels near the centre of a small core.
    """
    m = xp.maximum(xp.abs(x), xp.abs(y))
    xn = x / m
    yn = y / m
    a = s_a / m
    b = s_b / m
    d = ds / m
    sigma = a + b
    r2 = xn * xn + yn * yn

    psi_a = xp.sqrt(q2 * (a * a + xn * xn) + yn * yn)
    psi_b = xp.sqrt(q2 * (b * b + xn * xn) + yn * yn)
    dpsi = q2 * d * sigma / (psi_a + psi_b)  # psi_a - psi_b
    d_s_psi = d * psi_a + b * dpsi  # s_a psi_a - s_b psi_b

    den_a = (1.0 + q2) * a * a + 2.0 * a * psi_a + r2
    den_b = (1.0 + q2) * b * b + 2.0 * b * psi_b + r2
    p_a = psi_a * den_a
    p_b = psi_b * den_b
    dp = dpsi * den_a + psi_b * ((1.0 + q2) * d * sigma + 2.0 * d_s_psi)  # p_a - p_b
    dinv = -dp / (p_a * p_b)  # 1 / p_a - 1 / p_b

    hxx = (
        (q2 * d * sigma + d_s_psi) / p_a + (q2 * b * b + yn * yn + b * psi_b) * dinv
    ) / m
    hyy = ((d * sigma + d_s_psi) / p_a + (b * b + xn * xn + b * psi_b) * dinv) / m
    hxy = -xn * yn * dinv / m

    return hxx, hyy, hxy


def _mdci05(x, y, eps, rcore, b0, xp=np):
    """
    Returns the second derivatives (Hessian matrix) of the lens potential of PIEMass at positions (x, y),
    ``(psi_xx, psi_xy, psi_yx, psi_yy)``, i.e. ``∂²ψ/∂x² = Re(∂I*/∂x)``, ``∂²ψ/∂y² = Im(∂I*/∂y)``,
    ``∂²ψ/∂x∂y = ∂²ψ/∂y∂x = Im(∂I*/∂x) = Re(∂I*/∂y)`` with ``I*`` of ``_ci05`` times ``b0``.

    Lenstool (and this function previously) evaluated Kassiola & Kovner (1993) Eq. 4.1.4,
    which divides by ``sqrt(eps)`` and is 0/0 on the minor axis at ``(0, 2 rcore sqrt(eps))`` (NaN there,
    wrong next to it). Here it is the closed-form derivative of the arctan / arctanh deflections of
    ``_ci05`` (``_pie_hessian_unit``), which has no cancellation and is exact through ``eps = 0``, so no
    ellipticity floor is applied.

    Parameters
    ----------
    eps
        The ellipticity of the corresponding profiles.
    rcore
        The inner core radius.
    b0
        The lens strength.
    """
    q = (1.0 - eps) / (1.0 + eps)
    amplitude = b0 * (1.0 - eps)

    hxx, hyy, hxy = _pie_hessian_unit(x, y, q * q, rcore * (1.0 + eps), xp=xp)

    return amplitude * hxx, amplitude * hxy, amplitude * hxy, amplitude * hyy


def _mdci05f(x, y, eps, rcore, rcut, xp=np):
    """
    The Hessian ``(psi_xx, psi_xy, psi_yx, psi_yy) / (b0 * rs / (rs - ra))`` of dPIEMass, the derivative
    of ``_ci05f``: ``_mdci05(rcore) - _mdci05(rcut)`` at ``b0 = 1``.

    Inside ``max(|x|, |y|) <= max(s_rcore, s_rcut)`` (``s_c = c (1 + eps)``) the two PIE pieces are
    subtracted directly; outside it, through ``_pie_hessian_unit_difference``, so the result keeps full
    relative precision far outside ``rcut``. The zero-core centre follows ``_pie_hessian_unit``
    (``psi_xx = psi_yy = inf``, ``psi_xy = 0``).
    """
    q = (1.0 - eps) / (1.0 + eps)
    q2 = q * q
    amplitude = 1.0 - eps

    s_a = rcore * (1.0 + eps)
    s_b = rcut * (1.0 + eps)
    ds = (rcore - rcut) * (1.0 + eps)  # s_a - s_b
    s_max = xp.maximum(s_a, s_b)

    outside = xp.maximum(xp.abs(x), xp.abs(y)) > s_max

    hxx_a, hyy_a, hxy_a = _pie_hessian_unit(x, y, q2, s_a, xp=xp)
    hxx_b, hyy_b, hxy_b = _pie_hessian_unit(x, y, q2, s_b, xp=xp)

    # The difference form is evaluated on a safe input inside (a double-`where`; it cancels, and can
    # divide by zero, near the centre of a zero core), so its JAX gradient never leaks a NaN.
    x_out = xp.where(outside, x, 1.0 + 2.0 * s_max)
    y_out = xp.where(outside, y, 0.0)
    dxx, dyy, dxy = _pie_hessian_unit_difference(x_out, y_out, q2, s_a, s_b, ds, xp=xp)

    hxx = amplitude * xp.where(outside, dxx, hxx_a - hxx_b)
    hyy = amplitude * xp.where(outside, dyy, hyy_a - hyy_b)
    hxy = amplitude * xp.where(outside, dxy, hxy_a - hxy_b)

    return hxx, hxy, hxy, hyy


def _complex_log1p(w, xp=np):
    """
    ``log(1 + w)`` for complex ``w`` without cancellation at small ``|w|``, from real ``log1p``
    and ``arctan2`` (NumPy's complex ``log1p`` drops the real part of a small argument).
    """
    u = w.real
    v = w.imag
    return 0.5 * xp.log1p(u * (2.0 + u) + v * v) + 1j * xp.arctan2(v, 1.0 + u)


def _complex_arctanh(t, xp=np):
    """
    The principal ``arctanh(t) = (log1p(t) - log1p(-t)) / 2`` for complex ``t``, accurate at small
    ``|t|`` (see ``_complex_log1p``).
    """
    return 0.5 * (_complex_log1p(t, xp=xp) - _complex_log1p(-t, xp=xp))


def _pi05(x, y, eps, rcore, xp=np):
    """
    Returns the lensing potential psi / b0 of the single-core PIEMass (Kassiola &
    Kovner 1993 I0.5c model) at positions (x, y), ported from Lenstool's ``pi05``
    (``e_pcpx.c``). Note b0 is outside ``_pi05``, mirroring ``_ci05``.

    The dPIE potential is the two-component difference (Lenstool ``e_pot.c`` case 81):
    psi = b0 * rs / (rs - ra) * (_pi05(rcore=ra) - _pi05(rcore=rs)).

    Parameters
    ----------
    eps
        The ellipticity of the corresponding profiles.
    rcore
        The core radius of the corresponding profiles.

    Notes
    -----
    Lenstool writes the two logarithms as ``a1 = ln(cosh^2(eta) / (b1 b2))`` and
    ``a2 = ln(b1 / b2)`` with ``b1, b2 = cosh(eta +- zeta)``. Both arguments tend to 1 near the
    centre (zeta -> 0), so they cancel and psi loses all its digits below r ~ 1e-9". They are
    evaluated here through the identities ``b1 b2 = cosh^2(eta) + sinh^2(zeta)`` and
    ``b1 / b2 = (1 + tanh(eta) tanh(zeta)) / (1 - tanh(eta) tanh(zeta))``, i.e.

        a1 = -log1p(sinh^2(zeta) / cosh^2(eta)),    a2 = 2 arctanh(tanh(eta) tanh(zeta)),

    with ``zeta = asinh(r_em / rcore) / 2``, which are the same principal-branch values without
    cancellation. psi goes to 0 like r^2 at the centre, where the direction ``(x, y) / z`` is
    undefined: the exact centre is evaluated on a safe input and set to its limit 0 afterwards
    (a double-``where``, so the JAX gradient is finite there too; PyAutoGalaxy#774).

    This expression divides by ``sqrt(eps)`` (through ``ci``), so it is 0/0 at ``eps = 0`` (unlike the
    deflections, ``_ci05`` / ``_ci05f``, which are exact there). It is called with
    ``eps >= _HESSIAN_POTENTIAL_MIN_ELLIP``; ``dPIEMassB0.potential_2d_from`` handles smaller ``eps``.

    A zero core (``rcore = 0``, the default ``ra`` of ``dPIEMassB0``) makes ``zeta`` infinite. There
    ``rcore a1 -> 0``, ``rcore sinh(2 zeta) -> r_em`` and ``a2 -> 2 eta``, so the potential is

        psi = 2 ci (x Im(eta) - y Re(eta)),

    that of the singular isothermal ellipsoid. The expression above is evaluated on a safe core and the
    limit selected afterwards (a double-``where``, as for the centre).
    """
    is_zero_core = rcore == 0.0
    rcore = xp.where(is_zero_core, 1.0, rcore)

    is_centre = (x == 0.0) & (y == 0.0)
    x = xp.where(is_centre, 1.0, x)
    y = xp.where(is_centre, 0.0, y)

    sqe = xp.sqrt(eps)
    ci = 0.5 * (1.0 - eps**2) / sqe
    cxro = (1.0 + eps) ** 2
    cyro = (1.0 - eps) ** 2
    rem2 = x**2 / cxro + y**2 / cyro
    e1 = 2.0 * sqe / (1.0 - eps)
    e2 = 2.0 * sqe / (1.0 + eps)
    z = xp.sqrt(x**2 + y**2)

    # eta = eta_re + i eta_im is complex and zeta is real; their hyperbolic functions are built
    # from real ones, because the complex sinh / cosh of JAX lose relative precision near 0.
    eta_re = -0.5 * xp.arcsinh(e1 * y / z)
    eta_im = 0.5 * xp.arcsin(e2 * x / z)
    zeta = 0.5 * xp.arcsinh(xp.sqrt(rem2) / rcore)

    sinh_eta = xp.sinh(eta_re) * xp.cos(eta_im) + 1j * xp.cosh(eta_re) * xp.sin(eta_im)
    cosh_eta = xp.cosh(eta_re) * xp.cos(eta_im) + 1j * xp.sinh(eta_re) * xp.sin(eta_im)

    a1 = -_complex_log1p(xp.sinh(zeta) ** 2 / cosh_eta**2, xp=xp)
    a2 = 2.0 * _complex_arctanh(sinh_eta / cosh_eta * xp.tanh(zeta), xp=xp)
    c1 = 2.0 * sinh_eta * cosh_eta * a1
    c2 = xp.sinh(2.0 * zeta) * a2
    ckk = c1 + c2

    psi = ci * rcore / xp.sqrt(rem2) * (ckk.imag * x - ckk.real * y)
    psi = xp.where(is_zero_core, 2.0 * ci * (eta_im * x - eta_re * y), psi)

    return xp.where(is_centre, 0.0, psi)


def _pi05_circular(x, y, rcore, xp=np):
    """
    The ``eps = 0`` limit of ``_pi05``, the circular PIE: with ``S = sqrt(r^2 + rcore^2)``,
    ``psi = (S - rcore) - rcore ln((S + rcore) / (2 rcore))``, evaluated through
    ``S - rcore = r^2 / (S + rcore)`` so nothing cancels as ``r`` tends to 0, where it is 0. For a zero
    core it is ``r``, the singular isothermal sphere (a double-``where``, as in ``_pi05``).
    """
    is_zero_core = rcore == 0.0
    rcore = xp.where(is_zero_core, 1.0, rcore)

    radii_squared = x**2 + y**2
    s_plus_rcore = xp.sqrt(radii_squared + rcore**2) + rcore

    psi = radii_squared / s_plus_rcore - rcore * xp.log1p(
        radii_squared / (2.0 * rcore * s_plus_rcore)
    )

    is_centre = radii_squared == 0.0
    radii = xp.where(is_centre, 0.0, xp.sqrt(xp.where(is_centre, 1.0, radii_squared)))

    return xp.where(is_zero_core, radii, psi)


class PIEMass(MassProfile):
    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        ell_comps: Tuple[float, float] = (0.0, 0.0),
        ra: float = 0.1,
        b0: float = 0.1,
    ):
        """
        The Pseudo Isothermal Elliptical Mass Distribution(PIEMass) profiles, based on the formulaiton from
        Kassiola & Kovner(1993) https://articles.adsabs.harvard.edu/pdf/1993ApJ...417..450K.
        This profile is ported from Lenstool's C code, which has the same formulation.

        This proflie describes an elliptic isothermal mass distribution with a finite core:
        \\rho \\propto (ra^2 + R^2)^{-1}

        The convergence is given by:
        \\kappa(r_{em}) = \\kappa_0 * ra / \\sqrt{ ra^2 + r_{em}^2 }
        (see Kassiola & Kovner(1993), Eq. 4.1.1)
        where r_{em}^2 = x^2 / (1 + \\epsilon)^2 + y^2 / (1 - \\epsilon)^2, (see Kassiola & Kovner(1993), Eq. 2.3.6)
        and \\kappa_0 = b_0 / 2 / r_a.

        In this implementation:
        - `ra` is the core radius in unit of arcseconds.
        - `b0` is the lens strength in unit of arcseconds, when ra->0 & q->1, b0 is the Einstein radius.
          `b0` is related to the central velocity dispersion \\sigma_0: b_0 = 4\\pi * \\sigma_0^2 / c^2 * (D_{LS} / D_{S}).
          `b0` is not in the Intermediate-Axis-Convention for its r_{em}^2 = x^2 / (1 + \\epsilon)^2 + y^2 / (1 - \\epsilon)^2

        Parameters
        ----------
        centre
            The (y,x) arc-second coordinates of the profile centre.
        ra
            The inner core radius in arcseconds.
        b0
            The lens strength in arcseconds.
        """
        super().__init__(centre=centre, ell_comps=ell_comps)

        self.ra = ra
        self.b0 = b0

    def _ellip(self, xp=np):
        # `sqrt` has a NaN JAX gradient at ell_comps = (0, 0); traced components are nudged off
        # the origin there (`convert._nudge_off_origin`, PyAutoGalaxy#774). Values are unchanged.
        ell_comps_1 = convert._nudge_off_origin(
            self.ell_comps[0], self.ell_comps[1], xp=xp
        )
        ellip = xp.sqrt(self.ell_comps[0] ** 2 + ell_comps_1**2)
        # No lower clamp: the deflections (`_ci05` / `_ci05f`) are exact through ellip = 0, so
        # value and ell_comps gradient follow the e -> 0 limit (PyAutoGalaxy#777). Lenstool's
        # 1e-5 clamp (set_lens.c) is kept locally in the potential, which is interpolated to the
        # circular limit below it (`dPIEMassB0.potential_2d_from`); the Hessian needs none.
        MAX_ELLIP = 0.99999
        return xp.minimum(ellip, MAX_ELLIP)

    @aa.decorators.to_vector_yx
    @aa.decorators.transform(rotate_back=True)
    def deflections_yx_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        Calculate the deflection angles on a grid of (y,x) arc-second coordinates.

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the deflection angles are computed on.
        """
        ellip = self._ellip(xp)
        factor = self.b0
        zis = _ci05(
            x=grid.array[:, 1], y=grid.array[:, 0], eps=ellip, rcore=self.ra, xp=xp
        )

        # This is in axes aligned to the major/minor axis
        deflection_x = zis.real
        deflection_y = zis.imag

        return xp.multiply(factor, xp.vstack((deflection_y, deflection_x)).T)

    def _convergence(self, radii, xp=np):

        radsq = radii * radii
        a = self.ra

        return self.b0 / 2 * (1 / xp.sqrt(a**2 + radsq))

    @aa.decorators.to_array
    @aa.decorators.transform
    def convergence_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        Returns the two-dimensional projected convergence on a grid of (y,x)
        arc-second coordinates.

        The `grid_2d_to_structure` decorator reshapes the ndarrays the convergence
        is outputted on. See *aa.grid_2d_to_structure* for details.

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates on which the convergence is computed.
        """
        ellip = self._ellip(xp)
        grid_radii = xp.sqrt(
            grid.array[:, 1] ** 2 / (1 + ellip) ** 2
            + grid.array[:, 0] ** 2 / (1 - ellip) ** 2
        )
        # Compute the convergence and deflection of a *circular* profile
        kappa = self._convergence(grid_radii, xp)

        return kappa

    @aa.decorators.transform
    def analytical_hessian_2d_from(self, grid: "aa.type.Grid2DLike", xp=np, **kwargs):
        """
        Calculate the hessian matrix on a grid of (y,x) arc-second coordinates.

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the deflection angles are computed on.
        """

        if grid.ndim != 2 or grid.shape[1] != 2:
            raise ValueError("Grid must be a 2D array with shape (n, 2)")
        ellip = self._ellip(xp)

        hessian_xx, hessian_xy, hessian_yx, hessian_yy = _mdci05(
            x=grid.array[:, 1],
            y=grid.array[:, 0],
            eps=ellip,
            rcore=self.ra,
            b0=self.b0,
            xp=xp,
        )

        return hessian_yy, hessian_xy, hessian_yx, hessian_xx

    def analytical_magnification_2d_from(
        self, grid: "aa.type.Grid2DLike", xp=np, **kwargs
    ):

        hessian_yy, hessian_xy, hessian_yx, hessian_xx = (
            self.analytical_hessian_2d_from(grid=grid, xp=xp)
        )

        det_A = (1 - hessian_xx) * (1 - hessian_yy) - hessian_xy * hessian_yx

        return aa.Array2D(values=1.0 / det_A, mask=grid.mask)


class dPIEMassB0(MassProfile):
    r"""Dual pseudo-isothermal elliptical mass distribution in the internal
    (``ra``, ``rs``, ``b0``) parameterisation.

    **This is the non-standard parameterisation.** The default dPIE profile is
    :class:`dPIEMass`, whose free parameters are Lenstool's native ones
    (``ellipticity``, ``angle_pos``, ``sigma``, ``r_core``, ``r_cut``) as used
    by essentially every published cluster- and group-scale analysis. Use this
    class (or ``dPIEMass.from_b0``) only when composing a model directly on the
    lens strength ``b0``.

    A two-component PIE profile with both a core radius :math:`r_a` and a
    truncation radius :math:`r_s`.  The three-dimensional density scales as
    :math:`\rho \propto r^{-2}` in the transition region
    :math:`r_a \leq R \leq r_s` and as :math:`\rho \propto r^{-4}` in the outer
    parts, with the full form:

    .. math::

        \rho \propto \bigl[(r_a^2 + R^2)(r_s^2 + R^2)\bigr]^{-1}

    The projected convergence is the difference of two PIE profiles:

    .. math::

        \kappa(r_{\rm em}) = \frac{b_0}{2} \frac{r_s}{r_s - r_a}
        \left(
            \frac{1}{\sqrt{r_a^2 + r_{\rm em}^2}}
            - \frac{1}{\sqrt{r_s^2 + r_{\rm em}^2}}
        \right)

    where :math:`r_{\rm em}^2 = x^2/(1+\epsilon)^2 + y^2/(1-\epsilon)^2` is
    the pseudo-elliptical radius and :math:`b_0` is the lens strength (equal to
    the Einstein radius when :math:`r_a \to 0`, :math:`r_s \to \infty`, and
    :math:`q \to 1`).  This profile is ported directly from Lenstool's C code.

    Parameters
    ----------
    centre : (float, float)
        (y, x) arc-second coordinates of the profile centre.
    ell_comps : (float, float)
        Ellipticity components (e1, e2) of the elliptical coordinate system.
    ra : float
        Inner core radius in arcseconds.
    rs : float
        Outer truncation radius in arcseconds.
    b0 : float
        Lens strength in arcseconds (Einstein radius in the limit
        :math:`r_a \to 0`, :math:`r_s \to \infty`, :math:`q \to 1`).

    References
    ----------
    Kassiola & Kovner (1993), ApJ, 417, 450.
    Eliasdottir et al. (2007), arXiv:0710.5636.
    Limousin et al. (2005), A&A, 461, 881.
    """

    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        ell_comps: Tuple[float, float] = (0.0, 0.0),
        ra: float = 0.0,
        rs: float = 2.0,
        b0: float = 0.1,
    ):
        """
        The dual Pseudo Isothermal Elliptical Mass Distribution(dPIEMass) profiles, which is a *two component PIEMass* with both a core radius and a truncation radius,
        see Eliasdottir (2007): https://arxiv.org/abs/0710.5636
        This profile is ported from Lenstool's C code, which has the same formulation.

        This proflie describes an elliptic isothermal mass distribution with a finite core, \\rho  r^{-2} while in
        the transition region (ra<=R<=rs),
        and \\rho r^{-4} in the outer parts:
        \\rho \\propto [(ra^2 + R^2) (rs^2 + R^2)]^{-1}

        The convergence is given by two PIEMass with core radius ra and rs:
        \\kappa(r_{em}) = rs / (rs - ra) * (\\kappa_{PIEMass,ra} - \\kappa_{PIEMass,rs})
                        = b_0 / 2 * rs / (rs - ra) * ( \\frac{1}{\\sqrt{ ra^2 + r_{em}^2}} - \\frac{1}{\\sqrt{ rs^2 + r_{em}^2}} )
        where r_{em}^2 = x^2 / (1 + \\epsilon)^2 + y^2 / (1 - \\epsilon)^2.
        Note in Eliasdottir (2007), E0 = 6\\pi * \\sigma_{dPIEPotential}^2 / c^2 * (D_{LS} / D_{S}). Eliasdottir's E0 is not the same as E0 in Kassiola & Kovner(1993) which is also b0.
        There is \\frac{\\sigma_{dPIEPotential}^2}{\\sigma_0^2} = \\frac{2}{3} \frac{rs^2}{rs^2-ra^2},
        thus E0(Kassiola & Kovner(1993)) = b0 = E0(Eliasdottir (2007)) * (rs^2 - ra^2) / rs^2. So when s->\\infty and a->0, they are equivalent.

        In this implementation:
        - `ra` is the core radius in unit of arcseconds.
        - `rs` is the truncation radius in unit of arcseconds.
        - `b0` is the lens strength in unit of arcseconds, when ra->0 & rs->\\infty & q->1, b0 is the Einstein radius.
          `b0` is related to the central velocity dispersion \\sigma_0: b_0 = 4\\pi * \\sigma_0^2 / c^2 * (D_{LS} / D_{S})
          `b0` is not in the Intermediate-Axis-Convention for its r_{em}^2 = x^2 / (1 + \\epsilon)^2 + y^2 / (1 - \\epsilon)^2

        Parameters
        ----------
        centre
            The (y,x) arc-second coordinates of the profile centre.
        ra
            The inner core radius in arcseconds.
        rs
            The outer truncation radius in arcseconds.
        b0
            The lens strength in arcseconds.
        """
        super().__init__(centre=centre, ell_comps=ell_comps)

        self.ra = ra
        self.rs = rs
        self.b0 = b0

    @classmethod
    def from_lenstool(
        cls,
        centre: Tuple[float, float] = (0.0, 0.0),
        ellipticity: float = 0.0,
        angle_pos: float = 0.0,
        sigma: float = 200.0,
        r_core: float = 0.1,
        r_cut: float = 20.0,
        redshift_object: float = 0.5,
        redshift_source: float = 1.0,
        cosmology: LensingCosmology = None,
    ) -> "dPIEMassB0":
        """
        Construct a ``dPIEMassB0`` from Lenstool's native dPIE / PIEMD parameterization, as
        read directly out of a Lenstool ``.par`` file (``potentiel`` profil 81) or the
        parameter tables of Lenstool-based papers.

        For *model-fitting* in the Lenstool parameters use :class:`dPIEMass`, whose
        constructor takes the same inputs; this classmethod returns the internal
        parameterization.

        Three Lenstool conventions are converted (each verified against the Lenstool C
        source):

        - ``sigma`` is Lenstool's **fiducial** velocity dispersion ``v_disp`` (sigma_LT),
          *not* the central velocity dispersion sigma_0 of the dPIE profile. They differ
          by sigma_0 = sqrt(3/2) * sigma_LT — a Lenstool parameter convention (E07-style
          b0 coefficient paired with the K93/L05 deflection amplitude; see the dPIEMass
          class docstring), quoted by Bergamini et al. 2019, Eq. 5 — so a measured
          central/aperture dispersion entered here overestimates the mass by 50%. The lens strength is
          b0 = 6 * 648000 * (sigma_LT / c)^2 * (D_LS / D_S) arcsec, where Lenstool's
          stored ``b0 = 6 * pia_c2 * sigma^2`` (``set_potfile.c``) carries no distance
          ratio — Lenstool applies D_LS / D_S separately at deflection time
          (``e_grad.c``), whereas PyAutoGalaxy's ``b0`` is fully normalized.
        - ``ellipticity`` is Lenstool's ``ellipticite`` for mass-type profiles,
          emass = (a^2 - b^2) / (a^2 + b^2). Lenstool converts it internally
          (``set_lens.c``) to epot = (1 - q) / (1 + q) before evaluating deflections;
          that epot is exactly the magnitude of PyAutoGalaxy's ``ell_comps``, so the
          conversion here is emass -> q = sqrt((1 - e) / (1 + e)) -> ``ell_comps``.
        - ``r_core`` / ``r_cut`` (Lenstool ``core_radius`` / ``cut_radius``, arcsec) map
          one-to-one onto ``ra`` / ``rs``. For ``.par`` files using the kpc variants
          (``core_radius_kpc`` / ``cut_radius_kpc``), pre-convert with
          ``r_core = r_core_kpc / cosmology.kpc_per_arcsec_from(redshift=redshift_object)``.

        Parameters
        ----------
        centre
            The (y,x) arc-second coordinates of the profile centre.
        ellipticity
            Lenstool mass ellipticity, (a^2 - b^2) / (a^2 + b^2).
        angle_pos
            Position angle in degrees, counter-clockwise from the positive x-axis
            (Lenstool ``angle_pos`` in its tangent plane; axis flips from WCS
            conventions must be handled when ingesting real-data catalogues).
        sigma
            Lenstool fiducial velocity dispersion ``v_disp`` (sigma_LT) in km/s.
        r_core
            Lenstool ``core_radius`` in arcseconds (becomes ``ra``).
        r_cut
            Lenstool ``cut_radius`` in arcseconds (becomes ``rs``).
        redshift_object
            The redshift of the lens, used for the D_LS / D_S normalization of ``b0``.
        redshift_source
            The redshift of the source used to normalize ``b0``. For multi-plane cluster
            models this is the reference source plane the Lenstool model was normalized
            to.
        cosmology
            The cosmology used to compute the distance ratio (that of
            ``default_cosmology`` if not given; pass the cosmology of the Lenstool run for exact comparisons).
        """
        xp = _xp_from(ellipticity, angle_pos)
        axis_ratio = xp.sqrt((1.0 - ellipticity) / (1.0 + ellipticity))
        ell_comps = convert.ell_comps_from(
            axis_ratio=axis_ratio, angle=angle_pos, xp=xp
        )

        b0 = _b0_from_lenstool_sigma(
            sigma=sigma,
            redshift_object=redshift_object,
            redshift_source=redshift_source,
            cosmology=cosmology,
        )

        return cls(
            centre=centre,
            ell_comps=ell_comps,
            ra=r_core,
            rs=r_cut,
            b0=b0,
        )

    def _ellip(self, xp=np):
        # `sqrt` has a NaN JAX gradient at ell_comps = (0, 0); traced components are nudged off
        # the origin there (`convert._nudge_off_origin`, PyAutoGalaxy#774). Values are unchanged.
        ell_comps_1 = convert._nudge_off_origin(
            self.ell_comps[0], self.ell_comps[1], xp=xp
        )
        ellip = xp.sqrt(self.ell_comps[0] ** 2 + ell_comps_1**2)
        # No lower clamp: the deflections (`_ci05` / `_ci05f`) are exact through ellip = 0, so
        # value and ell_comps gradient follow the e -> 0 limit (PyAutoGalaxy#777). Lenstool's
        # 1e-5 clamp (set_lens.c) is kept locally in the potential, which is interpolated to the
        # circular limit below it (`dPIEMassB0.potential_2d_from`); the Hessian needs none.
        MAX_ELLIP = 0.99999
        return xp.minimum(ellip, MAX_ELLIP)

    @aa.decorators.to_vector_yx
    @aa.decorators.transform(rotate_back=True)
    def deflections_yx_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        Calculate the deflection angles on a grid of (y,x) arc-second coordinates.

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the deflection angles are computed on.
        """
        ellip = self._ellip(xp)
        factor = self.b0 * self.rs / (self.rs - self.ra)
        zis = _ci05f(
            x=grid.array[:, 1],
            y=grid.array[:, 0],
            eps=ellip,
            rcore=self.ra,
            rcut=self.rs,
            xp=xp,
        )

        # This is in axes aligned to the major/minor axis
        deflection_x = zis.real
        deflection_y = zis.imag

        return xp.multiply(factor, xp.vstack((deflection_y, deflection_x)).T)

    def _convergence(self, radii, xp=np):

        radsq = radii * radii
        a, s = self.ra, self.rs

        return (
            self.b0
            / 2
            * s
            / (s - a)
            * (1 / xp.sqrt(a**2 + radsq) - 1 / xp.sqrt(s**2 + radsq))
        )

    def convergence_func(self, grid_radius, xp=np):
        return self._convergence(grid_radius, xp=xp)

    @aa.decorators.to_array
    @aa.decorators.transform
    def convergence_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        Returns the two dimensional projected convergence on a grid of (y,x) arc-second coordinates.

        The `grid_2d_to_structure` decorator reshapes the ndarrays the convergence is outputted on. See
        *aa.grid_2d_to_structure* for a description of the output.

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the convergence is computed on.
        """
        ellip = self._ellip(xp)
        grid_radii = xp.sqrt(
            grid.array[:, 1] ** 2 / (1 + ellip) ** 2
            + grid.array[:, 0] ** 2 / (1 - ellip) ** 2
        )
        kappa = self._convergence(grid_radii, xp)
        return kappa

    @aa.decorators.transform
    def analytical_hessian_2d_from(self, grid: "aa.type.Grid2DLike", xp=np, **kwargs):
        """
        Calculate the hessian matrix on a grid of (y,x) arc-second coordinates.
        Hessian_dPIEMass = rs / (rs - ra) * ( Hessian_PIEMass(ra) - Hessian_PIEMass(rs)), with the
        difference formed without cancellation far outside rs (``_mdci05f``).

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the deflection angles are computed on.
        """

        if grid.ndim != 2 or grid.shape[1] != 2:
            raise ValueError("Grid must be a 2D array with shape (n, 2)")
        ellip = self._ellip(xp)

        factor = self.b0 * self.rs / (self.rs - self.ra)
        h_xx, h_xy, h_yx, h_yy = _mdci05f(
            x=grid.array[:, 1],
            y=grid.array[:, 0],
            eps=ellip,
            rcore=self.ra,
            rcut=self.rs,
            xp=xp,
        )

        hessian_xx = factor * h_xx
        hessian_xy = factor * h_xy
        hessian_yx = factor * h_yx
        hessian_yy = factor * h_yy

        return hessian_yy, hessian_xy, hessian_yx, hessian_xx

    def analytical_magnification_2d_from(
        self, grid: "aa.type.Grid2DLike", xp=np, **kwargs
    ):

        hessian_yy, hessian_xy, hessian_yx, hessian_xx = (
            self.analytical_hessian_2d_from(grid=grid, xp=xp)
        )

        det_A = (1 - hessian_xx) * (1 - hessian_yy) - hessian_xy * hessian_yx

        return aa.Array2D(values=1.0 / det_A, mask=grid.mask)

    @aa.over_sample
    @aa.decorators.to_array
    @aa.decorators.transform
    @aa.decorators.to_array
    @aa.decorators.transform
    def potential_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        Returns the two dimensional projected lensing potential on a grid of (y,x) arc-second
        coordinates.

        The analytic Kassiola & Kovner (1993) I0.5 potential of the dPIE is the same
        two-component difference as the deflections, ported from Lenstool's C code
        (``e_pot.c`` case 81, ``pi05`` in ``e_pcpx.c``):

            psi = b0 * rs / (rs - ra) * (pi05(ra) - pi05(rs))

        ``pi05`` divides by ``sqrt(eps)``, so it is evaluated at an ellipticity of at least
        ``eps_c = 1e-5`` (Lenstool's clamp). For a rounder profile the potential is interpolated
        linearly in ``eps`` between the exact circular dPIE and the ellipse at ``eps_c``:

            psi = psi_circ + (eps / eps_c) * (psi(eps_c) - psi_circ)

        with an error of second order in ``eps_c``. The ellipse must not simply be held at ``eps_c``:
        its position angle still follows ``ell_comps``, and the derivative of that angle grows as
        ``1 / eps``, so the ``ell_comps`` gradient would be too large by ``eps_c / eps`` (a factor of 1000
        at ``ell_comps = (0, 0)``, which ``convert._nudge_off_origin`` evaluates at ``eps = 1e-8``). The
        factor ``eps / eps_c`` cancels that growth. The MGE profiles do the same
        (``mge._near_circular_from``, PyAutoGalaxy#860).

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the potential is computed on.
        """
        ellip_true = self._ellip(xp)
        is_near_circular = ellip_true < _HESSIAN_POTENTIAL_MIN_ELLIP
        ellip = xp.where(is_near_circular, _HESSIAN_POTENTIAL_MIN_ELLIP, ellip_true)
        factor = self.b0 * self.rs / (self.rs - self.ra)

        pot_core = _pi05(
            x=grid.array[:, 1],
            y=grid.array[:, 0],
            eps=ellip,
            rcore=self.ra,
            xp=xp,
        )
        pot_cut = _pi05(
            x=grid.array[:, 1],
            y=grid.array[:, 0],
            eps=ellip,
            rcore=self.rs,
            xp=xp,
        )

        potential = factor * (pot_core - pot_cut)

        # Selected last: computing it inside `_pi05` changes how XLA compiles the elliptical form and
        # moves its jitted values by an ulp at every ellipticity.
        potential_circular = factor * (
            _pi05_circular(x=grid.array[:, 1], y=grid.array[:, 0], rcore=self.ra, xp=xp)
            - _pi05_circular(
                x=grid.array[:, 1], y=grid.array[:, 0], rcore=self.rs, xp=xp
            )
        )

        return xp.where(
            is_near_circular,
            potential_circular
            + (ellip_true / _HESSIAN_POTENTIAL_MIN_ELLIP)
            * (potential - potential_circular),
            potential,
        )


class dPIEMassB0Sph(
    dPIEMassB0, fixed={"ell_comps": (0.0, 0.0)}, defaults={"ra": 0.1, "b0": 1.0}
):
    r"""
    Spherical dual pseudo-isothermal mass distribution in the internal
    (``ra``, ``rs``, ``b0``) parameterisation.

    **This is the non-standard parameterisation** — the default spherical dPIE is
    :class:`dPIEMassSph` (Lenstool-native parameters); see :class:`dPIEMassB0`.

    The spherical limit of :class:`dPIEMassB0`.  The projected convergence is:

    .. math::

        \kappa(r) = \frac{b_0}{2} \frac{r_s}{r_s - r_a}
        \left(
            \frac{1}{\sqrt{r_a^2 + r^2}}
            - \frac{1}{\sqrt{r_s^2 + r^2}}
        \right)

    where :math:`r` is the circular projected radius, :math:`r_a` is the core
    radius, :math:`r_s` is the truncation radius, and :math:`b_0` is the lens
    strength (Einstein radius in the limits :math:`r_a \to 0`,
    :math:`r_s \to \infty`).

    Parameters
    ----------
    centre : (float, float)
        (y, x) arc-second coordinates of the profile centre.
    ra : float
        Inner core radius in arcseconds.
    rs : float
        Outer truncation radius in arcseconds.
    b0 : float
        Lens strength in arcseconds (Einstein radius in the limit
        :math:`r_a \to 0`, :math:`r_s \to \infty`).

    References
    ----------
    Kassiola & Kovner (1993), ApJ, 417, 450.
    Eliasdottir et al. (2007), arXiv:0710.5636.
    Limousin et al. (2005), A&A, 461, 881.

    The dual Pseudo Isothermal Elliptical Mass Distribution(dPIEMass) profiles without ellipticity, which is a *two component PIEMass* with both a core radius and a truncation radius,
    see Eliasdottir (2007): https://arxiv.org/abs/0710.5636
    This profile is ported from Lenstool's C code, which has the same formulation.

    This proflie describes an spherical isothermal mass distribution with a finite core, \rho r^{-2} while in the transition region (ra<=R<=rs),
    and \rho r^{-4} in the outer parts:
    \rho \propto [(ra^2 + R^2) (rs^2 + R^2)]^{-1}

    The convergence is given by two PIEMass with core radius ra and rs:
    \kappa(r_{em}) = rs / (rs - ra) * (\kappa_{PIEMass,ra} - \kappa_{PIEMass,rs})
                    = b_0 / 2 * rs / (rs - ra) * ( \frac{1}{\sqrt{ ra^2 + r_{em}^2}} - \frac{1}{\sqrt{ rs^2 + r_{em}^2}} )
    where r_{em}^2 = x^2 / (1 + \epsilon)^2 + y^2 / (1 - \epsilon)^2.
    Note in Eliasdottir (2007), E0 = 6\pi * \sigma_{dPIEPotential}^2 / c^2 * (D_{LS} / D_{S}). Eliasdottir's E0 is not the same as E0 in Kassiola & Kovner(1993) which is also b0.
    There is \frac{\sigma_{dPIEPotential}^2}{\sigma_0^2} = \frac{2}{3}
    rac{rs^2}{rs^2-ra^2},
    thus E0(Kassiola & Kovner(1993)) = b0 = E0(Eliasdottir (2007)) * (rs^2 - ra^2) / rs^2. So when s->\infty and a->0, they are equivalent.

    In this implementation:
    - `ra` is the core radius in unit of arcseconds.
    - `rs` is the truncation radius in unit of arcseconds.
    - `b0` is the lens strength in unit of arcseconds, when ra->0 & rs->\infty & q->1, b0 is the Einstein radius.
      `b0` is related to the central velocity dispersion \sigma_0: b_0 = 4\pi * \sigma_0^2 / c^2 * (D_{LS} / D_{S})
      `b0` is not in the Intermediate-Axis-Convention for its r_{em}^2 = x^2 / (1 + \epsilon)^2 + y^2 / (1 - \epsilon)^2
    """

    @classmethod
    def from_lenstool(
        cls,
        centre: Tuple[float, float] = (0.0, 0.0),
        sigma: float = 200.0,
        r_core: float = 0.1,
        r_cut: float = 20.0,
        redshift_object: float = 0.5,
        redshift_source: float = 1.0,
        cosmology: LensingCosmology = None,
    ) -> "dPIEMassB0Sph":
        """
        Construct a ``dPIEMassB0Sph`` from Lenstool's native dPIE / PIEMD parameterization
        (circular case). See ``dPIEMassB0.from_lenstool`` for the full conversion
        conventions; the ellipticity and angle inputs are absent here. For model-fitting
        in the Lenstool parameters use :class:`dPIEMassSph`.

        Parameters
        ----------
        centre
            The (y,x) arc-second coordinates of the profile centre.
        sigma
            Lenstool fiducial velocity dispersion ``v_disp`` (sigma_LT) in km/s — not the
            central velocity dispersion sigma_0 = sqrt(3/2) * sigma_LT.
        r_core
            Lenstool ``core_radius`` in arcseconds (becomes ``ra``).
        r_cut
            Lenstool ``cut_radius`` in arcseconds (becomes ``rs``).
        redshift_object
            The redshift of the lens, used for the D_LS / D_S normalization of ``b0``.
        redshift_source
            The redshift of the source used to normalize ``b0``.
        cosmology
            The cosmology used to compute the distance ratio (that of
            ``default_cosmology`` if not given).
        """
        b0 = _b0_from_lenstool_sigma(
            sigma=sigma,
            redshift_object=redshift_object,
            redshift_source=redshift_source,
            cosmology=cosmology,
        )

        return cls(
            centre=centre,
            ra=r_core,
            rs=r_cut,
            b0=b0,
        )

    @aa.decorators.to_vector_yx
    @aa.decorators.transform(rotate_back=True)
    def deflections_yx_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        Calculate the deflection angles on a grid of (y,x) arc-second coordinates.
        Faster and equivalent to Eliasdottir (2007), see Eq. A19 and Eq. A20.

        f(R,a,s) = {R/a} / {1 + \\sqrt{1 + (R/a)^2}} - {R/s} / {1 + \\sqrt{1 + (R/s)^2}}
                 = R / {\\sqrt{a^2 + R^2} + a} - R / {\\sqrt{s^2 + R^2} + s}
                 = R * (\\sqrt{a^2 + R^2} - a) / {a^2 + R^2 - a^2} - R * (\\sqrt{s^2 + R^2} - s) / {s^2 + R^2 - s^2}
                 = (\\sqrt{R^2 + a^2} - a - \\sqrt{R^2 + s^2} + s) / R
        \\alpha = b0 * s / (s - a) * f(R,a,s)
        deflection_x = \\alpha * grid[:, 1] / R
                     = grid[:, 1] * b0 * s / (s - a) * (\\sqrt{R^2 + a^2} - a - \\sqrt{R^2 + s^2} + s) / R^2
        deflection_y = \\alpha * grid[:, 0] / R
                     = grid[:, 0] * b0 * s / (s - a) * (\\sqrt{R^2 + a^2} - a - \\sqrt{R^2 + s^2} + s) / R^2

        The last factor is evaluated in the stable form 1 / (\\sqrt{R^2 + a^2} + a) - 1 / (\\sqrt{R^2 + s^2} + s),
        so the deflection of a cored profile (a > 0) goes continuously to 0 at the centre. For a = 0 the
        profile is singular and the deflection at exactly R = 0 is 0 by convention (the symmetric average of
        the direction-dependent limit), with a finite JAX gradient there.

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the deflection angles are computed on.
        """
        a = self.ra
        s = self.rs
        R2 = grid.array[:, 1] * grid.array[:, 1] + grid.array[:, 0] * grid.array[:, 0]

        # Evaluated as written, (\\sqrt{R^2 + a^2} - a - \\sqrt{R^2 + s^2} + s) / R^2 is 0/0 at R = 0 and
        # cancels to zero for R below ~1e-8 a. Each difference is rewritten as
        # \\sqrt{R^2 + a^2} - a = R^2 / (\\sqrt{R^2 + a^2} + a), so the R^2 cancels analytically:
        #
        #     factor = 1 / (\\sqrt{R^2 + a^2} + a) - 1 / (\\sqrt{R^2 + s^2} + s),
        #
        # which is finite at R = 0 for a core (a > 0), where it tends to 1 / (2a) - 1 / (2s), so the
        # deflection goes continuously to 0 there.
        #
        # With no core (a = 0) the profile is singular: |alpha| tends to b0 at R -> 0 along a
        # direction-dependent limit, and by convention (PyAutoGalaxy#769) the deflection at R = 0 is
        # exactly 0, the symmetric average of that limit. This is a double-`where`: the point
        # R^2 + a^2 = 0 is swapped for a safe value before the square root, so the value and the
        # JAX gradient are both finite there.
        is_singular_centre = (R2 + a * a) == 0.0
        R2_safe = xp.where(is_singular_centre, 1.0, R2)
        factor = 1.0 / (xp.sqrt(R2_safe + a * a) + a) - 1.0 / (
            xp.sqrt(R2_safe + s * s) + s
        )
        factor = xp.where(is_singular_centre, 0.0, factor)
        factor *= self.b0 * s / (s - a)

        # This is in axes aligned to the major/minor axis
        deflection_x = grid.array[:, 1] * factor
        deflection_y = grid.array[:, 0] * factor

        return xp.vstack((deflection_y, deflection_x)).T

    @aa.decorators.to_array
    @aa.decorators.transform
    def convergence_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        Returns the two dimensional projected convergence on a grid of (y,x) arc-second coordinates.

        The `grid_2d_to_structure` decorator reshapes the ndarrays the convergence is outputted on. See
        *aa.grid_2d_to_structure* for a description of the output.

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the convergence is computed on.
        """
        # already transformed to center on profile centre so this works
        radsq = grid.array[:, 0] ** 2 + grid.array[:, 1] ** 2

        return self._convergence(xp.sqrt(radsq), xp)

    @aa.decorators.transform
    def analytical_hessian_2d_from(self, grid: "aa.type.Grid2DLike", xp=np, **kwargs):
        """
        Calculate the hessian matrix on a grid of (y,x) arc-second coordinates.
        Chain rule of second derivatives:
        ∂²ψ/∂x² = ∂²ψ/∂R² * (∂R/∂x)² + ∂²R/∂x² * ∂ψ/∂R
        ∂²ψ/∂y² = ∂²ψ/∂R² * (∂R/∂y)² + ∂²R/∂y² * ∂ψ/∂R
        ∂²ψ/∂x∂y = ∂²ψ/∂R² * ∂R/∂x * ∂R/∂y + ∂²R/∂x∂y * ∂ψ/∂R


        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the deflection angles are computed on.
        """

        if grid.ndim != 2 or grid.shape[1] != 2:
            raise ValueError("Grid must be a 2D array with shape (n, 2)")

        a = self.ra
        s = self.rs
        t05 = self.b0 * s / (s - a)

        # We have known the first derivatives as `deflections_yx`:
        # ∂ψ/∂R ∝ f(R,a,s) = (\\sqrt{R^2 + a^2} - a - \\sqrt{R^2 + s^2} + s) / R = z / R
        # ∂ψ/∂x ∝ x * (\\sqrt{R^2 + a^2} - a - \\sqrt{R^2 + s^2} + s) / R^2 = x * z / R^2
        # ∂ψ/∂y ∝ y * (\\sqrt{R^2 + a^2} - a - \\sqrt{R^2 + s^2} + s) / R^2 = y * z / R^2

        # where z = (\\sqrt{R^2 + a^2} - a - \\sqrt{R^2 + s^2} + s) / R^2

        # R = (x^2 + y^2)^(0.5)
        # ∂R/∂x = x / R
        # ∂R/∂y = y / R
        # ∂²R/∂²x = y^2 / R^3
        # ∂²R/∂²y = x^2 / R^3
        # ∂²R/∂x∂y = - x*y / R^3

        # ∂²ψ/∂²R = ∂(z/R)/∂R = (∂z/∂R * R - z * 1) / R^2
        #                     = {( R^2 / √(R^2 + a^2)) - ( R^2 / √(R^2 + s^2)) - z} / R^2
        #                     = p
        R2 = grid.array[:, 1] * grid.array[:, 1] + grid.array[:, 0] * grid.array[:, 0]
        z = xp.sqrt(R2 + a * a) - a - xp.sqrt(R2 + s * s) + s
        p = (1.0 - a / xp.sqrt(a * a + R2)) * a / R2 - (
            1.0 - s / xp.sqrt(s * s + R2)
        ) * s / R2
        X = grid.array[:, 1] * grid.array[:, 1] / R2  # x^2 / R^2
        Y = grid.array[:, 0] * grid.array[:, 0] / R2  # y^2 / R^2
        XY = grid.array[:, 1] * grid.array[:, 0] / R2  # x*y / R^2

        # ∂²ψ/∂x²  = ∂²ψ/∂R² * (∂R/∂x)² + ∂²R/∂x² * ∂ψ/∂R
        #          = p * (x / R)^2 + y^2 / R^3 * z / R
        #          = p * x^2 / R^2 + z * y^2 / R^2 / R^2
        #          = p * X + z * Y / R2
        # ∂²ψ/∂y²  = ∂²ψ/∂R² * (∂R/∂y)² + ∂²R/∂y² * ∂ψ/∂R
        #          = p * (y / R)^2 + x^2 / R^3 * z / R
        #          = p * y^2 / R^2 + z * x^2 / R^2 / R^2
        #          = p * Y + z * X / R2
        # ∂²ψ/∂x∂y = ∂²ψ/∂R² * ∂R/∂x * ∂R/∂y + ∂²R/∂x∂y * ∂ψ/∂R
        #          = p * (x / R) * (y / R) + (- x*y / R^3) * z / R
        #          = p * x*y / R^2 - z * x*y / R^2 / R^2
        #          = p * XY + z * XY / R2

        # Compute Hessian matrix components
        hessian_xx = t05 * (p * X + z * Y / R2)
        hessian_xy = t05 * (p * XY - z * XY / R2)
        hessian_yx = t05 * (p * XY - z * XY / R2)
        hessian_yy = t05 * (p * Y + z * X / R2)

        return hessian_yy, hessian_xy, hessian_yx, hessian_xx


class dPIEMass(dPIEMassB0):
    r"""Dual pseudo-isothermal elliptical mass distribution (dPIE) in Lenstool's
    native parameterization — **the default dPIE profile**.

    The dPIE (Elíasdóttir et al. 2007, App. A; also PIEMD, Kassiola & Kovner 1993)
    is the standard profile of published cluster- and group-scale strong-lensing
    analyses (Limousin et al. 2005; Bergamini et al. 2019; and essentially every
    Lenstool-based paper). Its free parameters here are exactly those of a Lenstool
    ``.par`` file (``potentiel`` profil 81) / paper results table, so a fitted
    posterior reads like a Lenstool results table:

    - ``ellipticity`` — Lenstool ``ellipticite``, emass = (a^2 - b^2) / (a^2 + b^2)
      (Elíasdóttir et al. 2007, Eq. A26). Converted internally to
      epot = (1 - q) / (1 + q) exactly as Lenstool's ``set_lens.c`` does.
    - ``angle_pos`` — position angle in degrees, counter-clockwise from the
      positive x-axis (Lenstool's tangent plane; axis flips from WCS conventions
      must be handled when ingesting real-data catalogues).
    - ``sigma`` — Lenstool's **fiducial** velocity dispersion ``v_disp``
      (sigma_LT, km/s), *not* the central dispersion:
      sigma_0 = sqrt(3/2) * sigma_LT (the relation quoted by Bergamini et al.
      2019, Eq. 5). The sqrt(3/2) is Lenstool's parameter convention, not a
      physical definition from Elíasdóttir et al. (2007): it arises because
      Lenstool computes ``b0 = 6 * pia_c2 * sigma^2`` (an E07-style
      coefficient, ``set_potfile.c``) but evaluates deflections with the
      Kassiola & Kovner (1993) / Limousin et al. (2005) amplitude, so the
      input sigma must be read through the L05 parameterization (see the
      contributed derivation note "On the definitions of b0 and velocity
      dispersion in Lenstool / dPIE", H. Ding 2026). Quoting a measured
      stellar dispersion here overestimates the mass by 50%; use
      :class:`dPIEMassSigma0`, whose parameter is sigma_0.
    - ``r_core`` / ``r_cut`` — Lenstool ``core_radius`` / ``cut_radius`` in
      arcseconds (the internal ``ra`` / ``rs``). For ``.par`` files using the kpc
      variants, pre-convert with
      ``r_core = r_core_kpc / cosmology.kpc_per_arcsec_from(redshift=redshift_object)``.

    The lens strength is fully normalized internally:
    b0 = 6 * 648000 * (sigma_LT / c)^2 * (D_LS / D_S) arcsec — equivalently
    E_0 = 6 pi (D_LS / D_S) (sigma_LT / c)^2 in radians (the coefficient of
    Elíasdóttir et al. 2007, Eq. A24) with the E_0-to-b0 prefactor folded in;
    written in the central dispersion this is
    b0 = 4 * 648000 * (sigma_0 / c)^2 * (D_LS / D_S). Lenstool stores its ``b0``
    without the distance ratio and applies D_LS / D_S at deflection time
    (``e_grad.c``); the two conventions are verified equivalent against the
    Lenstool C source and reference deflections
    (``autolens_workspace_test/scripts/cluster/lenstool_parity.py``).

    The internal (``ell_comps``, ``ra``, ``rs``, ``b0``) parameterization — the
    non-standard variant — remains available via :class:`dPIEMassB0` (for models
    with priors on ``b0``) and :meth:`from_b0`.

    Parameters
    ----------
    centre : (float, float)
        (y, x) arc-second coordinates of the profile centre.
    ellipticity : float
        Lenstool mass ellipticity ``ellipticite`` = (a^2 - b^2) / (a^2 + b^2).
    angle_pos : float
        Position angle in degrees, counter-clockwise from the positive x-axis.
    sigma : float
        Lenstool fiducial velocity dispersion ``v_disp`` (sigma_LT) in km/s — not the
        central velocity dispersion sigma_0 = sqrt(3/2) * sigma_LT.
    r_core : float
        Lenstool ``core_radius`` in arcseconds (the dPIE ``ra``).
    r_cut : float
        Lenstool ``cut_radius`` in arcseconds (the dPIE ``rs``).
    redshift_object : float
        The redshift of the lens, used for the D_LS / D_S normalization of ``b0``.
    redshift_source : float
        The redshift of the source used to normalize ``b0``. For multi-plane cluster
        models this is the reference source plane the Lenstool model was normalized to.
    H0, Om0 : float
        Deprecated: input ``cosmology`` instead.
    cosmology
        The cosmology of the distance ratio. If it is not input, that of the `Tracer` the
        profile is in is used (see `profiles.mass.abstract.cosmology`). A Lenstool run's own
        cosmology (typically ``FlatLambdaCDM(H0=70.0, Om0=0.3, m_nu=0.0)``) is matched by
        giving it to the `Tracer`.

    References
    ----------
    Kassiola & Kovner (1993), ApJ, 417, 450.
    Elíasdóttir et al. (2007), arXiv:0710.5636 (App. A).
    Limousin et al. (2005), MNRAS, 356, 309.
    Bergamini et al. (2019), A&A, 631, A130.
    Ding, H. (2026), "On the definitions of b0 and velocity dispersion in Lenstool / dPIE",
    contributed derivation note (PyAutoLens Slack, 2026-07).
    """

    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        ellipticity: float = 0.0,
        angle_pos: float = 0.0,
        sigma: float = 200.0,
        r_core: float = 0.1,
        r_cut: float = 20.0,
        redshift_object: float = 0.5,
        redshift_source: float = 1.0,
        H0: Optional[float] = None,
        Om0: Optional[float] = None,
        cosmology: LensingCosmology = None,
    ):
        xp = _xp_from(ellipticity, angle_pos)
        axis_ratio = xp.sqrt((1.0 - ellipticity) / (1.0 + ellipticity))
        ell_comps = convert.ell_comps_from(
            axis_ratio=axis_ratio, angle=angle_pos, xp=xp
        )

        b0 = _b0_from_lenstool_sigma(
            sigma=sigma,
            redshift_object=redshift_object,
            redshift_source=redshift_source,
            cosmology=_cosmology_from_H0_Om0(H0=H0, Om0=Om0, cosmology=cosmology),
        )

        super().__init__(
            centre=centre,
            ell_comps=ell_comps,
            ra=r_core,
            rs=r_cut,
            b0=b0,
        )

        self.ellipticity = ellipticity
        self.angle_pos = angle_pos
        self.sigma = sigma
        self.r_core = r_core
        self.r_cut = r_cut
        self.redshift_object = redshift_object
        self.redshift_source = redshift_source
        self.H0 = H0
        self.Om0 = Om0
        self.cosmology = cosmology

    @classmethod
    def from_b0(
        cls,
        centre: Tuple[float, float] = (0.0, 0.0),
        ell_comps: Tuple[float, float] = (0.0, 0.0),
        ra: float = 0.0,
        rs: float = 2.0,
        b0: float = 0.1,
    ) -> "dPIEMassB0":
        """
        Construct a dPIE in the internal, non-standard (``ell_comps``, ``ra``, ``rs``,
        ``b0``) parameterization — returns a :class:`dPIEMassB0` instance.

        This is the pre-2026-07 default parameterization of the profile, kept for
        direct control of the lens strength ``b0`` (e.g. scaling relations composed
        on ``b0``). Published Lenstool-based analyses parameterize in
        (``ellipticity``, ``angle_pos``, ``sigma``, ``r_core``, ``r_cut``) — the
        default :class:`dPIEMass` constructor.

        Parameters
        ----------
        centre
            The (y,x) arc-second coordinates of the profile centre.
        ell_comps
            Ellipticity components (e1, e2) of the elliptical coordinate system.
        ra
            The inner core radius in arcseconds.
        rs
            The outer truncation radius in arcseconds.
        b0
            The lens strength in arcseconds.
        """
        return dPIEMassB0(centre=centre, ell_comps=ell_comps, ra=ra, rs=rs, b0=b0)


class dPIEMassSph(dPIEMassB0Sph):
    """
    The spherical dPIE mass profile in Lenstool's native parameterization — **the
    default spherical dPIE profile** — supporting model-fitting with priors placed
    directly on the Lenstool parameters (``sigma``, ``r_core``, ``r_cut``). See
    :class:`dPIEMass` for the full conventions; the internal non-standard variant
    is :class:`dPIEMassB0Sph` / :meth:`from_b0`, and that with the central velocity
    dispersion as its parameter is :class:`dPIEMassSigma0Sph`.

    Parameters
    ----------
    centre : (float, float)
        (y, x) arc-second coordinates of the profile centre.
    sigma : float
        Lenstool fiducial velocity dispersion ``v_disp`` (sigma_LT) in km/s.
    r_core : float
        Lenstool ``core_radius`` in arcseconds (the dPIE ``ra``).
    r_cut : float
        Lenstool ``cut_radius`` in arcseconds (the dPIE ``rs``).
    redshift_object : float
        The redshift of the lens, used for the D_LS / D_S normalization of ``b0``.
    redshift_source : float
        The redshift of the source used to normalize ``b0``.
    H0, Om0 : float
        Deprecated: input ``cosmology`` instead.
    cosmology
        The cosmology of the distance ratio (see :class:`dPIEMass`).
    """

    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        sigma: float = 200.0,
        r_core: float = 0.1,
        r_cut: float = 20.0,
        redshift_object: float = 0.5,
        redshift_source: float = 1.0,
        H0: Optional[float] = None,
        Om0: Optional[float] = None,
        cosmology: LensingCosmology = None,
    ):
        b0 = _b0_from_lenstool_sigma(
            sigma=sigma,
            redshift_object=redshift_object,
            redshift_source=redshift_source,
            cosmology=_cosmology_from_H0_Om0(H0=H0, Om0=Om0, cosmology=cosmology),
        )

        super().__init__(
            centre=centre,
            ra=r_core,
            rs=r_cut,
            b0=b0,
        )

        self.sigma = sigma
        self.r_core = r_core
        self.r_cut = r_cut
        self.redshift_object = redshift_object
        self.redshift_source = redshift_source
        self.H0 = H0
        self.Om0 = Om0
        self.cosmology = cosmology

    @classmethod
    def from_b0(
        cls,
        centre: Tuple[float, float] = (0.0, 0.0),
        ra: float = 0.1,
        rs: float = 2.0,
        b0: float = 1.0,
    ) -> "dPIEMassB0Sph":
        """
        Construct a spherical dPIE in the internal, non-standard (``ra``, ``rs``,
        ``b0``) parameterization — returns a :class:`dPIEMassB0Sph` instance. See
        ``dPIEMass.from_b0``.

        Parameters
        ----------
        centre
            The (y,x) arc-second coordinates of the profile centre.
        ra
            The inner core radius in arcseconds.
        rs
            The outer truncation radius in arcseconds.
        b0
            The lens strength in arcseconds.
        """
        return dPIEMassB0Sph(centre=centre, ra=ra, rs=rs, b0=b0)


def _sigma_lenstool_from(sigma_0: float) -> float:
    """
    Lenstool's fiducial velocity dispersion ``sigma_LT = sqrt(2/3) * sigma_0`` of a dPIE whose
    central velocity dispersion is ``sigma_0`` (see :class:`dPIEMass`).
    """
    return sigma_0 * (2.0 / 3.0) ** 0.5


class dPIEMassSigma0(dPIEMass):
    r"""The dPIE mass profile parameterized by its central velocity dispersion ``sigma_0``.

    This is the :class:`dPIEMass` with one parameter changed: ``sigma_0`` is the central velocity
    dispersion, and not the fiducial dispersion ``sigma`` (sigma_LT) of Lenstool. They describe the
    same mass distribution for

        sigma_0 = sqrt(3/2) * sigma_LT,    b0 = 4 * 648000 * (sigma_0 / c)^2 * (D_LS / D_S) arcsec,

    so ``b0`` is that of an isothermal profile whose velocity dispersion is ``sigma_0``, in the limit
    of no core and no truncation.

    Use it to compare a fitted dispersion with measured stellar kinematics, or to put a prior from
    them on it. Use :class:`dPIEMass` to compare to, or reproduce, a Lenstool model. The derivation of
    the two conventions is described there. The attribute ``sigma`` of this profile is sigma_LT.

    Parameters
    ----------
    centre : (float, float)
        (y, x) arc-second coordinates of the profile centre.
    ellipticity : float
        Lenstool mass ellipticity ``ellipticite`` = (a^2 - b^2) / (a^2 + b^2).
    angle_pos : float
        Position angle in degrees, counter-clockwise from the positive x-axis.
    sigma_0 : float
        Central velocity dispersion in km/s, which is sqrt(3/2) times Lenstool's ``v_disp``.
    r_core : float
        Lenstool ``core_radius`` in arcseconds (the dPIE ``ra``).
    r_cut : float
        Lenstool ``cut_radius`` in arcseconds (the dPIE ``rs``).
    redshift_object : float
        The redshift of the lens, used for the D_LS / D_S normalization of ``b0``.
    redshift_source : float
        The redshift of the source used to normalize ``b0`` (see :class:`dPIEMass`).
    cosmology
        The cosmology of the distance ratio (see :class:`dPIEMass`).

    References
    ----------
    Ding, H. (2026), "On the definitions of b0 and velocity dispersion in Lenstool / dPIE",
    contributed derivation note (PyAutoLens Slack, 2026-07).
    """

    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        ellipticity: float = 0.0,
        angle_pos: float = 0.0,
        sigma_0: float = 200.0,
        r_core: float = 0.1,
        r_cut: float = 20.0,
        redshift_object: float = 0.5,
        redshift_source: float = 1.0,
        cosmology: LensingCosmology = None,
    ):
        super().__init__(
            centre=centre,
            ellipticity=ellipticity,
            angle_pos=angle_pos,
            sigma=_sigma_lenstool_from(sigma_0=sigma_0),
            r_core=r_core,
            r_cut=r_cut,
            redshift_object=redshift_object,
            redshift_source=redshift_source,
            cosmology=cosmology,
        )

        self.sigma_0 = sigma_0


class dPIEMassSigma0Sph(dPIEMassSph):
    """
    The spherical dPIE mass profile parameterized by its central velocity dispersion ``sigma_0``,
    where :class:`dPIEMassSph` uses the fiducial dispersion of Lenstool, which is
    ``sigma = sqrt(2/3) * sigma_0``. See :class:`dPIEMassSigma0`.

    Parameters
    ----------
    centre : (float, float)
        (y, x) arc-second coordinates of the profile centre.
    sigma_0 : float
        Central velocity dispersion in km/s, which is sqrt(3/2) times Lenstool's ``v_disp``.
    r_core : float
        Lenstool ``core_radius`` in arcseconds (the dPIE ``ra``).
    r_cut : float
        Lenstool ``cut_radius`` in arcseconds (the dPIE ``rs``).
    redshift_object : float
        The redshift of the lens, used for the D_LS / D_S normalization of ``b0``.
    redshift_source : float
        The redshift of the source used to normalize ``b0``.
    cosmology
        The cosmology of the distance ratio (see :class:`dPIEMass`).
    """

    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        sigma_0: float = 200.0,
        r_core: float = 0.1,
        r_cut: float = 20.0,
        redshift_object: float = 0.5,
        redshift_source: float = 1.0,
        cosmology: LensingCosmology = None,
    ):
        super().__init__(
            centre=centre,
            sigma=_sigma_lenstool_from(sigma_0=sigma_0),
            r_core=r_core,
            r_cut=r_cut,
            redshift_object=redshift_object,
            redshift_source=redshift_source,
            cosmology=cosmology,
        )

        self.sigma_0 = sigma_0
