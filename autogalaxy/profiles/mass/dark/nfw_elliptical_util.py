"""
A cancellation-free deflection kernel for the elliptical NFW (``NFW``, inner slope 1) and an
accurate JAX position derivative for it (PyAutoGalaxy#819).

Convention
----------
The convergence is ``kappa = 2 kappa_s g(xi / r_s)``, with the elliptical radius held on the major
axis, ``xi^2 = x1^2 + x2^2 / q^2`` (``x1`` along the major axis, after the ``transform`` decorator),
``q = (1 - eps) / (1 + eps)``, ``eps = |ell_comps|``, and the Heyrovsky & Karamazov (2024)
eccentricity ``e = sqrt(1 - q^2) = 2 sqrt(eps) / (1 + eps)``. Everything below is in units of
``r_s`` with ``kappa_s = 1``: the physical deflection is ``kappa_s r_s alpha_unit(x / r_s)``.

Why a new kernel
----------------
With ``z = x1 + i x2`` and ``alpha* = alpha_x - i alpha_y``, the HK24 closed form (their eqs. 30-31)
is exactly

    alpha* = 4 N(z) / (z^2 - e^2),
    N = F(xi) A + q z [ln|z| - ln(1 + q) - i f3],   A = q^2 x1 + i x2,
    f3 = arctan(x1 x2 (1 - q) / (q x1^2 + x2^2)),
    F(xi) = arccosh(1 / xi) / sqrt(1 - xi^2)   (arccos(1 / xi) / sqrt(xi^2 - 1) for xi > 1).

``N`` vanishes at both foci ``z = +-e`` (the foci of the homoeoid ``xi = 1``, at ``(+-e r_s, 0)``)
together with ``z^2 - e^2``, so the singularity is removable. The library's former evaluation
formed ``N`` as a sum of O(1) terms that cancel there and divided by ``|z^2 - e^2|^2``: it returned
0, NaN or a value wrong by more than the deflection itself within ~1e-9 r_s of a focus.

Stable form
-----------
For ``xi < 1``, with ``s = sqrt(1 - xi^2)``, ``lambda = ln(xi / |z|) = (1/2) log1p(e^2 x2^2 / (q^2
|z|^2))``, ``Ds = s - q = (e^2 - xi^2) / (s + q)``, ``xi^2 - e^2 = (x1 - e)(x1 + e) + x2^2 / q^2`` and
``DPsi = ln(1 + s) / s - ln(1 + q) / q = [q log1p(Ds / (1 + q)) - Ds ln(1 + q)] / (q s)``,

    N = [ln(xi) Ds / (q s) + DPsi] A - i (e^2 x2 / q) ln(xi / (1 + q)) - q z (lambda + i f3)

holds exactly (substitute ``F = [ln(1 + s) - ln xi] / s`` and ``ln|z| = ln xi - lambda`` and use
``q^2 + e^2 = 1``). Every term is a factor that vanishes at both foci times a smooth one, each formed
from exactly computed small quantities, so ``N`` is accurate to a few ulp of its own size; ``z^2 -
e^2`` is formed as ``(z - e)(z + e)`` and the quotient taken as ``N conj(D) / |D|^2``, with ``D``
scaled by a power of 2 where ``|D|^2`` would underflow or overflow. The same form has no
cancellation at the centre or as ``q -> 1`` (it reduces to the spherical ``h(x) / x``). For ``s <=
S_SW`` (``xi >= 0.995``, at least 0.015 r_s from a focus for ``q >= 0.2``) the plain ``N`` is used,
with ``F`` from its series near ``xi = 1``. Both forms share one evaluation of the geometry (``|z|``,
``lambda``, ``xi``, ``f3``): the kernel is differentiated to second order under JAX (gradients of
magnifications), where every duplicated operation multiplies the compile time. At the exact
floating-point focus the limit

    alpha(+-e, 0) = +-(2 e / q) [ln((1 + q) / e) - q / (1 + q)]   along x1,   alpha_y = 0,

is used, and ``alpha = 0`` at ``z = 0``, each through a double ``where`` (every branch is evaluated on
safe inputs) so JAX derivatives stay finite. Measured against a 40-digit mpmath evaluation of
Keeton's (2001) 1-D integrals: a few ulp of ``|alpha|`` everywhere, foci and centre included, rising
to ~1.4e-14 of ``|alpha|`` just inside the switch ``s = S_SW``, where the stable form divides by ``s``.

Position derivative (``nfw_frame_jax``)
---------------------------------------
Autodiff of the stable form is accurate in value but not next to a focus: the derivative of
``N / (z^2 - e^2)`` needs ``N' (z^2 - e^2) - 2 z N`` to O(delta^2) from O(delta) pieces, so it carries
an error ~ 1e-16 e / delta at distance ``delta`` (and is 0 at the exact focus). Under JAX the kernel
is therefore wrapped in a ``jax.custom_jvp`` whose position tangents next to a focus come from
Keeton's 1-D Jacobian integrals, which are regular at the foci,

    d alpha_x / dx1 = 2 q x1^2 K0 + q J0,   d alpha_y / dx2 = 2 q x2^2 K2 + q J1,
    d alpha_x / dx2 = d alpha_y / dx1 = 2 q x1 x2 K1,
    J_n = int_0^1 kappa(xi(u)) / w^(n + 1/2) du,   K_n = int_0^1 u kappa'(xi(u)^2) / w^(n + 1/2) du,
    w = 1 - e^2 u,   xi(u)^2 = u (x1^2 + x2^2 / w),

evaluated with a fixed-node tanh-sinh rule (``N_QUAD`` nodes). They are not evaluated per point:
under ``jit`` / ``vmap`` a ``where`` evaluates both of its branches, which made the per-point
quadrature 64x the cost of the former closed-form derivative. Instead the quadrature Jacobian is
evaluated once per call at 29 fixed nodes on the disk of radius
``min(TAYLOR_RADIUS, TAYLOR_RADIUS_Q2 q^2) e`` about the focus ``(e, 0)`` (they depend on ``q``
only), and within that disk of either focus the Jacobian is the least-squares quartic polynomial
through them, accurate to ~1e-14 of ``|J|`` (the other focus by the symmetry
``alpha(-z) = -alpha(z)``, so ``J(-z) = J(z)``). Everywhere else the position tangents are autodiff
of the kernel; within ``R_TINY`` of the centre, where the Jacobian diverges like ``ln(1 / r)``, the
Jacobian at ``(R_TINY, 0)`` is returned. The ``q`` tangent (used by ``ell_comps`` gradients) is
autodiff of the kernel everywhere, so it keeps the ~1e-16 e / delta error within ``delta`` of a
focus; it is finite.

The rule is itself differentiable (second derivatives, e.g. gradients of magnifications): the
polynomial model's derivatives are those of the fit, whose ``q`` dependence is one pass through the
quadrature at the nodes. #819 first used a cubic Taylor polynomial whose coefficients came from
nested ``jax.jacfwd`` of the quadrature at the focus; that graph took ~13 s to compile for first
derivatives and minutes for second-order gradients with respect to ``ell_comps``
(PyAutoGalaxy#820 follow-up).
The values are the kernel's, bit for bit.
"""

import math

import numpy as np

# Stable form for s = sqrt(1 - xi^2) > S_SW, plain closed form (with the F series) otherwise.
S_SW = 0.1
# F(xi) by its series sum_k sigma^k / (2k + 1) in sigma = 1 - xi^2 for -SIG_SER < sigma <= S_SW^2,
# truncated after the sigma^N_SER term. For -0.1 <= sigma < 0 the series alternates, so the truncation
# error is below the first omitted term; relative to F > 0.96, F' > 0.29 and F'' > 0.32 it is at most
# 0.1^19 / 39 = 3e-21 (F), 19 0.1^18 / (39 0.29) = 1.7e-18 (F') and 19 18 0.1^17 / (39 0.32) = 2.7e-16
# (F''), far smaller for 0 <= sigma <= 0.01: F and its first two derivatives stay at their rounding
# floor (measured against mpmath: 1.1e-16, 7.4e-16, 8.5e-16; 16 terms leave F'' at 2e-14).
SIG_SER = 0.1
N_SER = 18


def _F_plain(sig, xp=np):
    """
    F(xi) of ``sigma = 1 - xi^2 <= S_SW^2`` (the plain branch of `nfw_frame`): its series near
    ``xi = 1``, ``arctan(sqrt(-sigma)) / sqrt(-sigma)`` beyond.
    """
    # `where`, not `clip` / `maximum`, so the derivative is whole at sigma = -SIG_SER itself.
    series = sig > -SIG_SER
    sn = xp.where(series, sig, 0.0)
    f = 1.0 / (2.0 * N_SER + 1.0)
    for k in range(N_SER - 1, -1, -1):
        f = f * sn + 1.0 / (2.0 * k + 1.0)
    tg = xp.sqrt(xp.where(series, SIG_SER, -sig))
    return xp.where(series, f, xp.arctan(tg) / tg)


def _norm(x1, x2, xp=np):
    """
    |z|: the plain sqrt(x1^2 + x2^2) wherever x1^2 + x2^2 does not underflow; below that (|z| <
    ~1e-145) the same with x1, x2 scaled by 2^600, which is exact, so |z| keeps full precision down to
    the smallest subnormals.
    """
    r2 = x1 * x1 + x2 * x2
    scale = xp.where(r2 > 1e-290, 1.0, 2.0**600)
    return xp.sqrt((x1 * scale) ** 2 + (x2 * scale) ** 2) / scale


def _geometry(x1, x2, q, e2, xp=np):
    """|z|, lambda = ln(xi / |z|), xi and f3 (module docstring)."""
    r = _norm(x1, x2, xp=xp)
    u1, u2 = x1 / r, x2 / r
    t = e2 * u2 * u2 / (q * q)
    lam = 0.5 * xp.log1p(t)
    xi = r * xp.sqrt(1.0 + t)
    f3 = xp.arctan(u1 * u2 * (e2 / (1.0 + q)) / (q * u1 * u1 + u2 * u2))
    return r, lam, xi, f3


def nfw_frame(x1, x2, q, xp=np):
    """
    The unit elliptical NFW (kappa_s = 1, r_s = 1) in its own frame: ``(alpha_x1, alpha_x2)`` at
    ``(x1, x2)``, x1 along the major axis, for an axis ratio ``0 < q <= 1`` (broadcastable). Exactly 0
    at the centre and the analytic limit at the foci (module docstring).
    """
    e2 = (1.0 - q) * (1.0 + q)
    e = xp.where(e2 > 0, xp.sqrt(xp.where(e2 > 0, e2, 1.0)), 0.0)
    is_centre = (x1 == 0.0) & (x2 == 0.0)
    is_focus = (x2 == 0.0) & (xp.abs(x1) == e) & (e2 > 0)
    special = is_centre | is_focus
    x1s = xp.where(special, 0.5, x1)
    x2s = xp.where(special, 0.5, x2)

    # One geometry for both branches. N = q^2 x1 a + q (x1 b + x2 f3) + i [x2 c + q (x2 b - x1 f3)]
    # with (a, b, c) from the stable form (s > S_SW) or the plain closed form (s <= S_SW).
    r, lam, xi, f3 = _geometry(x1s, x2s, q, e2, xp=xp)
    lr = xp.log(r)
    lq1 = xp.log1p(q)
    sig = (1.0 - xi) * (1.0 + xi)
    stable = sig > S_SW * S_SW

    # Stable form, on safe values where it is not used (so it has no NaN / inf, or NaN derivative).
    lnxi = lr + lam
    s = xp.sqrt(xp.where(stable, sig, 1.0))
    # xi^2 - e^2, accurate next to either focus
    dxe = xp.where(stable, (x1s - e) * (x1s + e) + x2s * x2s / (q * q), 0.0)
    ds = -dxe / (s + q)  # s - q
    # k = ln(xi) Ds / (q s) + DPsi, DPsi = [q log1p(Ds / (1 + q)) - Ds ln(1 + q)] / (q s)
    lnxi_q = lnxi - lq1
    k = (ds * lnxi_q + q * xp.log1p(ds / (1.0 + q))) / (q * s)

    # Plain closed form: N = F(xi) A + q z [ln|z| - ln(1 + q) - i f3].
    F = _F_plain(sig, xp=xp)

    a = xp.where(stable, k, F)
    b = xp.where(stable, -lam, lr - lq1)
    c = xp.where(stable, k - (e2 / q) * lnxi_q, F)
    nr = q * q * x1s * a + q * (x1s * b + x2s * f3)
    ni = x2s * c + q * (x2s * b - x1s * f3)

    # N / ((z - e)(z + e)) = N conj(D) / |D|^2, with D scaled by a power of 2 (exact) wherever |D|^2
    # would underflow (within ~1e-154 of a focus) or overflow.
    ar, ai = x1s - e, x2s
    br, bi = x1s + e, x2s
    dr = ar * br - ai * bi
    di = ar * bi + ai * br
    d2 = dr * dr + di * di
    scale = xp.where(d2 < 1e-290, 2.0**600, xp.where(d2 > 1e290, 2.0**-600, 1.0))
    dr = dr * scale
    di = di * scale
    den = (dr * dr + di * di) / scale
    wr = (nr * dr + ni * di) / den
    wi = (ni * dr - nr * di) / den
    alpha_x = 4.0 * wr
    alpha_y = -4.0 * wi

    qq = xp.where(e2 > 0, q, 0.5)
    es = xp.where(e2 > 0, e, 0.5)
    alpha_focus = (2.0 * es / qq) * (xp.log((1.0 + qq) / es) - qq / (1.0 + qq))
    alpha_x = xp.where(
        is_centre, 0.0, xp.where(is_focus, xp.sign(x1) * alpha_focus, alpha_x)
    )
    alpha_y = xp.where(special, 0.0, alpha_y)
    return alpha_x, alpha_y


# ---------------------------------------------------------------------------------------------
# Position derivative under JAX
# ---------------------------------------------------------------------------------------------

# Within R_TINY (r_s) of the centre the Jacobian at (R_TINY, 0) is returned.
R_TINY = 1e-80
# Quadrature Jacobian for xi < XI_Q, autodiff of the kernel beyond.
XI_Q = 2.0
# Tanh-sinh step and half-width: 169 nodes (<= 7e-16 relative against mpmath).
H_QUAD, T_QUAD = 1.0 / 20.0, 4.2
# g, g' by their series in sigma = 1 - xi^2 for |sigma| < SIG_G.
SIG_G = 0.3
N_GSER = 34


def _tanh_sinh_nodes():
    K = int(round(T_QUAD / H_QUAD))
    t = np.arange(-K, K + 1) * H_QUAD
    s = 0.5 * np.pi * np.sinh(t)
    u = 1.0 / (1.0 + np.exp(-2.0 * s))  # (1 + tanh s) / 2, accurate near 0
    w = H_QUAD * 0.5 * np.pi * np.cosh(t) / (2.0 * np.cosh(s) ** 2)
    keep = (u > 0) & (w > 0)
    return u[keep], w[keep]


U_QUAD, W_QUAD = _tanh_sinh_nodes()
N_QUAD = len(U_QUAD)


def _g_and_dg(xi, xp=np, unroll=False):
    """
    NFW g(x) = (1 - F(x)) / (x^2 - 1) and g'(x); series in sigma = 1 - x^2 for |sigma| < SIG_G.

    Under JAX the series is a rolled ``fori_loop`` unless ``unroll`` (the same values, bit for bit):
    unrolled it fuses and runs ~3x faster on a grid, but nested derivatives of it compile slowly.
    """
    sig = (1.0 - xi) * (1.0 + xi)
    sn = xp.clip(sig, -SIG_G, SIG_G)
    # g = sum_{k>=1} sigma^(k-1) / (2k + 1),  dg / dsigma = sum_{k>=2} (k - 1) sigma^(k-2) / (2k + 1)
    if xp is np or unroll:
        g = 0.0 * sn
        dgs = 0.0 * sn
        for k in range(N_GSER, 0, -1):
            g = g * sn + 1.0 / (2.0 * k + 1.0)
        for k in range(N_GSER, 1, -1):
            dgs = dgs * sn + (k - 1.0) / (2.0 * k + 1.0)
    else:
        # A rolled Horner loop: a smaller graph when the quadrature is differentiated to high
        # order, but slower to run (`_focus_fit_coefficients` and the JAX shear unroll it).
        import jax

        def horner(i, carry):
            g, dgs = carry
            k = N_GSER - i
            g = g * sn + 1.0 / (2.0 * k + 1.0)
            dgs = xp.where(k >= 2, dgs * sn + (k - 1.0) / (2.0 * k + 1.0), dgs)
            return g, dgs

        g, dgs = jax.lax.fori_loop(0, N_GSER, horner, (0.0 * sn, 0.0 * sn))
    xs = xp.where(xp.abs(sig) < SIG_G, 1.0, xi)
    xs = xp.where(
        xs < 1.0,
        xp.minimum(xs, math.sqrt(1 - SIG_G)),
        xp.maximum(xs, math.sqrt(1 + SIG_G)),
    )
    sgc = (1.0 - xs) * (1.0 + xs)
    sl = xp.sqrt(xp.abs(sgc))
    F_lo = xp.log((1.0 + sl) / xs) / sl  # arccosh(1 / x) / sqrt(1 - x^2), x < 1
    F_hi = xp.arctan(sl) / sl  # arccos(1 / x) / sqrt(x^2 - 1), x > 1
    F = xp.where(sgc > 0, F_lo, F_hi)
    gc = (1.0 - F) / (xs * xs - 1.0)
    dgc = (-(1.0 - xs * xs * F) / xs - 2.0 * xs * (1.0 - F)) / (xs * xs - 1.0) ** 2
    series = xp.abs(sig) < SIG_G
    return xp.where(series, g, gc), xp.where(series, -2.0 * xi * dgs, dgc)


def jacobian_quadrature(x1, x2, q, xp=np, unroll=False):
    """
    ``(J11, J12, J21, J22) = d(alpha_x1, alpha_x2) / d(x1, x2)`` of the unit profile from Keeton's
    1-D integrals (module docstring), with the fixed tanh-sinh rule. Regular at the foci; used for
    ``xi < XI_Q``. ``unroll`` is passed to `_g_and_dg`.
    """
    e2 = (1.0 - q) * (1.0 + q)
    u = xp.asarray(U_QUAD)
    wq = xp.asarray(W_QUAD)
    X1, X2, E2 = (v[..., None] for v in (x1, x2, e2 + 0.0 * x1))
    w = 1.0 - E2 * u
    xi = xp.sqrt(u * (X1 * X1 + X2 * X2 / w))
    g, dg = _g_and_dg(xi, xp=xp, unroll=unroll)
    kap = 2.0 * g
    dkap = dg / xi  # d kappa / d(xi^2)
    sw = xp.sqrt(w)
    J0 = (wq * kap / sw).sum(-1)
    J1 = (wq * kap / (w * sw)).sum(-1)
    uk = wq * u * dkap
    K0 = (uk / sw).sum(-1)
    K1 = (uk / (w * sw)).sum(-1)
    K2 = (uk / (w * w * sw)).sum(-1)
    q_ = q + 0.0 * x1
    j11 = 2.0 * q_ * x1 * x1 * K0 + q_ * J0
    j22 = 2.0 * q_ * x2 * x2 * K2 + q_ * J1
    j12 = 2.0 * q_ * x1 * x2 * K1
    return j11, j12, j12, j22


# Where ``NFW.shear_yx_2d_from`` (NumPy) replaces the Heyrovsky & Karamazov (2024) closed-form shear,
# evaluated on unclipped coordinates, by the quadrature shear: within SHEAR_R_FOCUS (r_s) of either
# focus, within SHEAR_XI_BAND of the homoeoid xi = 1 (where the closed form is also 0/0) and within
# SHEAR_R_CENTRE of the centre. Measured against the quadrature shear (itself within 1.1e-12 of a
# 40-digit mpmath evaluation of Keeton's integrals) for q = 0.2 to 0.99 on dense polar samplings, the
# closed form is worse than 1e-11 relative only within 0.044 r_s of a focus, |xi - 1| < 3e-4 and,
# for q ~ 0.8 - 0.9, at a few points within 5.4e-3 r_s of the centre (at most 6.7e-11); everywhere
# else, both axes included, it is within 1e-11. The radii below carry a margin of ~2x or more.
SHEAR_R_FOCUS = 0.08
SHEAR_XI_BAND = 1.0e-3
SHEAR_R_CENTRE = 1.0e-2


def shear_quadrature_region(x1, x2, q, xp=np):
    """
    Where the quadrature shear replaces the closed form in ``NFW.shear_yx_2d_from`` with NumPy:
    within ``SHEAR_R_FOCUS`` of either focus (+-e, 0), ``|xi - 1| < SHEAR_XI_BAND`` or within
    ``SHEAR_R_CENTRE`` of the centre (unit profile frame).
    """
    e = xp.sqrt((1.0 - q) * (1.0 + q))
    xi = xp.sqrt(x1 * x1 + (x2 / q) ** 2)
    focus = xp.hypot(xp.abs(x1) - e, x2) < SHEAR_R_FOCUS
    homoeoid = xp.abs(xi - 1.0) < SHEAR_XI_BAND
    centre = xp.hypot(x1, x2) < SHEAR_R_CENTRE
    return focus | homoeoid | centre


# Points per block when the quadrature shear is evaluated with NumPy (bounds the (points, N_QUAD)
# temporaries to a few MB).
SHEAR_BLOCK = 4096


def shear_frame_quadrature(x1, x2, q, xp=np):
    """
    ``(gamma_1, gamma_2)`` of the unit profile (kappa_s = 1, r_s = 1) in its own frame, the trace-free
    part of `jacobian_quadrature`: ``gamma_1 = (J11 - J22) / 2``, ``gamma_2 = J12``. Regular at the
    foci, where the Heyrovsky & Karamazov (2024) closed-form shear is a 0/0; used by
    ``NFW.shear_yx_2d_from`` in `shear_quadrature_region` (NumPy) and for ``xi < XI_Q`` (JAX). With
    NumPy the points are evaluated in blocks of ``SHEAR_BLOCK``; under JAX the series of
    `_g_and_dg` is unrolled.
    """
    if xp is np:
        x1, x2 = np.broadcast_arrays(
            np.asarray(x1, dtype=float), np.asarray(x2, dtype=float)
        )
        gamma_1 = np.empty(x1.shape)
        gamma_2 = np.empty(x1.shape)
        for start in range(0, x1.shape[0], SHEAR_BLOCK):
            block = slice(start, start + SHEAR_BLOCK)
            j11, j12, _, j22 = jacobian_quadrature(x1[block], x2[block], q, xp=np)
            gamma_1[block] = 0.5 * (j11 - j22)
            gamma_2[block] = j12
        return gamma_1, gamma_2
    j11, j12, _, j22 = jacobian_quadrature(x1, x2, q, xp=xp, unroll=True)
    return 0.5 * (j11 - j22), j12


# Next to a focus the Jacobian is a quartic polynomial in the offset from the focus, used within
# FOCUS_RADIUS(q) = min(TAYLOR_RADIUS, TAYLOR_RADIUS_Q2 q^2) e of it, the radius chosen for #819's
# cubic Taylor model (beyond it the autodiff error, ~1e-15 e / delta, is below ~1e-11). The
# polynomial is the least-squares fit, in coordinates scaled to that disk, to the quadrature
# Jacobian at FOCUS_FIT_NODES (a centre and three rings); measured against the quadrature
# Jacobian over the disk it is within ~7e-15 of |J| for 0.2 <= q < 1 (Lebesgue constant 2.8).
TAYLOR_RADIUS = 1.0e-3
TAYLOR_RADIUS_Q2 = 6.0e-3
FOCUS_FIT_DEGREE = 4


def _focus_fit_nodes():
    nodes = [(0.0, 0.0)]
    for radius, count, offset in ((0.45, 6, 0.5), (0.85, 10, 0.0), (1.0, 12, 0.25)):
        theta = 2.0 * np.pi * (np.arange(count) + offset) / count
        nodes += list(zip(radius * np.cos(theta), radius * np.sin(theta)))
    return np.array(nodes)


# The monomials (z1^a z2^b, a + b <= FOCUS_FIT_DEGREE) of the scaled offset z = d / FOCUS_RADIUS.
FOCUS_FIT_MONOMIALS = [
    (a, k - a) for k in range(FOCUS_FIT_DEGREE + 1) for a in range(k, -1, -1)
]
FOCUS_FIT_NODES = _focus_fit_nodes()
# Least-squares fit operator: monomial coefficients = FOCUS_FIT_OPERATOR @ (J at the nodes).
FOCUS_FIT_OPERATOR = np.linalg.pinv(
    np.stack(
        [
            FOCUS_FIT_NODES[:, 0] ** a * FOCUS_FIT_NODES[:, 1] ** b
            for a, b in FOCUS_FIT_MONOMIALS
        ],
        -1,
    )
)

_nfw_frame_jax = None


def _focus_fit_coefficients(q, e, radius):
    """
    The monomial coefficients, shape ``(len(FOCUS_FIT_MONOMIALS), 4)``, of the polynomial model of
    the Jacobian ``(J11, J12, J21, J22)`` about the focus ``(e, 0)`` in the scaled offset
    ``d / radius``: one vectorised `jacobian_quadrature` call at the ``FOCUS_FIT_NODES``, then a
    fixed linear map. ``q`` is a scalar, so this is evaluated once per call, not per grid point.

    #819 used the cubic Taylor polynomial from nested ``jax.jacfwd`` of the quadrature at the focus
    instead; that graph took ~13 s to compile even for first derivatives, and differentiating it
    again (second-order gradients, e.g. w.r.t. ``ell_comps`` of a magnification) took minutes. The
    fit has no nested derivatives, so its ``q`` derivative is one more pass through the quadrature.
    """
    import jax.numpy as jnp

    x1 = e + radius * jnp.asarray(FOCUS_FIT_NODES[:, 0])
    x2 = radius * jnp.asarray(FOCUS_FIT_NODES[:, 1])
    jac = jnp.stack(jacobian_quadrature(x1, x2, q, xp=jnp, unroll=True), -1)
    return jnp.asarray(FOCUS_FIT_OPERATOR) @ jac


def _focus_fit_jacobian(coefficients, z1, z2):
    """
    The polynomial model of `_focus_fit_coefficients` at scaled offsets ``(z1, z2)`` from the
    focus, as four arrays (J11, J12, J21, J22).
    """
    import jax.numpy as jnp

    # One stack and one matrix product (few, larger XLA ops), not a sum over monomials: the rule
    # is differentiated again for second derivatives, where the op count sets the cost.
    powers1, powers2 = [1.0 + 0.0 * z1], [1.0 + 0.0 * z2]
    for _ in range(FOCUS_FIT_DEGREE):
        powers1.append(powers1[-1] * z1)
        powers2.append(powers2[-1] * z2)
    monomials = jnp.stack([powers1[a] * powers2[b] for a, b in FOCUS_FIT_MONOMIALS], -1)
    entries = monomials @ coefficients
    return [entries[..., i] for i in range(4)]


def _build_nfw_frame_jax():
    import jax
    import jax.numpy as jnp

    def raw(x1, x2, q):
        return nfw_frame(x1, x2, q, xp=jnp)

    @jax.custom_jvp
    def frame(x1, x2, q):
        return raw(x1, x2, q)

    def frame_jvp(primals, tangents):
        # Zero tangents arrive as `SymbolicZero` (``symbolic_zeros=True``), so a position-only
        # derivative (``jacfwd`` w.r.t. the grid) does not trace the ``q`` tangent of the kernel and
        # a ``q``-only one skips the focus model: the rule is differentiated again for second
        # derivatives, where every unneeded tangent multiplies the graph.
        from jax.custom_derivatives import SymbolicZero

        x1, x2, q = primals
        t1, t2, tq = tangents
        x1, x2 = jnp.broadcast_arrays(x1, x2)
        has_t = not (isinstance(t1, SymbolicZero) and isinstance(t2, SymbolicZero))
        has_tq = not isinstance(tq, SymbolicZero)
        out = raw(x1, x2, q)
        if not (has_t or has_tq):
            return out, (jnp.zeros_like(out[0]), jnp.zeros_like(out[1]))
        t1 = jnp.zeros_like(x1) if isinstance(t1, SymbolicZero) else t1
        t2 = jnp.zeros_like(x1) if isinstance(t2, SymbolicZero) else t2
        t1 = jnp.broadcast_to(t1, x1.shape)
        t2 = jnp.broadcast_to(t2, x1.shape)

        e2 = (1.0 - q) * (1.0 + q)
        has_foci = e2 > 0
        e = jnp.sqrt(jnp.where(has_foci, e2, 0.25))

        centre = jnp.maximum(jnp.abs(x1), jnp.abs(x2)) < R_TINY
        radius = jnp.minimum(TAYLOR_RADIUS, TAYLOR_RADIUS_Q2 * q * q) * e
        near_plus = (jnp.hypot(x1 - e, x2) < radius) & has_foci
        near_minus = (jnp.hypot(x1 + e, x2) < radius) & has_foci
        near = near_plus | near_minus

        # Autodiff of the kernel: every tangent away from the foci (at (R_TINY, 0) at the centre),
        # and the q tangent next to them.
        a1 = jnp.where(centre, R_TINY, x1)
        a2 = jnp.where(centre, 0.0, x2)
        u1 = jnp.where(near, 0.0, t1)
        u2 = jnp.where(near, 0.0, t2)
        if has_t and has_tq:
            _, (ax_t, ay_t) = jax.jvp(raw, (a1, a2, q), (u1, u2, tq))
        elif has_t:
            _, (ax_t, ay_t) = jax.jvp(lambda b1, b2: raw(b1, b2, q), (a1, a2), (u1, u2))
        else:
            _, (ax_t, ay_t) = jax.jvp(lambda qq: raw(a1, a2, qq), (q,), (tq,))
            return out, (ax_t, ay_t)

        # Next to a focus: polynomial model of the Jacobian about (e, 0); J(-z) = J(z) for (-e, 0).
        qf = jnp.where(has_foci, q, 0.5**0.5)
        ef = jnp.sqrt((1.0 - qf) * (1.0 + qf))
        radius_f = jnp.minimum(TAYLOR_RADIUS, TAYLOR_RADIUS_Q2 * qf * qf) * ef
        coefficients = _focus_fit_coefficients(qf, ef, radius_f)
        d1 = jnp.where(near_plus, x1 - e, -(x1 + e))
        d2 = jnp.where(near_plus, x2, -x2)
        z1 = jnp.where(near, d1, 0.0) / radius_f
        z2 = jnp.where(near, d2, 0.0) / radius_f
        j11, j12, j21, j22 = _focus_fit_jacobian(coefficients, z1, z2)
        nx_t = j11 * t1 + j12 * t2
        ny_t = j21 * t1 + j22 * t2
        return out, (
            jnp.where(near, ax_t + nx_t, ax_t),
            jnp.where(near, ay_t + ny_t, ay_t),
        )

    frame.defjvp(frame_jvp, symbolic_zeros=True)

    return frame


def nfw_frame_jax(x1, x2, q):
    """
    ``nfw_frame`` under JAX (the same values, bit for bit) with the accurate position derivative of
    the module docstring, through a ``jax.custom_jvp``. JAX is imported on first use only.
    """
    global _nfw_frame_jax
    if _nfw_frame_jax is None:
        _nfw_frame_jax = _build_nfw_frame_jax()
    return _nfw_frame_jax(x1, x2, q)
