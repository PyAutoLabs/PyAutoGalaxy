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

Stable form (``_n_stable``)
---------------------------
For ``xi < 1``, with ``s = sqrt(1 - xi^2)``, ``lambda = ln(xi / |z|) = (1/2) log1p(e^2 x2^2 / (q^2
|z|^2))``, ``Ds = s - q = (e^2 - xi^2) / (s + q)``, ``xi^2 - e^2 = (x1 - e)(x1 + e) + x2^2 / q^2`` and
``DPsi = ln(1 + s) / s - ln(1 + q) / q = [q log1p(Ds / (1 + q)) - Ds ln(1 + q)] / (q s)``,

    N = [ln(xi) Ds / (q s) + DPsi] A - i (e^2 x2 / q) ln(xi / (1 + q)) - q z (lambda + i f3)

holds exactly (substitute ``F = [ln(1 + s) - ln xi] / s`` and ``ln|z| = ln xi - lambda`` and use
``q^2 + e^2 = 1``). Every term is a factor that vanishes at both foci times a smooth one, each formed
from exactly computed small quantities, so ``N`` is accurate to a few ulp of its own size; ``z^2 -
e^2`` is formed as ``(z - e)(z + e)`` and the quotient taken by Smith's complex division. The same
form has no cancellation at the centre or as ``q -> 1`` (it reduces to the spherical ``h(x) / x``).
For ``s <= S_SW`` (``xi >= 0.995``, at least 0.015 r_s from a focus for ``q >= 0.2``) the plain ``N``
is used, with ``F`` from its series near ``xi = 1``. At the exact floating-point focus the limit

    alpha(+-e, 0) = +-(2 e / q) [ln((1 + q) / e) - q / (1 + q)]   along x1,   alpha_y = 0,

is used, and ``alpha = 0`` at ``z = 0``, each through a double ``where`` (every branch is evaluated on
safe inputs) so JAX derivatives stay finite. Measured against a 40-digit mpmath evaluation of
Keeton's (2001) 1-D integrals: a few ulp of ``|alpha|`` everywhere, foci and centre included.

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
quadrature 64x the cost of the former closed-form derivative. Instead the integrals and their
position derivatives to third order (nested ``jax.jacfwd``) are evaluated once per call at the focus
``(e, 0)``, where they depend on ``q`` only, and the Jacobian within
``min(TAYLOR_RADIUS, TAYLOR_RADIUS_Q2 q^2) e`` of either focus is that cubic Taylor polynomial (the
other focus by the symmetry ``alpha(-z) = -alpha(z)``, so ``J(-z) = J(z)``). Everywhere else the
position tangents are autodiff of the kernel; within ``R_TINY`` of the centre, where the Jacobian
diverges like ``ln(1 / r)``, the Jacobian at ``(R_TINY, 0)`` is returned. The ``q`` tangent (used by
``ell_comps`` gradients) is autodiff of the kernel everywhere, so it keeps the ~1e-16 e / delta
error within ``delta`` of a focus; it is finite.
The values are the kernel's, bit for bit.
"""

import math

import numpy as np

# Stable form for s = sqrt(1 - xi^2) > S_SW, plain closed form (with the F series) otherwise.
S_SW = 0.1
# F(xi) by its series in sigma = 1 - xi^2 for |sigma| < SIG_SER; N_SER terms (error < 0.1^26 / 53).
SIG_SER = 0.1
N_SER = 26


def _F_plain(xi, xp=np):
    """F(xi) for xi >= sqrt(1 - S_SW^2) (> 0.99): series near 1, arctanh / arctan otherwise."""
    sig = (1.0 - xi) * (1.0 + xi)
    sn = xp.clip(sig, -SIG_SER, SIG_SER)
    f = 1.0 / (2.0 * N_SER + 1.0)
    for k in range(N_SER - 1, -1, -1):
        f = f * sn + 1.0 / (2.0 * k + 1.0)
    sl = xp.sqrt(xp.maximum(sig, SIG_SER))
    f_lo = xp.arctanh(xp.minimum(sl, 1.0 - 1e-16)) / sl
    tg = xp.sqrt(xp.maximum(-sig, SIG_SER))
    f_hi = xp.arctan(tg) / tg
    return xp.where(xp.abs(sig) < SIG_SER, f, xp.where(sig > 0, f_lo, f_hi))


def _norm(x1, x2, xp=np):
    """
    |z|: the plain sqrt(x1^2 + x2^2) wherever x1^2 + x2^2 does not underflow, a scaled form below
    (the plain form underflows to 0 for |z| < ~1e-154).
    """
    r2 = x1 * x1 + x2 * x2
    m = xp.maximum(xp.abs(x1), xp.abs(x2))
    ms = xp.where(m > 0, m, 1.0)
    scaled = ms * xp.sqrt((x1 / ms) ** 2 + (x2 / ms) ** 2)
    return xp.where(r2 > 1e-290, xp.sqrt(xp.where(r2 > 1e-290, r2, 1.0)), scaled)


def _geometry(x1, x2, q, e2, xp=np):
    """|z|, lambda = ln(xi / |z|), xi and f3 (module docstring)."""
    r = _norm(x1, x2, xp=xp)
    u1, u2 = x1 / r, x2 / r
    lam = 0.5 * xp.log1p(e2 * u2 * u2 / (q * q))
    xi = r * xp.sqrt(1.0 + e2 * u2 * u2 / (q * q))
    f3 = xp.arctan(u1 * u2 * (e2 / (1.0 + q)) / (q * u1 * u1 + u2 * u2))
    return r, lam, xi, f3


def _n_stable(x1, x2, q, e2, e, xp=np):
    """(Re N, Im N) in the cancellation-free form, for s = sqrt(1 - xi^2) > S_SW."""
    r, lam, xi, f3 = _geometry(x1, x2, q, e2, xp=xp)
    lnxi = xp.log(r) + lam
    lq1 = xp.log1p(q)
    s = xp.sqrt((1.0 - xi) * (1.0 + xi))
    dxe = (x1 - e) * (x1 + e) + x2 * x2 / (q * q)  # xi^2 - e^2, accurate next to either focus
    ds = -dxe / (s + q)  # s - q
    dpsi = (q * xp.log1p(ds / (1.0 + q)) - ds * lq1) / (q * s)
    k = lnxi * ds / (q * s) + dpsi
    nr = k * q * q * x1 - q * (x1 * lam - x2 * f3)
    ni = k * x2 - (e2 * x2 / q) * (lnxi - lq1) - q * (x2 * lam + x1 * f3)
    return nr, ni


def _n_plain(x1, x2, q, e2, xp=np):
    """(Re N, Im N) of the closed form N = F(xi) A + q z [ln|z| - ln(1 + q) - i f3], for s <= S_SW."""
    r, lam, xi, f3 = _geometry(x1, x2, q, e2, xp=xp)
    F = _F_plain(xi, xp=xp)
    lr = xp.log(r) - xp.log1p(q)
    nr = q * q * x1 * F + q * (x1 * lr + x2 * f3)
    ni = x2 * F + q * (x2 * lr - x1 * f3)
    return nr, ni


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

    r0 = _norm(x1s, x2s, xp=xp)
    xi0 = r0 * xp.sqrt(1.0 + e2 * (x2s / r0) ** 2 / (q * q))
    stable = (1.0 - xi0) * (1.0 + xi0) > S_SW * S_SW

    # Each branch on its own safe inputs, so the unselected one has no NaN / inf (or NaN derivative).
    nr_s, ni_s = _n_stable(
        xp.where(stable, x1s, 0.05), xp.where(stable, x2s, 0.01), q, e2, e, xp=xp
    )
    nr_p, ni_p = _n_plain(
        xp.where(stable, 2.0, x1s), xp.where(stable, 1.0, x2s), q, e2, xp=xp
    )
    nr = xp.where(stable, nr_s, nr_p)
    ni = xp.where(stable, ni_s, ni_p)

    # N / ((z - e)(z + e)), by Smith's complex division.
    ar, ai = x1s - e, x2s
    br, bi = x1s + e, x2s
    dr = ar * br - ai * bi
    di = ar * bi + ai * br
    big = xp.abs(dr) >= xp.abs(di)
    t = xp.where(big, di / xp.where(big, dr, 1.0), dr / xp.where(big, 1.0, di))
    den = xp.where(big, dr + di * t, di + dr * t)
    wr = xp.where(big, nr + ni * t, nr * t + ni) / den
    wi = xp.where(big, ni - nr * t, ni * t - nr) / den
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
        # A rolled Horner loop: unrolled, the nested derivatives of `_focus_taylor_coefficients`
        # made a graph that took tens of seconds to compile.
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


# Next to a focus the Jacobian is a cubic Taylor polynomial about the focus, used within
# min(TAYLOR_RADIUS, TAYLOR_RADIUS_Q2 q^2) e of it. Measured against the quadrature Jacobian: the
# truncation error grows like (delta / e)^4 with a constant that grows as q falls (the factor
# (1 - e^2 u)^(-1/2) of the integrands nears a singularity at u = 1 as q -> 0), and the autodiff
# error outside like ~1e-15 e / delta; this radius keeps both below ~1e-11 for q >= 0.2.
TAYLOR_ORDER = 3
TAYLOR_RADIUS = 1.0e-3
TAYLOR_RADIUS_Q2 = 6.0e-3

_nfw_frame_jax = None


def _focus_taylor_coefficients(q, order):
    """
    The Jacobian at the focus (e, 0) and its position derivatives up to ``order``, from
    `jacobian_quadrature` (regular at the focus) and nested ``jax.jacfwd``. ``q`` is a scalar, so
    this is evaluated once per call, not per grid point.
    """
    import jax
    import jax.numpy as jnp

    e = jnp.sqrt((1.0 - q) * (1.0 + q))

    def jac(p):
        return jnp.stack(jacobian_quadrature(p[0], p[1], q, xp=jnp))

    focus = jnp.stack([e, jnp.zeros_like(e)])

    # One nested pass: each level carries every lower-order derivative as auxiliary output, so no
    # lower order is recomputed.
    def with_value_in_aux(f):
        def g(p):
            out, lower = f(p)
            return out, lower + (out,)

        return g

    derivative = lambda p: (jac(p), ())
    for _ in range(order):
        derivative = jax.jacfwd(with_value_in_aux(derivative), has_aux=True)
    highest, lower = derivative(focus)
    return list(lower) + [highest]


def _taylor_jacobian(coefficients, d1, d2):
    """
    ``sum_k D^k J [d, ..., d] / k!`` at offsets ``d = (d1, d2)`` from the focus, for the
    coefficients of `_focus_taylor_coefficients`, as four arrays (J11, J12, J21, J22).

    The symmetric derivative tensors are first reduced (scalar work) to the coefficients of the
    monomials ``d1^a d2^b``, ``T[0 (a times), 1 (b times)] / (a! b!)``; per point this is then a
    short polynomial, which is much faster under XLA than contracting the tensors per point.
    """
    entries = [0.0 * d1 + coefficients[0][i] for i in range(4)]
    for k, c in enumerate(coefficients[1:], start=1):
        for a in range(k + 1):
            b = k - a
            index = (slice(None),) + (0,) * a + (1,) * b
            monomial = d1**a * d2**b
            weight = c[index] / (math.factorial(a) * math.factorial(b))
            for i in range(4):
                entries[i] = entries[i] + weight[i] * monomial
    return entries


def _build_nfw_frame_jax():
    import jax
    import jax.numpy as jnp

    order = TAYLOR_ORDER

    def raw(x1, x2, q):
        return nfw_frame(x1, x2, q, xp=jnp)

    @jax.custom_jvp
    def frame(x1, x2, q):
        return raw(x1, x2, q)

    @frame.defjvp
    def frame_jvp(primals, tangents):
        x1, x2, q = primals
        t1, t2, tq = tangents
        x1, x2 = jnp.broadcast_arrays(x1, x2)
        t1 = jnp.broadcast_to(t1, x1.shape)
        t2 = jnp.broadcast_to(t2, x1.shape)
        out = raw(x1, x2, q)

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
        _, (ax_t, ay_t) = jax.jvp(raw, (a1, a2, q), (u1, u2, tq))

        # Next to a focus: Taylor model of the Jacobian about (e, 0); J(-z) = J(z) for (-e, 0).
        coefficients = _focus_taylor_coefficients(jnp.where(has_foci, q, 0.5 ** 0.5), order)
        d1 = jnp.where(near_plus, x1 - e, -(x1 + e))
        d2 = jnp.where(near_plus, x2, -x2)
        d1 = jnp.where(near, d1, 0.0)
        d2 = jnp.where(near, d2, 0.0)
        j11, j12, j21, j22 = _taylor_jacobian(coefficients, d1, d2)
        nx_t = j11 * t1 + j12 * t2
        ny_t = j21 * t1 + j22 * t2
        return out, (
            jnp.where(near, ax_t + nx_t, ax_t),
            jnp.where(near, ay_t + ny_t, ay_t),
        )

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
