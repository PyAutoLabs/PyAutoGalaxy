"""
Solvers for the lensing fields of elliptical power-law multipoles of order m = 1, 3 and 4.

These are the numerical backends of
:class:`~autogalaxy.profiles.mass.total.power_law_multipole_elliptical.PowerLawMultipoleElliptical`.
The convergence of a multipole is a power law in the elliptical radius times a cosine in the eccentric
angle of the ellipse, and the deflections and potential follow from the Fourier series of its angular
part in the polar angle:

- ``OrdinaryFourierMultipole`` projects the angular source on a fixed grid and inverts the Laplacian
  one harmonic at a time;
- ``WeightedFourierMultipole`` factors a power of the ellipse's angular function out of the angular
  solution and solves a dense linear system for the Fourier series of what remains.

For the odd orders, the n = 1 harmonic is resonant at slope 2, where its radial solution becomes
logarithmic. Both solvers evaluate it with a kernel which is continuous through slope 2.

Everything here works in the frame of the ellipse (major axis along x, centre at the origin) and in
eplmp's units, where ``theta_E`` is the intermediate-axis Einstein radius, ``gamma`` is the slope and
``q`` is the axis ratio. NumPy is the default and JAX is used by passing ``xp=jnp``.

Derived from ``eplmp`` by Leon Roman Ecker, which is distributed under the following license:

MIT License

Copyright (c) 2026 Leon Roman Ecker

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from typing import NamedTuple

import numpy as np


class EPLEvaluation(NamedTuple):
    """
    The potential, deflections and Hessian of a multipole in the frame of its ellipse.

    A ``NamedTuple``, so it is a JAX pytree without registration.
    """

    potential: object
    alpha_x: object
    alpha_y: object
    f_xx: object
    f_xy: object
    f_yy: object


def _cartesian_hessian(rr, rp, pp, phi, xp):
    """Rotate the orthonormal polar Hessian into aligned Cartesian axes."""
    c, s = xp.cos(phi), xp.sin(phi)
    return (
        c * c * rr - 2 * c * s * rp + s * s * pp,
        c * s * (rr - pp) + (c * c - s * s) * rp,
        s * s * rr + 2 * c * s * rp + c * c * pp,
    )


def _trig_series(phi, start, cos_coef, sin_coef, xp):
    """Columns of sum_k C[k, j] cos(n_k*phi) + S[k, j] sin(n_k*phi), n_k = start + 2k.

    cos_coef and sin_coef have shape (count, J) with a static count; the result
    has shape (J, points). The series is Re(exp(i*start*phi) * sum_k
    (C_k - i*S_k) z**k) with z = exp(2i*phi) evaluated directly, summed by
    Horner's rule in complex arithmetic at the inputs' precision (complex128
    with fp64; complex64 if JAX x64 is disabled): no per-harmonic trig and no
    points x harmonics table. With |z| = 1 Horner is backward stable, so the rounding is
    bounded by ~count*eps*sum_k |C_k - i*S_k|. The imaginary part of any n=0 row drops out (sin 0 = 0).
    NumPy runs Horner as a loop; other backends (JAX) use a reversed lax.scan
    with the same arithmetic (partially unrolled), which is jit/vmap/derivative
    safe. Neither materializes the harmonics x points table, whose memory
    traffic is the dominant cost of the direct sum on a CPU.
    """
    coef = cos_coef - 1j * sin_coef
    z = xp.exp(2j * phi)
    if xp is np:
        total = np.zeros((coef.shape[1],) + z.shape, dtype=np.result_type(coef, z))
        for row in coef[::-1]:
            total = total * z + row[:, None]
    else:
        from jax import lax

        def step(total, row):
            return total * z + row[:, None], None

        initial = xp.zeros((coef.shape[1],) + z.shape, dtype=xp.result_type(coef, z))
        total, _ = lax.scan(step, initial, coef, reverse=True, unroll=8)
    if start:
        total = total * xp.exp(1j * start * phi)
    return total.real


def _exprel(z, xp):
    """expm1(z)/z with its value and derivatives continued through zero."""
    small = xp.abs(z) < 1.0e-4
    safe_z = xp.where(small, 1.0, z)
    series = 1.0 + z * (0.5 + z * (1.0 / 6.0 + z * (1.0 / 24.0 + z / 120.0)))
    return xp.where(small, series, xp.expm1(safe_z) / safe_z)


class OrdinaryFourierMultipole:
    """
    Ordinary Fourier solver for an elliptical multipole of order m = 1, 3 or 4.

    The amplitudes ``a_cos = k_m * cos(m * varphi_m)`` and ``a_sin = k_m * sin(m * varphi_m)`` refer to
    the eccentric angle of the ellipse, where ``k_m`` is called ``a_m`` in ``eplmp``. The truncation and projection grid are static, whereas every
    physical parameter may be traced by JAX. Slopes must satisfy 1 < gamma < 3.

    Parameters
    ----------
    truncation
        The highest harmonic of the polar angle which is kept. The default is not converged for every
        axis ratio and slope; the mass profile passes its own, higher default.
    projection_grid
        The number of angles used to project the source on the harmonics, at least 4 * (truncation + 1).
    r_min
        A numerical floor on the radius. The centre is singular and is not part of the physical domain.
    """

    def __init__(self, truncation=48, projection_grid=2048, r_min=1e-12):
        if not isinstance(truncation, (int, np.integer)) or truncation < 4:
            raise ValueError("truncation must be an integer >= 4.")
        if not isinstance(projection_grid, (int, np.integer)) or projection_grid < 4 * (
            truncation + 1
        ):
            raise ValueError("projection_grid must be an integer >= 4*(truncation+1).")
        if r_min <= 0:
            raise ValueError("r_min must be positive.")
        self.truncation = int(truncation)
        self.projection_grid = int(projection_grid)
        self.r_min = r_min

    def coefficients(self, *, m, q, gamma, a_cos, a_sin, xp=np):
        if m not in (1, 3, 4):
            raise ValueError("Only m=1,3,4 are supported.")
        if xp is np:
            if not np.isfinite(q) or not 0 < q <= 1:
                raise ValueError("q must satisfy 0 < q <= 1.")
            if not np.isfinite(gamma) or not 1 < gamma < 3:
                raise ValueError("gamma must satisfy 1 < gamma < 3.")
        n = xp.arange(0 if m == 4 else 1, self.truncation + 1, 2)
        phi = 2 * xp.pi * xp.arange(self.projection_grid) / self.projection_grid
        c, s = xp.cos(phi), xp.sin(phi)
        scale = xp.sqrt(q * c * c + s * s / q)
        varphi = xp.arctan2(s, q * c)
        weight = scale ** (1.0 - gamma)
        cos_spec = xp.fft.rfft(weight * xp.cos(m * varphi)) / self.projection_grid
        sin_spec = xp.fft.rfft(weight * xp.sin(m * varphi)) / self.projection_grid
        a = a_cos * xp.where(n == 0, 1.0, 2.0) * cos_spec[n].real
        b = -2.0 * a_sin * sin_spec[n].imag
        return n, a, b

    def _fields(
        self, x, y, *, m, q, gamma, theta_E, a_cos, a_sin, xp, with_hessian=False
    ):
        if xp is np and (not np.isfinite(theta_E) or theta_E <= 0):
            raise ValueError("theta_E must be positive and finite.")
        x, y = xp.broadcast_arrays(xp.asarray(x), xp.asarray(y))
        shape = x.shape
        r = xp.maximum(xp.hypot(x, y), self.r_min).reshape(-1)
        phi = xp.arctan2(y, x).reshape(-1)
        n, a, b = self.coefficients(
            m=m, q=q, gamma=gamma, a_cos=a_cos, a_sin=a_sin, xp=xp
        )
        beta = 3.0 - gamma
        start = 0 if m == 4 else 1
        den = beta * beta - n * n
        # The odd-mode n=1 resonance is excluded from the series and added below.
        regularized = (n == 1) if m in (1, 3) else xp.zeros_like(n, dtype=bool)
        safe_den = xp.where(regularized, 1.0, den)
        a_r = xp.where(regularized, 0.0, a / safe_den)
        b_r = xp.where(regularized, 0.0, b / safe_den)
        # Every non-resonant radial kernel is r**beta/den_n, so the power factors
        # out of the harmonic sum: series 0 is sum (a c_n + b s_n)/den_n, series 1
        # its phi-derivative sum n (b c_n - a s_n)/den_n and series 2 (Hessian
        # only) sum n**2 (a c_n + b s_n)/den_n.
        cos_cols, sin_cols = [a_r, n * b_r], [b_r, -n * a_r]
        if with_hessian:
            cos_cols.append(n * n * a_r)
            sin_cols.append(n * n * b_r)
        series = _trig_series(
            phi, start, xp.stack(cos_cols, axis=1), xp.stack(sin_cols, axis=1), xp
        )
        prefactor = theta_E ** (gamma - 1.0)
        r_beta1 = r ** (beta - 1.0)
        psi = prefactor * r**beta * series[0]
        alpha_r = prefactor * beta * r_beta1 * series[0]
        alpha_phi = prefactor * r_beta1 * series[1]
        if m in (1, 3):
            delta = beta - 1.0
            L = xp.log(r / theta_E)
            z = delta * L
            h = L * _exprel(z, xp)
            pref = theta_E**delta / (beta + 1.0)
            cos_phi, sin_phi = xp.cos(phi), xp.sin(phi)
            angular = a[0] * cos_phi + b[0] * sin_phi
            angular_p = -a[0] * sin_phi + b[0] * cos_phi
            psi = psi + prefactor * pref * r * h * angular
            alpha_r = alpha_r + prefactor * pref * (h + xp.exp(z)) * angular
            alpha_phi = alpha_phi + prefactor * pref * h * angular_p
        ax = alpha_r * xp.cos(phi) - alpha_phi * xp.sin(phi)
        ay = alpha_r * xp.sin(phi) + alpha_phi * xp.cos(phi)
        fields = (psi.reshape(shape), ax.reshape(shape), ay.reshape(shape))
        if not with_hessian:
            return fields
        # Closed forms of rr = g'', rp = (g/r)' and pp = g'/r - n**2 g/r**2 for
        # g = r**beta/den; the n=1 kernel's h terms cancel analytically in rp and
        # pp, leaving pref*exp(z)/r (no subtraction of nearly equal terms).
        r_beta2 = r ** (beta - 2.0)
        rr = prefactor * beta * (beta - 1.0) * r_beta2 * series[0]
        rp = prefactor * (beta - 1.0) * r_beta2 * series[1]
        pp = prefactor * r_beta2 * (beta * series[0] - series[2])
        if m in (1, 3):
            exp_r = pref * xp.exp(z) / r
            rr = rr + prefactor * beta * exp_r * angular
            rp = rp + prefactor * exp_r * angular_p
            pp = pp + prefactor * exp_r * angular
        hessian = _cartesian_hessian(rr, rp, pp, phi, xp)
        return fields + tuple(value.reshape(shape) for value in hessian)

    def evaluate(self, x, y, *, xp=np, **kwargs):
        return EPLEvaluation(*self._fields(x, y, xp=xp, with_hessian=True, **kwargs))

    def hessian(self, x, y, *, xp=np, **kwargs):
        result = self.evaluate(x, y, xp=xp, **kwargs)
        return result.f_xx, result.f_xy, result.f_xy, result.f_yy

    def potential(self, x, y, *, xp=np, **kwargs):
        return self._fields(x, y, xp=xp, **kwargs)[0]

    def deflection(self, x, y, *, xp=np, **kwargs):
        _, ax, ay = self._fields(x, y, xp=xp, **kwargs)
        return ax, ay

    def convergence(self, x, y, *, m, q, gamma, theta_E, a_cos, a_sin, xp=np):
        """Exact convergence; the potential approximates this at finite truncation."""
        x, y = xp.broadcast_arrays(xp.asarray(x), xp.asarray(y))
        radius = xp.maximum(xp.hypot(x, y), self.r_min)
        phi = xp.arctan2(y, x)
        c, s = xp.cos(phi), xp.sin(phi)
        scale = xp.sqrt(q * c * c + s * s / q)
        varphi = xp.arctan2(s, q * c)
        return (
            0.5
            * (theta_E / (radius * scale)) ** (gamma - 1.0)
            * (a_cos * xp.cos(m * varphi) + a_sin * xp.sin(m * varphi))
        )


def _weighted_fourier_matrix(n, *, beta, lam, eps, sine, xp):
    """Pentadiagonal matrix of the weighted Fourier series in closed form.

    With s = 1 - eps*cos(2t) the residual operator applied to a basis function
    cos(nt) or sin(nt) is a trigonometric polynomial of degree n+4, so its
    Fourier projection is exact: frequencies n and n+-2, n+-4 with the
    coefficients below, folded at zero (cos(-kt) = cos(kt), sin(-kt) = -sin(kt)).
    This equals the projection_grid quadrature of the same response to
    roundoff because projection_grid >= 4*(truncation+1) > 2*truncation+4
    (no aliasing). n is a static NumPy array; beta, lam, eps may be traced.
    """
    nf = n.astype(float)
    k2 = beta * beta - nf * nf
    e2 = eps * eps
    a0 = k2 * (1 + e2 / 2) + 2 * lam * (lam - 1) * e2 - 2 * lam * e2
    a2 = 2 * eps * (2 * lam - k2)
    a4 = k2 * e2 / 2 - 2 * lam * lam * e2
    diagonals = (
        (0, a0),
        (2, a2 / 2 + 2 * nf * lam * eps),
        (-2, a2 / 2 - 2 * nf * lam * eps),
        (4, a4 / 2 - nf * lam * e2),
        (-4, a4 / 2 + nf * lam * e2),
    )
    matrix = 0.0
    for shift, column in diagonals:
        frequency = n + shift
        fold = n[:, None] == np.abs(frequency)[None, :]
        pattern = fold * (np.sign(frequency)[None, :] if sine else 1.0)
        matrix = matrix + xp.asarray(pattern) * column[None, :]
    return matrix


class WeightedFourierMultipole(OrdinaryFourierMultipole):
    """
    Weighted Fourier series solver for an elliptical multipole of order m = 1, 3 or 4.

    The odd orders use a bordered solve which imposes a zero circular n = 1 coefficient on the angular
    solution. The removed harmonic is restored with the analytic radial kernel of the ordinary solver,
    which removes the singularity at gamma = 2 without switching algorithms. For m = 4 the scale-free
    convention of the ordinary solver is used (no added shear).

    The truncation counts weighted residual harmonics, not ordinary harmonics. The matrix is
    assembled in closed form (exact for any grid satisfying the constructor check), whereas the
    right-hand sides, the bordered constraint and the restored n = 1 amplitude are discretized on
    ``projection_grid``. Increase both to check convergence over a chosen prior domain.

    The parameters are those of ``OrdinaryFourierMultipole``.
    """

    def _sector_coefficients(self, *, m, q, gamma, sine, xp):
        """Weighted Fourier series of one sector: (coefficients, restored n=1 amplitude)."""
        start = 1 if m in (1, 3) else (2 if sine else 0)
        n = np.arange(start, self.truncation + 1, 2)
        sample = 2 * xp.pi * xp.arange(self.projection_grid) / self.projection_grid
        beta = 3 - gamma
        lam = (beta - m + 2) / 2
        nu = lam - 2
        eps = (1 - q * q) / (1 + q * q)
        s = 1 - eps * xp.cos(2 * sample)
        weight = np.where(n == 0, 1.0, 2.0)

        def project(values):
            """weight_n * mean(values * basis_n) over the grid, via one rfft."""
            spectrum = xp.fft.rfft(values) / self.projection_grid
            return weight * (-spectrum[n].imag if sine else spectrum[n].real)

        matrix = _weighted_fourier_matrix(n, beta=beta, lam=lam, eps=eps, sine=sine, xp=xp)
        scale = xp.sqrt(q * xp.cos(sample) ** 2 + xp.sin(sample) ** 2 / q)
        varphi = xp.arctan2(xp.sin(sample), q * xp.cos(sample))
        source = scale ** (1 - gamma) * (
            xp.sin(m * varphi) if sine else xp.cos(m * varphi)
        )
        rhs = project(source / s**nu)
        h1 = xp.asarray(0.0)
        if m in (1, 3):
            harmonic = xp.sin(sample) if sine else xp.cos(sample)
            h1 = 2 * xp.mean(source * harmonic)
            column = project(harmonic / s**nu)
            constraint = project(s**lam * harmonic)
            matrix = xp.concatenate(
                (
                    xp.concatenate((matrix, column[:, None]), axis=1),
                    xp.concatenate((constraint, xp.zeros(1)))[None, :],
                ),
                axis=0,
            )
            rhs = xp.concatenate((rhs, xp.zeros(1)))
            coeff = xp.linalg.solve(matrix, rhs)[:-1]
        else:
            coeff = xp.linalg.solve(matrix, rhs)
        return coeff, h1

    def _fields(
        self, x, y, *, m, q, gamma, theta_E, a_cos, a_sin, xp, with_hessian=False
    ):
        if m not in (1, 3, 4):
            raise ValueError("Only m=1,3,4 are supported.")
        if xp is np:
            if not np.isfinite(q) or not 0 < q <= 1:
                raise ValueError("q must satisfy 0 < q <= 1.")
            if not np.isfinite(gamma) or not 1 < gamma < 3:
                raise ValueError("gamma must satisfy 1 < gamma < 3.")
            if not np.isfinite(theta_E) or theta_E <= 0:
                raise ValueError("theta_E must be positive and finite.")
        x, y = xp.broadcast_arrays(xp.asarray(x), xp.asarray(y))
        shape = x.shape
        r = xp.maximum(xp.hypot(x, y), self.r_min).reshape(-1)
        phi = xp.arctan2(y, x).reshape(-1)
        start = 1 if m in (1, 3) else 0
        n = np.arange(start, self.truncation + 1, 2)
        coeff_c, hc = self._sector_coefficients(
            m=m, q=q, gamma=gamma, sine=False, xp=xp
        )
        coeff_s, hs = self._sector_coefficients(m=m, q=q, gamma=gamma, sine=True, xp=xp)
        if m == 4:  # the sine sector has no n=0 row
            coeff_s = xp.concatenate((xp.zeros_like(coeff_s[:1]), coeff_s))
        # Both sectors share lam, so the amplitudes fold into one angular series:
        # g = sum (a_cos c_n cos + a_sin s_n sin)(n*phi), with g' and g'' from
        # the n and -n**2 weighted rows, all summed in a single pass per point.
        cc, cs = a_cos * coeff_c, a_sin * coeff_s
        cos_cols, sin_cols = [cc, n * cs], [cs, -n * cc]
        if with_hessian:
            cos_cols.append(-(n * n) * cc)
            sin_cols.append(-(n * n) * cs)
        series = _trig_series(
            phi, start, xp.stack(cos_cols, axis=1), xp.stack(sin_cols, axis=1), xp
        )
        g, gp = series[0], series[1]
        beta = 3 - gamma
        lam = (beta - m + 2) / 2
        eps = (1 - q * q) / (1 + q * q)
        s = 1 - eps * xp.cos(2 * phi)
        sp = 2 * eps * xp.sin(2 * phi)
        f = s**lam * g
        fp = s**lam * gp + lam * s ** (lam - 1) * sp * g
        psi = r**beta * f
        ar = beta * r ** (beta - 1) * f
        ap = r ** (beta - 1) * fp
        if with_hessian:
            spp = 4 * eps * xp.cos(2 * phi)
            wpp = lam * (lam - 1) * s ** (lam - 2) * sp**2 + lam * s ** (lam - 1) * spp
            fpp = s**lam * series[2] + 2 * lam * s ** (lam - 1) * sp * gp + wpp * g
            rr = beta * (beta - 1) * r ** (beta - 2) * f
            rp = (beta - 1) * r ** (beta - 2) * fp
            pp = r ** (beta - 2) * (beta * f + fpp)
        if m in (1, 3):
            delta = beta - 1
            log_r = xp.log(r / theta_E)
            z = delta * log_r
            h = log_r * _exprel(z, xp)
            pref = theta_E**delta / (beta + 1)
            angular = a_cos * hc * xp.cos(phi) + a_sin * hs * xp.sin(phi)
            angular_p = -a_cos * hc * xp.sin(phi) + a_sin * hs * xp.cos(phi)
            psi = psi + pref * r * h * angular
            ar = ar + pref * (h + xp.exp(z)) * angular
            ap = ap + pref * h * angular_p
            if with_hessian:
                rr = rr + pref * beta * xp.exp(z) / r * angular
                rp = rp + pref * xp.exp(z) / r * angular_p
                pp = pp + pref * xp.exp(z) / r * angular
        norm = theta_E ** (gamma - 1)
        ax = norm * (ar * xp.cos(phi) - ap * xp.sin(phi))
        ay = norm * (ar * xp.sin(phi) + ap * xp.cos(phi))
        fields = ((norm * psi).reshape(shape), ax.reshape(shape), ay.reshape(shape))
        if not with_hessian:
            return fields
        hessian = _cartesian_hessian(rr, rp, pp, phi, xp)
        return fields + tuple((norm * value).reshape(shape) for value in hessian)
