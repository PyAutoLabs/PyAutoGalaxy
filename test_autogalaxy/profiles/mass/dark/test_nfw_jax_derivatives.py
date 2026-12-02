"""
Second-order JAX derivatives of the elliptical ``NFW`` deflections (``nfw_elliptical_util``).

The position derivative of ``nfw_frame_jax`` is a ``jax.custom_jvp`` whose rule is differentiated
again by any gradient of a quantity that already uses ``jacfwd`` of the deflections (magnifications,
critical curves). Its first version took nested ``jax.jacfwd`` of the Jacobian quadrature at the
focus, so the second-order graph was ~20x the pre-#820 compile time; these tests guard its size and
check the second derivatives against finite differences of the (accurate) first derivatives.
"""

import importlib.util
import math

import numpy as np
import pytest

import autogalaxy as ag

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("jax") is None, reason="requires jax"
)


def _alpha(point, kappa_s, ell_comps_1):
    import jax.numpy as jnp

    profile = ag.mp.NFW(
        centre=(0.0, 0.0),
        ell_comps=(0.0, ell_comps_1),
        kappa_s=kappa_s,
        scale_radius=3.0,
    )
    grid = ag.Grid2DIrregular(values=point[None, :])
    return profile.deflections_yx_2d_from(grid=grid, xp=jnp).array[0]


def _inverse_magnification_sum(points):
    import jax
    import jax.numpy as jnp

    def f(kappa_s, ell_comps_1):
        jac = jax.vmap(lambda p: jax.jacfwd(_alpha)(p, kappa_s, ell_comps_1))(points)
        det = (1 - jac[:, 0, 0]) * (1 - jac[:, 1, 1]) - jac[:, 0, 1] * jac[:, 1, 0]
        return jnp.sum(1.0 / det)

    return f


def _equation_count(jaxpr):
    """Equations of a jaxpr, including those of every sub-jaxpr (loops, custom rules, pjit)."""
    from jax.extend.core import ClosedJaxpr, Jaxpr

    count = 0
    for eqn in jaxpr.eqns:
        count += 1
        for value in eqn.params.values():
            for sub in value if isinstance(value, (tuple, list)) else (value,):
                if isinstance(sub, ClosedJaxpr):
                    count += _equation_count(sub.jaxpr)
                elif isinstance(sub, Jaxpr):
                    count += _equation_count(sub)
    return count


def test__second_order_gradient_graph_stays_small():
    """
    The jaxpr of grad (w.r.t. kappa_s and ell_comps) of a sum of inverse magnifications has 5657
    equations with the fitted focus model and the shared-geometry kernel, against 7831 with the
    fitted model on #820's kernel, 24841 with #820's nested-jacfwd Taylor coefficients (~110 s to
    compile on the benchmark of the fix) and 3261 before #820.
    """
    import jax
    import jax.numpy as jnp

    with jax.enable_x64(True):
        points = jnp.asarray([[0.3, 1.2], [-2.0, 0.5]])
        f = _inverse_magnification_sum(points)
        jaxpr = jax.make_jaxpr(jax.grad(f, argnums=(0, 1)))(
            jnp.float64(0.2), jnp.float64(0.25)
        )

    assert _equation_count(jaxpr.jaxpr) < 7000


def test__frame_second_derivatives_match_finite_differences_of_quadrature():
    """
    d^2 alpha / dx^2 and d^2 alpha / dx dq of the unit-frame kernel (``jax.hessian`` / ``jax.jacfwd``
    of its custom-jvp Jacobian), at the focus, inside and just outside the polynomial-model disk
    about it and at generic points, against central differences of the quadrature Jacobian.
    """
    import jax
    import jax.numpy as jnp

    from autogalaxy.profiles.mass.dark import nfw_elliptical_util as util

    def alpha(p, q):
        return jnp.stack(util.nfw_frame_jax(p[0], p[1], q))

    def reference(p, q):
        return np.array(util.jacobian_quadrature(p[0], p[1], q)).reshape(2, 2)

    with jax.enable_x64(True):
        hess = jax.jit(jax.hessian(alpha))
        dq_jac = jax.jit(jax.jacfwd(jax.jacfwd(alpha), argnums=1))
        for q in (0.2, 0.6, 0.95):
            e = math.sqrt((1.0 - q) * (1.0 + q))
            radius = min(util.TAYLOR_RADIUS, util.TAYLOR_RADIUS_Q2 * q * q) * e
            for d, theta in (
                (0.0, 0.0),
                (0.4 * radius, 1.0),
                (2.0 * radius, 2.5),
                (0.3, 0.8),
                (0.7, 2.0),
            ):
                p = np.array([e + d * math.cos(theta), d * math.sin(theta)])
                h = 1e-2 * min(radius, d) if d > 0 else 1e-2 * radius
                fd = np.stack(
                    [
                        (reference(p + h * v, q) - reference(p - h * v, q)) / (2 * h)
                        for v in np.eye(2)
                    ],
                    -1,
                )
                np.testing.assert_allclose(
                    np.asarray(hess(jnp.asarray(p), q)),
                    fd,
                    rtol=0.0,
                    atol=1e-6 * np.abs(fd).max(),
                )
                hq = 1e-6
                fd_q = (reference(p, q + hq) - reference(p, q - hq)) / (2 * hq)
                np.testing.assert_allclose(
                    np.asarray(dq_jac(jnp.asarray(p), q)),
                    fd_q,
                    rtol=0.0,
                    atol=1e-6 * np.abs(fd_q).max(),
                )
