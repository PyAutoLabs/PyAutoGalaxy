"""
JAX gradients with respect to `ell_comps` of the MGE and Gaussian mass profiles, at and near
`ell_comps = (0, 0)` (PyAutoGalaxy#860).

The elliptical Faddeeva form is evaluated at an axis ratio of at most 0.9999, that is
|ell_comps| of at least 5e-5. For rounder profiles the ellipse was held at that size while its
position angle still followed `ell_comps`, so the gradient was too large by 5e-5 / |ell_comps|:
a factor of 5000 at (0, 0), where `convert._nudge_off_origin` sets |ell_comps| = 1e-8.

Profiles whose widths are defined along the major or minor axis have a term in |ell_comps|, so
they are not differentiable at exactly (0, 0). The gradient there is the limit along positive
`ell_comps[1]`, as for the elliptical `NFW`.
"""

import importlib.util

import numpy as np
import pytest

import autogalaxy as ag

pytestmark = [
    pytest.mark.skipif(importlib.util.find_spec("jax") is None, reason="requires jax"),
    pytest.mark.usefixtures("fast_jax_compiles"),
]

POINTS = np.array([[0.3, 1.1], [-0.7, 0.4], [0.02, -0.03], [2.4, -1.8]])

# Far outside the compact profiles, where the deflection depends on `ell_comps` only weakly and
# an error in their mass would dominate it.
POINTS_DEFLECTIONS = np.concatenate([POINTS, [[12.0, -9.0]]])

ELL_COMPS = np.array(
    [
        [0.0, 0.0],
        [-6.0e-8, 8.0e-8],
        [1.0e-5, 1.0e-5],
        [0.0, -4.9e-5],
        [5.1e-5, 0.0],
    ]
)


def _gnfw(inner_slope):
    return lambda e: ag.mp.gNFW(
        ell_comps=e, kappa_s=0.2, inner_slope=inner_slope, scale_radius=10.0
    )


def _gaussian(e):
    return ag.mp.Gaussian(ell_comps=e, intensity=1.0, sigma=0.8)


def _dpie_potential(e):
    return ag.mp.dPIEPotential(ell_comps=e, ra=0.1, rs=2.0, b0=1.3)


PROFILES = [
    pytest.param(_gnfw(0.5), id="gNFW_0.5"),
    pytest.param(_gnfw(1.0), id="gNFW_1.0"),
    pytest.param(_gnfw(1.4), id="gNFW_1.4"),
    pytest.param(_gnfw(1.9), id="gNFW_1.9"),
    pytest.param(
        lambda e: ag.mp.cNFW(
            ell_comps=e, kappa_s=0.2, scale_radius=10.0, core_radius=0.5
        ),
        id="cNFW",
    ),
    pytest.param(
        lambda e: ag.mp.gNFWApertureMass(
            ell_comps=e,
            mass_ap=3.0,
            theta_ap=1.0,
            inner_slope=1.4,
            scale_radius=10.0,
        ),
        id="gNFWApertureMass",
    ),
    pytest.param(_gaussian, id="Gaussian"),
]


def _jax_jacobians_from(profile_fn, quantity, points, ell_comps, mode="forward"):
    """The Jacobians of `quantity` with respect to `ell_comps`, one for each row of `ell_comps`."""
    import jax
    import jax.numpy as jnp

    with jax.enable_x64(True):
        grid = ag.Grid2DIrregular(points)

        def func(e):
            profile = profile_fn((e[0], e[1]))
            return jnp.asarray(getattr(profile, quantity)(grid=grid, xp=jnp).array)

        jacobian = jax.jit({"forward": jax.jacfwd, "reverse": jax.jacrev}[mode](func))

        return np.stack([np.asarray(jacobian(jnp.asarray(e))) for e in ell_comps])


def _reference_jacobian_from(profile_fn, quantity, points, ell_comps):
    """
    The Jacobian at `ell_comps`, from NumPy values at |ell_comps| >= 9e-4 only.

    Central differences at distances of 1e-3, 2e-3 and 3e-3 from (0, 0), in the direction of
    `ell_comps`, are extrapolated quadratically to |ell_comps|. Every quantity is smooth along
    such a ray. The direction of (0, 0) is that of positive `ell_comps[1]`.
    """
    grid = ag.Grid2DIrregular(points)

    def func(e):
        profile = profile_fn((float(e[0]), float(e[1])))
        return np.asarray(getattr(profile, quantity)(grid=grid).array)

    def central(e, step=1.0e-4):
        return np.stack(
            [
                (
                    8.0 * (func(e + step * d) - func(e - step * d))
                    - (func(e + 2.0 * step * d) - func(e - 2.0 * step * d))
                )
                / (12.0 * step)
                for d in np.eye(2)
            ],
            axis=-1,
        )

    magnitude = np.hypot(*ell_comps)
    direction = ell_comps / magnitude if magnitude > 0.0 else np.array([0.0, 1.0])

    j_1, j_2, j_3 = (central(s * direction) for s in (1.0e-3, 2.0e-3, 3.0e-3))
    s = magnitude / 1.0e-3

    return (
        0.5 * (s - 2.0) * (s - 3.0) * j_1
        - (s - 1.0) * (s - 3.0) * j_2
        + 0.5 * (s - 1.0) * (s - 2.0) * j_3
    )


def _assert_jacobians(profile_fn, quantity, points, rel, modes=("forward",)):
    """Compares at each grid point, relative to the largest element of its Jacobian."""
    references = [
        _reference_jacobian_from(profile_fn, quantity, points, e) for e in ELL_COMPS
    ]

    for mode in modes:
        jacobians = _jax_jacobians_from(
            profile_fn, quantity, points, ELL_COMPS, mode=mode
        )

        assert np.all(np.isfinite(jacobians))

        for ell_comps, jacobian, reference in zip(ELL_COMPS, jacobians, references):
            for point, j, r in zip(points, jacobian, reference):
                assert j == pytest.approx(
                    r, rel=0.0, abs=rel * np.abs(r).max()
                ), f"{mode}, ell_comps={ell_comps}, point={point}"


@pytest.mark.parametrize("profile_fn", PROFILES)
def test__deflections__ell_comps_gradient_at_and_near_zero(profile_fn):
    _assert_jacobians(
        profile_fn, "deflections_yx_2d_from", points=POINTS_DEFLECTIONS, rel=2.0e-4
    )


@pytest.mark.parametrize(
    "profile_fn",
    [
        pytest.param(_gnfw(1.4), id="gNFW_1.4"),
        pytest.param(_gaussian, id="Gaussian"),
    ],
)
def test__deflections__reverse_mode_ell_comps_gradient_at_and_near_zero(profile_fn):
    _assert_jacobians(
        profile_fn,
        "deflections_yx_2d_from",
        points=POINTS_DEFLECTIONS,
        rel=2.0e-4,
        modes=("reverse",),
    )


@pytest.mark.parametrize(
    "profile_fn, quantity",
    [
        pytest.param(_gaussian, "convergence_2d_from", id="Gaussian_convergence"),
        pytest.param(_gaussian, "potential_2d_from", id="Gaussian_potential"),
        pytest.param(_gnfw(1.4), "potential_2d_from", id="gNFW_potential"),
        pytest.param(
            _dpie_potential, "potential_2d_from", id="dPIEPotential_potential"
        ),
    ],
)
def test__convergence_and_potential__ell_comps_gradient_at_and_near_zero(
    profile_fn, quantity
):
    _assert_jacobians(profile_fn, quantity, points=POINTS, rel=5.0e-4)


def test__gaussian_deflections__match_direct_quadrature():
    """
    An independent check: the deflections of a Gaussian from the standard integral over its
    elliptical isodensity contours, which is regular at an axis ratio of 1 and needs no clamp.
    """
    import jax
    import jax.numpy as jnp

    nodes, weights = np.polynomial.legendre.leggauss(200)
    s, weights = 0.5 * (nodes + 1.0), 0.5 * weights
    points = POINTS

    def quadrature_from(e):
        magnitude = np.hypot(*e)
        q = (1.0 - magnitude) / (1.0 + magnitude)
        angle = 0.5 * np.arctan2(e[0], e[1])
        cos, sin = np.cos(angle), np.sin(angle)
        y, x = points[:, 0], points[:, 1]
        x_frame, y_frame = cos * x + sin * y, -sin * x + cos * y

        u = s[None, :] ** 2.0
        d = 1.0 - (1.0 - q**2.0) * u
        radii_squared = u * (x_frame[:, None] ** 2.0 + y_frame[:, None] ** 2.0 / d)
        integrand = 2.0 * s * weights * np.exp(-0.5 * q**2.0 * radii_squared / 0.8**2.0)

        a_x = q * x_frame * np.sum(integrand / d**0.5, axis=1)
        a_y = q * y_frame * np.sum(integrand / d**1.5, axis=1)

        return np.stack([sin * a_x + cos * a_y, cos * a_x - sin * a_y], axis=-1)

    with jax.enable_x64(True):
        grid = ag.Grid2DIrregular(points)

        def deflections_from(e):
            return jnp.asarray(
                _gaussian((e[0], e[1])).deflections_yx_2d_from(grid=grid, xp=jnp).array
            )

        deflections = jax.jit(jax.vmap(deflections_from))(jnp.asarray(ELL_COMPS))

        gradient_at_zero = np.asarray(
            jax.jit(jax.jacfwd(deflections_from))(jnp.zeros(2))
        )

    for ell_comps, deflection in zip(ELL_COMPS, np.asarray(deflections)):
        assert deflection == pytest.approx(quadrature_from(ell_comps), rel=1.0e-7)

    h = 1.0e-3
    e_0, e_1 = np.eye(2)

    def central_from(step):
        return (quadrature_from(step * e_0) - quadrature_from(-step * e_0)) / (
            2.0 * step
        )

    # Central in `ell_comps[0]`, with the first-order error of its e |e| term removed, and
    # one-sided in `ell_comps[1]`.
    reference = np.stack(
        [
            2.0 * central_from(h) - central_from(2.0 * h),
            (
                -11.0 * quadrature_from(0.0 * e_1)
                + 18.0 * quadrature_from(h * e_1)
                - 9.0 * quadrature_from(2.0 * h * e_1)
                + 2.0 * quadrature_from(3.0 * h * e_1)
            )
            / (6.0 * h),
        ],
        axis=-1,
    )

    assert gradient_at_zero == pytest.approx(reference, rel=2.0e-4, abs=2.0e-5)


def test__gnfw_with_inner_slope_one__gradient_at_zero_is_that_of_the_nfw():
    ell_comps = np.zeros((1, 2))

    # At the points of the tests above, so the compiled program is in JAX's cache.
    gnfw = _jax_jacobians_from(
        _gnfw(1.0), "deflections_yx_2d_from", POINTS_DEFLECTIONS, ell_comps
    )[:, : len(POINTS)]
    nfw = _jax_jacobians_from(
        lambda e: ag.mp.NFW(ell_comps=e, kappa_s=0.2, scale_radius=10.0),
        "deflections_yx_2d_from",
        POINTS,
        ell_comps,
    )

    assert gnfw == pytest.approx(nfw, rel=1.0e-3)


@pytest.mark.parametrize(
    "profile_from", [_gnfw(1.0), _gaussian], ids=["gNFW", "Gaussian"]
)
def test__potential_outside_jit__does_not_compile_on_every_call(profile_from, caplog):
    """
    A `jax.lax.scan` outside `jax.jit` is compiled again for every call, and JAX keeps each program in memory.
    """
    import jax
    import jax.numpy as jnp

    profile = profile_from((0.1, 0.2))
    grid = ag.Grid2DIrregular(jnp.asarray(POINTS))

    first = np.array(profile.potential_2d_from(grid=grid, xp=jnp))

    with jax.log_compiles(), caplog.at_level("WARNING"):
        second = np.array(profile.potential_2d_from(grid=grid, xp=jnp))

    compiled = [r.getMessage() for r in caplog.records if "compil" in r.getMessage()]

    assert compiled == []
    assert second == pytest.approx(first, rel=1.0e-12)
