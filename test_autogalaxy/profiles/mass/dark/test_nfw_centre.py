"""
Convergence and shear of the NFW next to its centre (PyAutoGalaxy#837).

Both diverge like ln(1 / r) at the centre. Each coordinate used to be clipped at 1e-6 r_s, so within
1e-6 r_s of the centre ``convergence_2d_from`` and ``shear_yx_2d_from`` returned the value at
(1e-6, 1e-6) r_s: 5 % wrong at 1e-6 r_s and over 50 % wrong at 1e-12 r_s. Only points within
``CENTRE_FLOOR`` (1e-15) r_s of the centre are now moved.

Elliptical profiles are checked against the Jacobian of their deflections (``jax.jacfwd``; the
deflections agree with mpmath references to 1e-14): ``kappa = (dα_y/dy + dα_x/dx) / 2``,
``gamma_1 = (dα_x/dx - dα_y/dy) / 2``, ``gamma_2 = (dα_y/dx + dα_x/dy) / 2``. The spherical profile
is checked against pinned 50-digit mpmath values of ``kappa`` and ``gamma = kappa_mean - kappa``.
"""

import importlib.util

import numpy as np
import pytest

import autogalaxy as ag
from autogalaxy.profiles.mass.dark.nfw import CENTRE_FLOOR

requires_jax = pytest.mark.skipif(
    importlib.util.find_spec("jax") is None, reason="requires jax"
)

RADII = (1e-12, 1e-9, 1e-6, 1e-4)  # units of r_s
ANGLES = (0.0, 0.3, 1.2, 0.5 * np.pi)  # 0 and pi/2: exactly on the profile's axes
RTOL = 1e-10

# Spherical NFW, kappa_s = 1: (r / r_s, kappa, |gamma|), mpmath at 50 digits.
SPHERICAL_REFERENCE = (
    (1e-12, 54.648336592976987, 1.0),
    (1e-9, 40.832826035012713, 0.99999999999999997),
    (1e-6, 27.017315477089465, 0.99999999997986201),
    (1e-4, 17.806975377176886, 0.99999986769768445),
    (0.5, 1.3885119802717139, 0.76185012344031937),
    (2.0, 0.26360014128128492, 0.34099964679678769),
)


def _backends():
    return [
        pytest.param("numpy", id="numpy"),
        pytest.param("jax", id="jax", marks=requires_jax),
    ]


def _kappa_and_shear(profile, points, backend):
    grid = ag.Grid2DIrregular(values=points)
    if backend == "numpy":
        return (
            np.asarray(profile.convergence_2d_from(grid=grid)),
            np.asarray(profile.shear_yx_2d_from(grid=grid)),
        )

    import jax
    import jax.numpy as jnp

    with jax.enable_x64(True):
        return (
            np.asarray(profile.convergence_2d_from(grid=grid, xp=jnp)),
            np.asarray(profile.shear_yx_2d_from(grid=grid, xp=jnp)),
        )


def _from_deflection_jacobian(profile, points):
    """(kappa, (gamma_2, gamma_1)) from jax.jacfwd of the deflections, as the library orders the shear."""
    import jax
    import jax.numpy as jnp

    with jax.enable_x64(True):

        def alpha(p):
            return profile.deflections_yx_2d_from(
                grid=ag.Grid2DIrregular(p[None]), xp=jnp
            ).array[0]

        J = np.asarray(jax.vmap(jax.jacfwd(alpha))(jnp.asarray(points)))
    # rows (alpha_y, alpha_x), columns (y, x)
    kappa = 0.5 * (J[:, 0, 0] + J[:, 1, 1])
    gamma_1 = 0.5 * (J[:, 1, 1] - J[:, 0, 0])
    gamma_2 = 0.5 * (J[:, 0, 1] + J[:, 1, 0])
    return kappa, np.stack([gamma_2, gamma_1], axis=1)


def _points_around(profile, angle_offset=0.0):
    """Points at RADII x ANGLES (angles in the profile frame) about the profile's centre, in arc-seconds."""
    phi = np.deg2rad(profile.angle()) if hasattr(profile, "angle") else 0.0
    rs = profile.scale_radius
    cy, cx = profile.centre
    pts = []
    for r in RADII:
        for t in ANGLES:
            a = t + phi + angle_offset
            pts.append((cy + r * rs * np.sin(a), cx + r * rs * np.cos(a)))
    return np.array(pts)


def _assert_close(value, reference, rtol):
    value, reference = np.asarray(value), np.asarray(reference)
    scale = (
        np.max(np.abs(reference), axis=-1) if reference.ndim > 1 else np.abs(reference)
    )
    err = np.abs(value - reference)
    err = np.max(err, axis=-1) if err.ndim > 1 else err
    assert np.all(np.isfinite(value))
    assert np.max(err / scale) < rtol


@requires_jax
@pytest.mark.parametrize("backend", _backends())
@pytest.mark.parametrize("axis_ratio", [0.2, 0.5, 0.99])
def test__elliptical_nfw__matches_deflection_jacobian_near_centre(axis_ratio, backend):
    profile = ag.mp.NFW(
        centre=(0.1, -0.2),
        ell_comps=ag.convert.ell_comps_from(axis_ratio=axis_ratio, angle=30.0),
        kappa_s=0.2,
        scale_radius=3.0,
    )
    points = _points_around(profile)

    kappa, shear = _kappa_and_shear(profile, points, backend)
    kappa_ref, shear_ref = _from_deflection_jacobian(profile, points)

    _assert_close(kappa, kappa_ref, RTOL)
    _assert_close(shear, shear_ref, RTOL)


@pytest.mark.parametrize("backend", _backends())
def test__spherical_nfw__matches_mpmath_reference(backend):
    profile = ag.mp.NFWSph(centre=(0.0, 0.0), kappa_s=1.0, scale_radius=1.0)
    points, kappa_ref, gamma_ref = [], [], []
    for r, kappa, gamma in SPHERICAL_REFERENCE:
        # exactly on both axes, and off them
        for y, x in ((0.0, r), (r, 0.0), (0.0, -r), (0.6 * r, 0.8 * r)):
            points.append((y, x))
            kappa_ref.append(kappa)
            gamma_ref.append(gamma)

    kappa, shear = _kappa_and_shear(profile, np.array(points), backend)

    _assert_close(kappa, kappa_ref, RTOL)
    _assert_close(np.hypot(shear[:, 0], shear[:, 1]), gamma_ref, RTOL)


@requires_jax
@pytest.mark.parametrize(
    "profile",
    [
        ag.mp.NFWMCRLudlow(
            centre=(0.0, 0.0),
            ell_comps=(0.0, 0.25),
            mass_at_200=1.0e12,
            redshift_object=0.6,
            redshift_source=2.5,
        ),
        ag.mp.NFWMCRScatterLudlow(
            centre=(0.0, 0.0),
            ell_comps=(0.1, 0.2),
            mass_at_200=1.0e12,
            scatter_sigma=1.0,
            redshift_object=0.6,
            redshift_source=2.5,
        ),
    ],
    ids=["NFWMCRLudlow", "NFWMCRScatterLudlow"],
)
def test__nfw_mcr_profiles__inherit_the_centre_fix(profile):
    points = _points_around(profile)

    kappa, shear = _kappa_and_shear(profile, points, "numpy")
    kappa_ref, shear_ref = _from_deflection_jacobian(profile, points)

    _assert_close(kappa, kappa_ref, RTOL)
    _assert_close(shear, shear_ref, RTOL)


@pytest.mark.parametrize("backend", _backends())
@pytest.mark.parametrize(
    "profile",
    [
        ag.mp.NFW(
            centre=(0.1, -0.2), ell_comps=(0.1, 0.3), kappa_s=0.2, scale_radius=3.0
        ),
        ag.mp.NFWSph(centre=(0.1, -0.2), kappa_s=0.2, scale_radius=3.0),
    ],
    ids=["NFW", "NFWSph"],
)
def test__within_the_floor_every_point_returns_the_centre_value(profile, backend):
    """Points closer than CENTRE_FLOOR r_s to the centre (any direction) all take the value at
    (CENTRE_FLOOR, 0) in the profile frame; it is finite and the same for the exact centre.
    """
    d = 0.5 * CENTRE_FLOOR * profile.scale_radius
    cy, cx = profile.centre
    points = np.array(
        [(cy, cx), (cy + d, cx), (cy, cx - d), (cy + 0.6 * d, cx + 0.8 * d)]
    )
    kappa, shear = _kappa_and_shear(profile, points, backend)

    assert np.all(np.isfinite(kappa)) and np.all(np.isfinite(shear))
    np.testing.assert_allclose(kappa, kappa[0], rtol=1e-12)
    np.testing.assert_allclose(shear, np.tile(shear[0], (4, 1)), rtol=1e-12)


@requires_jax
def test__gradients_at_and_next_to_the_centre_are_finite():
    import jax
    import jax.numpy as jnp

    profile = ag.mp.NFW(
        centre=(0.1, -0.2), ell_comps=(0.1, 0.3), kappa_s=0.2, scale_radius=3.0
    )

    with jax.enable_x64(True):

        def kappa(p):
            return profile.convergence_2d_from(
                grid=ag.Grid2DIrregular(p[None]), xp=jnp
            ).array[0]

        def shear_y(p):
            return profile.shear_yx_2d_from(
                grid=ag.Grid2DIrregular(p[None]), xp=jnp
            ).array[0, 0]

        centre = jnp.array(profile.centre)
        for p in (centre, centre + 1e-17, centre + jnp.array([0.0, 3e-9])):
            assert np.all(np.isfinite(np.asarray(jax.grad(kappa)(p))))
            assert np.all(np.isfinite(np.asarray(jax.grad(shear_y)(p))))
