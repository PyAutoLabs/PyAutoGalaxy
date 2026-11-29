"""
Accuracy of mass profile deflections next to, and at, their own centre (PyAutoGalaxy#769 phase 2).

``test_centre_behaviour.py`` checks that every profile is finite and non-zero near its centre;
this file checks that the profiles fixed in phase 2 are also *right* there, against a
high-precision reference, in NumPy float64 and JAX float64:

- cored dPIE (``dPIEMassB0Sph``, ra > 0, and the singular ra = 0 limit): stable rewrite of
  sqrt(R^2 + a^2) - a, previously NaN at R = 0 and cancelled to 0 below R ~ 1e-8";
- ``NFWSph``: cancellation-free h(x) / x, previously cut to 0 below 1e-6 r_s, and h(x) lost
  relative precision as eps / x^2;
- ``cNFWSph``: cancellation-free F and dF/dR, previously clamped at r = 1e-8" (frozen, then
  negative values);
- elliptical ``Isothermal``: no softening under Psi, previously a false core ~1e-8" wide;
- elliptical ``NFW``: previously inf for r <~ 3e-9 r_s and 0 below 1e-12 r_s.

The reference values are pinned (mpmath is not a test dependency). They were generated at 80
digits with mpmath from the closed forms, evaluated as written (the cancellation that float64
suffers is harmless at 80 digits):

    import mpmath as mp
    mp.mp.dps = 80

    def dpie(R, a=0.05, s=5.0, b0=0.3):          # alpha(R) of dPIEMassB0Sph
        R, a, s, b0 = map(mp.mpf, (R, a, s, b0))
        return b0 * s / (s - a) * (R / (mp.sqrt(R*R + a*a) + a) - R / (mp.sqrt(R*R + s*s) + s))

    def nfw(r, ks=0.25, rs=100.0):               # alpha(r) of NFWSph, 4 ks rs h(x) / x
        x = mp.mpf(r) / mp.mpf(rs)
        f = mp.acosh(1 / x) / mp.sqrt(1 - x*x) if x < 1 else mp.acos(1 / x) / mp.sqrt(x*x - 1)
        return 4 * mp.mpf(ks) * mp.mpf(rs) * (mp.log(x / 2) + f) / x

    def F(t, R):                                  # Shajib (2019) F, as in cnfw.F_func_from
        if t < R:
            Fi = R/2 * mp.log(2*R/t) - mp.sqrt(R*R - t*t) * mp.atanh(mp.sqrt((R - t) / (R + t)))
        elif t > R:
            Fi = R/2 * mp.log(2*R/t) + mp.sqrt(t*t - R*R) * mp.atan(mp.sqrt((t - R) / (t + R)))
        else:
            Fi = R/2 * mp.log(2)
        return 2 * R * Fi

    def cnfw(r, ks=0.05, rs=1.0, rc=0.01):       # alpha(r) of cNFWSph
        t = mp.mpf(r); ks, rs, rc = map(mp.mpf, (ks, rs, rc))
        dF = mp.diff(lambda RR: F(t, RR), rs)
        return 4 * ks * rs**2 * (F(t, rs) - F(t, rc) - (rs - rc) * dF) / (t * (rs - rc)**2)

The elliptical ``Isothermal`` reference is the magnitude 2 b q / s |(arctanh(s y / Psi),
arctan(s x / Psi))| along the diagonal, which does not depend on the radius; the elliptical
``NFW`` with zero ellipticity must equal ``NFWSph``.
"""

import importlib.util

import numpy as np
import pytest

import autogalaxy as ag

requires_jax = pytest.mark.skipif(
    importlib.util.find_spec("jax") is None,
    reason="requires jax",
)

# Every float64 value below agrees with its 80-digit reference to a few ulp; this bound leaves
# room for platform differences in the special functions while catching any cancellation.
RTOL = 1.0e-13

RADII = np.concatenate([[0.0], np.logspace(-12.0, -3.0, 10)])

# dPIEMassB0Sph(ra=0.05, rs=5.0, b0=0.3) at RADII.
DPIE_CORED = np.array(
    [
        0.0,
        2.9999999999999997e-12,
        2.9999999999999993e-11,
        3e-10,
        2.9999999999999996e-09,
        2.999999999999969e-08,
        2.999999999996969e-07,
        2.9999999996969694e-06,
        2.9999999696970007e-05,
        0.000299999696970606,
        0.002999697030590913,
    ]
)

# dPIEMassB0Sph(ra=0.0, rs=5.0, b0=0.3) at RADII (0 at R = 0 by convention).
DPIE_NO_CORE = np.array(
    [
        0.0,
        0.29999999999997,
        0.2999999999997,
        0.299999999997,
        0.29999999997,
        0.29999999969999996,
        0.29999999699999996,
        0.29999997,
        0.2999997,
        0.2999970000000003,
        0.2999700000003,
    ]
)

# NFWSph(kappa_s=0.25, scale_radius=100.0) at RADII.
NFW_SPH = np.array(
    [
        0.0,
        1.6214669241238293e-11,
        1.5063376694741268e-10,
        1.3912084148244248e-09,
        1.2760791601747224e-08,
        1.1609499055250201e-07,
        1.0458206508753179e-06,
        9.306913962256155e-06,
        8.155621415759195e-05,
        0.0007004328869267332,
        0.00585303632320094,
    ]
)

# NFWSph at its small-radius switch (x = 0.5, r = 50") and either side, and either side of the
# old 1e-6 r_s cut-off.
NFW_SPH_SWITCH_RADII = np.array([50.0 * (1 - 1e-9), 50.0, 50.0 * (1 + 1e-9), 0.99e-4, 1.01e-4])
NFW_SPH_SWITCH = np.array(
    [
        26.879526288567142,
        26.879526296400414,
        26.87952630423369,
        0.0006939260496822042,
        0.0007069347240879258,
    ]
)

# cNFWSph(kappa_s=0.05, scale_radius=1.0, core_radius=0.01) at RADII.
CNFW_SPH = np.array(
    [
        0.0,
        3.688572784397604e-13,
        3.688572784397604e-12,
        3.6885727843976034e-11,
        3.688572784397562e-10,
        3.6885727843939683e-09,
        3.6885727840927566e-08,
        3.688572759784458e-07,
        3.6885709102413594e-06,
        3.688444078558282e-05,
        0.000368154132121684,
    ]
)

# cNFWSph at both small-radius switches (core_radius / 2 and scale_radius / 2) and either side.
CNFW_SPH_SWITCH_RADII = np.array(
    [0.005 * (1 - 1e-9), 0.005, 0.005 * (1 + 1e-9), 0.5 * (1 - 1e-9), 0.5, 0.5 * (1 + 1e-9)]
)
CNFW_SPH_SWITCH = np.array(
    [
        0.0018035722679796819,
        0.0018035722697277519,
        0.001803572271475822,
        0.05227257314990557,
        0.05227257316614623,
        0.0522725731823869,
    ]
)

# The mean convergence at the centre of the cNFWSph above, the limit of alpha(r) / r.
CNFW_SPH_CENTRE_LIMIT = 0.3688572784397604

# |alpha| of Isothermal(ell_comps=(0.0, 0.111111), einstein_radius=1.6) along the diagonal.
ISOTHERMAL_DIAGONAL_MAGNITUDE = 1.5904733842155372


def _radial_deflections(profile, radii, xp=np):
    """|alpha| at the given radii along the x axis, and the y component (which must be 0)."""
    grid = ag.Grid2DIrregular(values=[(0.0, r) for r in radii])
    if xp is np:
        deflections = np.asarray(profile.deflections_yx_2d_from(grid=grid))
    else:
        deflections = np.asarray(profile.deflections_yx_2d_from(grid=grid, xp=xp).array)
    return deflections[:, 1], deflections[:, 0]


def _backends():
    backends = [pytest.param("numpy", id="numpy")]
    backends.append(pytest.param("jax", id="jax", marks=requires_jax))
    return backends


def _check(profile_fn, radii, reference, backend):
    if backend == "numpy":
        alpha_x, alpha_y = _radial_deflections(profile_fn(), radii)
    else:
        import jax
        import jax.numpy as jnp

        with jax.enable_x64(True):
            alpha_x, alpha_y = _radial_deflections(profile_fn(), radii, xp=jnp)

    assert np.all(np.isfinite(alpha_x))
    assert np.all(alpha_y == 0.0)
    assert alpha_x == pytest.approx(reference, rel=RTOL, abs=0.0)


@pytest.mark.parametrize("backend", _backends())
def test__dpie_cored__small_radii_match_reference(backend):
    _check(
        lambda: ag.mp.dPIEMassB0Sph(ra=0.05, rs=5.0, b0=0.3), RADII, DPIE_CORED, backend
    )


@pytest.mark.parametrize("backend", _backends())
def test__dpie_no_core__small_radii_match_reference(backend):
    _check(
        lambda: ag.mp.dPIEMassB0Sph(ra=0.0, rs=5.0, b0=0.3), RADII, DPIE_NO_CORE, backend
    )


@pytest.mark.parametrize("backend", _backends())
def test__dpie_sph_lenstool__same_as_b0(backend):
    profile = ag.mp.dPIEMassSph(sigma=200.0, r_core=0.05, r_cut=5.0)
    reference_profile = ag.mp.dPIEMassB0Sph(ra=profile.ra, rs=profile.rs, b0=profile.b0)
    reference, _ = _radial_deflections(reference_profile, RADII)
    _check(lambda: profile, RADII, reference, backend)
    assert reference[1:] == pytest.approx(
        DPIE_CORED[1:] * profile.b0 / 0.3, rel=RTOL
    )


@pytest.mark.parametrize("backend", _backends())
def test__nfw_sph__small_radii_match_reference(backend):
    _check(
        lambda: ag.mp.NFWSph(kappa_s=0.25, scale_radius=100.0), RADII, NFW_SPH, backend
    )


@pytest.mark.parametrize("backend", _backends())
def test__nfw_sph__continuous_across_switch_and_old_cut_off(backend):
    _check(
        lambda: ag.mp.NFWSph(kappa_s=0.25, scale_radius=100.0),
        NFW_SPH_SWITCH_RADII,
        NFW_SPH_SWITCH,
        backend,
    )


def test__nfw_sph__h_function_relative_precision():
    """h(x) = ln(x / 2) + f(x) to full relative precision at small x (issue: 2e-6 at 1e-5)."""
    profile = ag.mp.NFWSph(kappa_s=0.25, scale_radius=100.0)
    x = RADII[1:] / 100.0

    h = profile.coord_func_h(grid_radius=x)

    assert h == pytest.approx(NFW_SPH[1:] * x / (4.0 * 0.25 * 100.0), rel=RTOL)


@pytest.mark.parametrize("backend", _backends())
def test__cnfw_sph__small_radii_match_reference(backend):
    _check(
        lambda: ag.mp.cNFWSph(kappa_s=0.05, scale_radius=1.0, core_radius=0.01),
        RADII,
        CNFW_SPH,
        backend,
    )


@pytest.mark.parametrize("backend", _backends())
def test__cnfw_sph__continuous_across_switches(backend):
    _check(
        lambda: ag.mp.cNFWSph(kappa_s=0.05, scale_radius=1.0, core_radius=0.01),
        CNFW_SPH_SWITCH_RADII,
        CNFW_SPH_SWITCH,
        backend,
    )


@pytest.mark.parametrize("backend", _backends())
def test__isothermal__no_false_core(backend):
    """The SIE deflection magnitude along a ray is independent of radius, down to 1e-14"."""
    profile = ag.mp.Isothermal(ell_comps=(0.0, 0.111111), einstein_radius=1.6)
    radii = np.concatenate([[0.0], np.logspace(-14.0, 0.0, 15)])
    grid = ag.Grid2DIrregular(values=[(r, r) for r in radii])

    if backend == "numpy":
        deflections = np.asarray(profile.deflections_yx_2d_from(grid=grid))
    else:
        import jax
        import jax.numpy as jnp

        with jax.enable_x64(True):
            deflections = np.asarray(
                profile.deflections_yx_2d_from(grid=grid, xp=jnp).array
            )

    magnitude = np.hypot(deflections[:, 0], deflections[:, 1])

    # 0 at the exact centre by convention (the singular profile's symmetric average).
    assert magnitude[0] == 0.0
    assert magnitude[1:] == pytest.approx(ISOTHERMAL_DIAGONAL_MAGNITUDE, rel=RTOL)


@pytest.mark.parametrize("backend", _backends())
def test__nfw_elliptical_circular__matches_nfw_sph(backend):
    """At zero ellipticity the elliptical NFW must equal NFWSph, down to the centre."""
    radii = np.concatenate([[0.0], np.logspace(-14.0, 0.5, 30)])
    _check(
        lambda: ag.mp.NFW(ell_comps=(0.0, 0.0), kappa_s=0.25, scale_radius=100.0),
        radii * 100.0,
        _radial_deflections(ag.mp.NFWSph(kappa_s=0.25, scale_radius=100.0), radii * 100.0)[
            0
        ],
        backend,
    )


def test__nfw_elliptical__finite_and_continuous_to_centre():
    """Previously inf for r <~ 3e-9 r_s and exactly 0 below 1e-12 r_s; now ~ r ln(1 / r)."""
    profile = ag.mp.NFW(ell_comps=(0.1, 0.05), kappa_s=0.05, scale_radius=1.0)
    radii = np.logspace(-14.0, -2.0, 25)
    grid = ag.Grid2DIrregular(values=[(r * 0.6, r * 0.8) for r in radii])

    deflections = np.asarray(profile.deflections_yx_2d_from(grid=grid))
    magnitude = np.hypot(deflections[:, 0], deflections[:, 1])

    assert np.all(np.isfinite(magnitude))
    assert np.all(magnitude > 0.0)
    # The log-log slope of r ln(1 / r) is 1 - 1 / ln(1 / r): between ~0.75 and 1 here, rising
    # smoothly towards 1 at the centre, with no jump, cut-off or false core.
    slope = np.diff(np.log(magnitude)) / np.diff(np.log(radii))
    assert np.all(slope > 0.7)
    assert np.all(slope < 1.0)
    assert np.all(np.diff(slope) < 0.0)


@requires_jax
@pytest.mark.parametrize(
    "profile_fn, expected",
    [
        (lambda c: ag.mp.dPIEMassB0Sph(centre=c, ra=0.05, rs=5.0, b0=0.3), 3.0),
        (
            lambda c: ag.mp.cNFWSph(
                centre=c, kappa_s=0.05, scale_radius=1.0, core_radius=0.01
            ),
            CNFW_SPH_CENTRE_LIMIT,
        ),
    ],
    ids=["dPIEMassB0Sph", "cNFWSph"],
)
def test__cored__jax_grad_at_centre_is_central_convergence(profile_fn, expected):
    """
    For a cored profile the deflection is alpha ~ (mean central convergence) * r near the centre,
    so d(sum of deflections) / d(centre) at r = 0 is minus that convergence in each component.
    """
    import jax
    import jax.numpy as jnp

    grid = ag.Grid2DIrregular(values=[(0.0, 0.0)])

    def summed(centre):
        profile = profile_fn((centre[0], centre[1]))
        return jnp.sum(profile.deflections_yx_2d_from(grid=grid, xp=jnp).array)

    with jax.enable_x64(True):
        gradient = np.asarray(jax.grad(summed)(jnp.zeros(2, dtype=jnp.float64)))

    assert gradient == pytest.approx([-expected, -expected], rel=1.0e-12)
