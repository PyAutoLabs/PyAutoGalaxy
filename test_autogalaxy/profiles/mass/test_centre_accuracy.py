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

Phase 3 (PyAutoGalaxy#771) adds the power-law family (``PowerLawSph``, elliptical ``PowerLaw``,
``PowerLawCoreSph`` / ``IsothermalCoreSph``, ``PowerLawBroken(Sph)``, ``PowerLawMultipole``),
``IsothermalSph``, ``MassSheet``, ``ExternalPotential``, ``PointMass``, ``dPIEPotential(Sph)`` and
the ``Chameleon`` Psi softening; their generator is with their reference values below.

Phase 3 PR 2 (PyAutoGalaxy#774) adds the potential at and next to the centre (``NFWSph``,
``dPIEMass``, ``PowerLawCore`` / ``IsothermalCore``), the Kaplinghat and Yang SIDM small radii,
the ``dPIEPotential`` central convergence and ``ell_comps`` gradients at zero ellipticity; their
generators are with their reference values at the end of the file.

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


# ---------------------------------------------------------------------------------------------
# Phase 3, PR 1 (PyAutoGalaxy#771): power-law family, isothermal, sheets, point mass, dPIEPotential.
#
# Generated at 80 digits with mpmath (as above) from the closed forms:
#
#     def power_law_sph(r, theta=1.2, g=2.3):      # alpha(r) of PowerLawSph
#         return theta**(g - 1) * r**(2 - g)
#
#     def power_law_core_sph(r, theta=1.2, g=2.3, s=0.01):   # alpha(r) of PowerLawCoreSph
#         p = (3 - g) / 2
#         E = (3 - g) / 2 * theta**(g - 1)                     # einstein_radius_rescaled, q = 1
#         return 2 * E * ((s*s + r*r)**p - s**(2*p)) / ((3 - g) * r)
#
#     def power_law_broken_sph(r, theta=1.0, tin=1.5, tout=2.5, rb=0.01):   # (2 / r) int_0^r kappa r' dr'
#         nu = rb / theta; dt = (2 - tin) / (2 - tout)
#         kB = (2 - tin) / (2 * nu**2 * (1 + dt * (nu**(tout - 2) - 1)))
#         if r <= rb:
#             return 2 * kB * rb**tin * r**(1 - tin) / (2 - tin)
#         m_in = kB * rb**2 / (2 - tin)
#         m_out = kB * rb**tout * (r**(2 - tout) - rb**(2 - tout)) / (2 - tout)
#         return 2 * (m_in + m_out) / r
#
#     def dpie_potential(r, e=0.05, a=0.05, s=5.0, b0=0.3):   # (alpha_y, alpha_x) at (0.6 r, 0.8 r)
#         y, x = 0.6 * r, 0.8 * r
#         R2 = x*x * (1 - e) + y*y * (1 + e)
#         g = b0 * s / (s - a) * (1 / (a + mp.sqrt(a*a + R2)) - 1 / (s + mp.sqrt(s*s + R2)))
#         return g * mp.sqrt(1 + e) * y, g * mp.sqrt(1 - e) * x
#
#     def power_law(x, y, slope=2.3, q=0.800000180000018, theta=1.2):   # PowerLaw, Tessore & Metcalf
#         t = slope - 1; b = 2 / (q**-0.5 + q**0.5) * theta * mp.sqrt(q); f = (1 - q) / (1 + q)
#         R = mp.sqrt((q*x)**2 + y*y); e = (q*x + 1j*y) / R
#         a = 2*b / (1 + q) * ((1 + q) / 2)**(t - 1) * (b / R)**(t - 1) * e * mp.hyp2f1(1, t/2, 2 - t/2, -f * e**2)
#         return a.imag, a.real
# ---------------------------------------------------------------------------------------------

# PowerLawSph(einstein_radius=1.2, slope=2.3) at RADII (0 at r = 0 by convention).
POWER_LAW_SPH = np.array(
    [
        0.0,
        5045.864917409462,
        2528.923079213354,
        1267.4639621271044,
        635.2367569007456,
        318.3725528894449,
        159.56425904551338,
        79.97156957680635,
        40.080729725030515,
        20.087950052650434,
        10.067824116130694,
    ]
)

# PowerLawCoreSph(einstein_radius=1.2, slope=2.3, core_radius=0.01) at RADII.
POWER_LAW_CORE_SPH = np.array(
    [
        0.0,
        1.766052721093319e-10,
        1.7660527210933192e-09,
        1.7660527210933194e-08,
        1.7660527210933135e-07,
        1.7660527210927453e-06,
        1.7660527210359225e-05,
        0.00017660527153536478,
        0.0017660521471265006,
        0.017659953275364938,
        0.17603444103178603,
    ]
)

# IsothermalCoreSph(einstein_radius=1.2, core_radius=0.01) at RADII.
ISOTHERMAL_CORE_SPH = np.array(
    [
        0.0,
        6e-11,
        5.999999999999999e-10,
        6e-09,
        5.999999999999985e-08,
        5.999999999998499e-07,
        5.999999999849999e-06,
        5.9999999849999994e-05,
        0.000599999850000075,
        0.0059998500074995315,
        0.059850745345068325,
    ]
)

# PowerLawBrokenSph() (einstein_radius=1, inner_slope=1.5, outer_slope=2.5, break_radius=0.01)
# at RADII (singular: 0 at r = 0 by convention).
POWER_LAW_BROKEN_SPH = np.array(
    [
        0.0,
        5263157.894736842,
        1664356.6632465154,
        526315.7894736842,
        166435.66632465154,
        52631.57894736842,
        16643.566632465154,
        5263.1578947368425,
        1664.3566632465154,
        526.3157894736842,
        166.43566632465155,
    ]
)

# PowerLawBrokenSph() at its break radius and either side.
POWER_LAW_BROKEN_SPH_SWITCH = np.array(
    [
        52.631578973684206,
        52.63157894736842,
        52.63157892105263,
    ]
)

# (alpha_y, alpha_x) of dPIEPotential(ell_comps=(0.0, 0.05), ra=0.05, rs=5.0, b0=0.3) at
# (y, x) = (0.6, 0.8) * RADII.
DPIE_POTENTIAL_RAY_Y = np.array(
    [
        0.0,
        1.8444511378727274e-12,
        1.8444511378727273e-11,
        1.8444511378727275e-10,
        1.8444511378727275e-09,
        1.8444511378727092e-08,
        1.8444511378708906e-07,
        1.8444511376890278e-06,
        1.8444511195027584e-05,
        0.0001844449300879377,
        0.0018442674743921125,
    ]
)

DPIE_POTENTIAL_RAY_X = np.array(
    [
        0.0,
        2.339230642754151e-12,
        2.339230642754151e-11,
        2.339230642754151e-10,
        2.339230642754151e-09,
        2.339230642754128e-08,
        2.3392306427518212e-07,
        2.3392306425211734e-06,
        2.339230619456383e-05,
        0.00023392283129818696,
        0.0023389977109984717,
    ]
)

# (alpha_y, alpha_x) of PowerLaw(ell_comps=(0.0, 0.111111), einstein_radius=1.2, slope=2.3) at
# (y, x) = (1, 1) / sqrt(2); along that ray alpha scales exactly as r ** (2 - slope).
POWER_LAW_DIAGONAL_UNIT = (0.9087144542147901, 0.809866198320896)

# The central convergence of PowerLawCoreSph(einstein_radius=1.2, slope=2.3, core_radius=0.01)
# and IsothermalCoreSph(einstein_radius=1.2, core_radius=0.01): the limit of alpha(r) / r.
POWER_LAW_CORE_SPH_CENTRE_LIMIT = 176.60527210933193
ISOTHERMAL_CORE_SPH_CENTRE_LIMIT = 60.0

# The power-law omega series is truncated at a relative error of 1e-10 (NumPy) and evaluated
# with 20 terms (JAX), so the elliptical PowerLaw is checked to this tolerance.
RTOL_SERIES = 1.0e-9


def _deflections_at(profile, points, backend):
    grid = ag.Grid2DIrregular(values=[tuple(p) for p in points])
    if backend == "numpy":
        return np.asarray(profile.deflections_yx_2d_from(grid=grid))

    import jax
    import jax.numpy as jnp

    with jax.enable_x64(True):
        return np.asarray(profile.deflections_yx_2d_from(grid=grid, xp=jnp).array)


@pytest.mark.parametrize("backend", _backends())
def test__power_law_sph__small_radii_match_reference(backend):
    _check(
        lambda: ag.mp.PowerLawSph(einstein_radius=1.2, slope=2.3),
        RADII,
        POWER_LAW_SPH,
        backend,
    )


@pytest.mark.parametrize("backend", _backends())
def test__isothermal_sph__constant_magnitude_and_zero_at_centre(backend):
    """The SIS deflection is the Einstein radius at every r > 0, and 0 at r = 0 by convention."""
    reference = np.concatenate([[0.0], np.full(RADII.size - 1, 1.2)])
    _check(lambda: ag.mp.IsothermalSph(einstein_radius=1.2), RADII, reference, backend)


@pytest.mark.parametrize("backend", _backends())
def test__power_law__scaling_to_centre_matches_reference(backend):
    """No false core: along a ray alpha / r ** (2 - slope) is constant down to 1e-12", 0 at r = 0."""
    profile = ag.mp.PowerLaw(ell_comps=(0.0, 0.111111), einstein_radius=1.2, slope=2.3)
    points = np.stack([RADII, RADII], axis=1) / np.sqrt(2.0)

    deflections = _deflections_at(profile, points, backend)

    assert np.all(deflections[0] == 0.0)
    scaled = deflections[1:] / RADII[1:, None] ** (2.0 - 2.3)
    assert scaled[:, 0] == pytest.approx(POWER_LAW_DIAGONAL_UNIT[0], rel=RTOL_SERIES)
    assert scaled[:, 1] == pytest.approx(POWER_LAW_DIAGONAL_UNIT[1], rel=RTOL_SERIES)


@pytest.mark.parametrize("backend", _backends())
def test__power_law_core_sph__small_radii_match_reference(backend):
    _check(
        lambda: ag.mp.PowerLawCoreSph(einstein_radius=1.2, slope=2.3, core_radius=0.01),
        RADII,
        POWER_LAW_CORE_SPH,
        backend,
    )


@pytest.mark.parametrize("backend", _backends())
def test__isothermal_core_sph__small_radii_match_reference(backend):
    _check(
        lambda: ag.mp.IsothermalCoreSph(einstein_radius=1.2, core_radius=0.01),
        RADII,
        ISOTHERMAL_CORE_SPH,
        backend,
    )


def test__power_law_core_sph__no_core_equals_power_law_sph():
    """With core radius 0 the cored power law is the singular one (0 at the centre by convention)."""
    radii = np.concatenate([[0.0], np.logspace(-12.0, 1.0, 14)])
    alpha_core, _ = _radial_deflections(
        ag.mp.PowerLawCoreSph(einstein_radius=1.2, slope=2.3, core_radius=0.0), radii
    )
    alpha_sph, _ = _radial_deflections(
        ag.mp.PowerLawSph(einstein_radius=1.2, slope=2.3), radii
    )

    assert alpha_core[0] == 0.0
    assert alpha_core[1:] == pytest.approx(alpha_sph[1:], rel=RTOL)


@pytest.mark.parametrize("backend", _backends())
def test__power_law_broken_sph__small_radii_match_reference(backend):
    _check(lambda: ag.mp.PowerLawBrokenSph(), RADII, POWER_LAW_BROKEN_SPH, backend)


@pytest.mark.parametrize("backend", _backends())
def test__power_law_broken_sph__continuous_across_break_radius(backend):
    _check(
        lambda: ag.mp.PowerLawBrokenSph(),
        np.array([0.01 * (1 - 1e-9), 0.01, 0.01 * (1 + 1e-9)]),
        POWER_LAW_BROKEN_SPH_SWITCH,
        backend,
    )


@pytest.mark.parametrize("backend", _backends())
def test__power_law_broken__finite_and_scale_free_inside_break_radius(backend):
    """
    Previously NaN for every r <~ 1e-5" (NumPy): inside the break radius the elliptical deflection
    scales exactly as r ** (1 - inner_slope) along a ray, down to 1e-12", and is 0 at r = 0.
    """
    profile = ag.mp.PowerLawBroken(ell_comps=(0.1, 0.05))
    radii = np.concatenate([[0.0], np.logspace(-12.0, -3.0, 10)])
    points = np.stack([0.6 * radii, 0.8 * radii], axis=1)

    deflections = _deflections_at(profile, points, backend)

    assert np.all(deflections[0] == 0.0)
    scaled = deflections[1:] / radii[1:, None] ** (1.0 - 1.5)
    assert np.all(np.isfinite(scaled))
    assert scaled == pytest.approx(np.broadcast_to(scaled[-1], scaled.shape), rel=1.0e-12)


@pytest.mark.parametrize("backend", _backends())
def test__power_law_multipole__scale_free_and_zero_at_centre(backend):
    """
    The multipole deflection is r ** (2 - slope) times a function of angle alone (written without
    arctan2), so along a ray it is scale free down to 1e-12", and it is 0 at r = 0 by convention.
    """
    profile = ag.mp.PowerLawMultipole(
        m=4, einstein_radius=1.2, slope=2.3, multipole_comps=(0.05, 0.02)
    )
    k_m, angle_m = profile.k_m_and_angle_m_from()
    phi = np.arctan2(0.6, 0.8)
    radial = (
        1.2 ** (2.3 - 1.0) / (4.0**2 - (3.0 - 2.3) ** 2) * k_m
    )
    a_r = -(3.0 - 2.3) * radial * np.cos(4 * (phi - angle_m))
    a_angle = 4 * radial * np.sin(4 * (phi - angle_m))
    unit = np.array(
        [
            a_r * np.sin(phi) + a_angle * np.cos(phi),
            a_r * np.cos(phi) - a_angle * np.sin(phi),
        ]
    )

    points = np.stack([0.6 * RADII, 0.8 * RADII], axis=1)
    deflections = _deflections_at(profile, points, backend)

    assert np.all(deflections[0] == 0.0)
    scaled = deflections[1:] / RADII[1:, None] ** (2.0 - 2.3)
    assert scaled[:, 0] == pytest.approx(unit[0], rel=RTOL)
    assert scaled[:, 1] == pytest.approx(unit[1], rel=RTOL)


@pytest.mark.parametrize("backend", _backends())
def test__mass_sheet__linear_in_grid(backend):
    points = np.stack([0.6 * RADII, 0.8 * RADII], axis=1)
    deflections = _deflections_at(ag.mp.MassSheet(kappa=0.1), points, backend)

    assert deflections == pytest.approx(0.1 * points, rel=RTOL, abs=0.0)


@pytest.mark.parametrize("backend", _backends())
def test__external_potential__cartesian_matches_polar(backend):
    """The Cartesian deflections equal Powell et al. (2022) eq. 4's polar form, and are 0 at r = 0."""
    kwargs = dict(gamma_1=0.05, gamma_2=0.02, tau_1=0.01, tau_2=-0.03, delta_1=0.02, delta_2=0.01)
    radii = np.concatenate([[0.0], np.logspace(-12.0, 0.5, 14)])
    points = np.stack([0.6 * radii, 0.8 * radii], axis=1)

    deflections = _deflections_at(ag.mp.ExternalPotential(**kwargs), points, backend)

    r = radii
    t = np.arctan2(0.6, 0.8)
    g1, g2, t1, t2, d1, d2 = kwargs.values()
    alpha_r = (
        r * (g1 * np.cos(2 * t) + g2 * np.sin(2 * t))
        + 0.75 * r * r * (t1 * np.cos(t) + t2 * np.sin(t))
        + 0.5 * r * r * (d1 * np.cos(3 * t) + d2 * np.sin(3 * t))
    )
    alpha_t = (
        r * (-g1 * np.sin(2 * t) + g2 * np.cos(2 * t))
        + 0.25 * r * r * (-t1 * np.sin(t) + t2 * np.cos(t))
        + 0.5 * r * r * (-d1 * np.sin(3 * t) + d2 * np.cos(3 * t))
    )
    reference = np.stack(
        [
            np.sin(t) * alpha_r + np.cos(t) * alpha_t,
            np.cos(t) * alpha_r - np.sin(t) * alpha_t,
        ],
        axis=1,
    )

    assert np.all(deflections[0] == 0.0)
    assert deflections[1:] == pytest.approx(reference[1:], rel=1.0e-12)


@pytest.mark.parametrize("backend", _backends())
def test__point_mass__no_softening_and_zero_at_centre(backend):
    """
    alpha = theta_E^2 / r exactly down to 1e-12" (a 1e-20 softening of r^2 used to halve it at
    1e-10"), and 0 at r = 0 by convention.
    """
    reference = np.concatenate([[0.0], 1.5**2 / RADII[1:]])
    _check(lambda: ag.mp.PointMass(einstein_radius=1.5), RADII, reference, backend)


def test__point_mass__potential_no_softening_and_zero_at_centre():
    """psi = theta_E^2 ln r down to 1e-12" (true limit -inf at the centre, 0 there by convention)."""
    profile = ag.mp.PointMass(einstein_radius=1.5)
    grid = ag.Grid2DIrregular(values=[(0.0, r) for r in RADII])

    potential = np.asarray(profile.potential_2d_from(grid=grid))

    assert potential[0] == 0.0
    assert potential[1:] == pytest.approx(1.5**2 * np.log(RADII[1:]), rel=RTOL)


@pytest.mark.parametrize("backend", _backends())
def test__dpie_potential_sph__small_radii_match_reference(backend):
    """Previously NaN at r = 0 and clamped below 1e-8"; same as dPIEMassB0Sph."""
    _check(
        lambda: ag.mp.dPIEPotentialSph(ra=0.05, rs=5.0, b0=0.3), RADII, DPIE_CORED, backend
    )


@pytest.mark.parametrize("backend", _backends())
def test__dpie_potential__small_radii_match_reference(backend):
    profile = ag.mp.dPIEPotential(ell_comps=(0.0, 0.05), ra=0.05, rs=5.0, b0=0.3)
    points = np.stack([0.6 * RADII, 0.8 * RADII], axis=1)

    deflections = _deflections_at(profile, points, backend)

    assert deflections[:, 0] == pytest.approx(DPIE_POTENTIAL_RAY_Y, rel=RTOL, abs=0.0)
    assert deflections[:, 1] == pytest.approx(DPIE_POTENTIAL_RAY_X, rel=RTOL, abs=0.0)


def test__chameleon__no_false_core_without_core_radius():
    """
    With core_radius_0 = 0 the first component is a singular isothermal, so |alpha| tends to a
    finite, direction-dependent limit at the centre; a 1e-16 softening of Psi used to make it
    fall to 0 inside ~1e-8" (a false core). It is 0 at exactly r = 0 by convention.
    """
    profile = ag.mp.Chameleon(
        ell_comps=(0.1, 0.05), intensity=0.1, core_radius_0=0.0, core_radius_1=0.02
    )
    radii = np.concatenate([[0.0], np.logspace(-14.0, -9.0, 6)])
    grid = ag.Grid2DIrregular(values=[(0.6 * r, 0.8 * r) for r in radii])

    deflections = np.asarray(profile.deflections_yx_2d_from(grid=grid))
    magnitude = np.hypot(deflections[:, 0], deflections[:, 1])

    assert np.all(np.isfinite(deflections))
    assert magnitude[0] == 0.0
    # The cored second component adds ~ kappa r ~ 1e-9 relative at 1e-9".
    assert magnitude[1:] == pytest.approx(magnitude[1], rel=1.0e-7)
    assert magnitude[1] > 0.01


@requires_jax
@pytest.mark.parametrize(
    "profile_fn, expected",
    [
        (
            lambda c: ag.mp.PowerLawCoreSph(
                centre=c, einstein_radius=1.2, slope=2.3, core_radius=0.01
            ),
            POWER_LAW_CORE_SPH_CENTRE_LIMIT,
        ),
        (
            lambda c: ag.mp.IsothermalCoreSph(
                centre=c, einstein_radius=1.2, core_radius=0.01
            ),
            ISOTHERMAL_CORE_SPH_CENTRE_LIMIT,
        ),
        (lambda c: ag.mp.dPIEPotentialSph(centre=c, ra=0.05, rs=5.0, b0=0.3), 3.0),
        (lambda c: ag.mp.MassSheet(centre=c, kappa=0.1), 0.1),
    ],
    ids=["PowerLawCoreSph", "IsothermalCoreSph", "dPIEPotentialSph", "MassSheet"],
)
def test__cored_phase_3__jax_grad_at_centre_is_central_convergence(profile_fn, expected):
    """As for the phase 2 cored profiles: d(sum alpha) / d(centre) at r = 0 is minus kappa(0)."""
    import jax
    import jax.numpy as jnp

    grid = ag.Grid2DIrregular(values=[(0.0, 0.0)])

    def summed(centre):
        profile = profile_fn((centre[0], centre[1]))
        return jnp.sum(profile.deflections_yx_2d_from(grid=grid, xp=jnp).array)

    with jax.enable_x64(True):
        gradient = np.asarray(jax.grad(summed)(jnp.zeros(2, dtype=jnp.float64)))

    assert gradient == pytest.approx([-expected, -expected], rel=1.0e-12)


@requires_jax
def test__external_potential__jax_grad_at_centre_is_shear():
    """At the centre only the shear term is linear: d(alpha_y + alpha_x) / d(y, x) = (g2 - g1, g1 + g2)."""
    import jax
    import jax.numpy as jnp

    grid = ag.Grid2DIrregular(values=[(0.0, 0.0)])

    def summed(centre):
        profile = ag.mp.ExternalPotential(
            centre=(centre[0], centre[1]),
            gamma_1=0.05,
            gamma_2=0.02,
            tau_1=0.01,
            tau_2=-0.03,
            delta_1=0.02,
            delta_2=0.01,
        )
        return jnp.sum(profile.deflections_yx_2d_from(grid=grid, xp=jnp).array)

    with jax.enable_x64(True):
        gradient = np.asarray(jax.grad(summed)(jnp.zeros(2, dtype=jnp.float64)))

    assert gradient == pytest.approx([-(0.02 - 0.05), -(0.05 + 0.02)], rel=1.0e-12)


# ---------------------------------------------------------------------------------------------
# Phase 3, PR 2 (PyAutoGalaxy#774): Kaplinghat / Yang small radii, the potential at and next to the
# centre (NFWSph, dPIEMass, PowerLawCore), dPIEPotential kappa(0) and ell_comps gradients at e = 0.
#
# Generated with mpmath (80 digits unless stated) from the closed forms, evaluated as written:
#
#     def nfw_psi(r, ks=0.25, rs=100.0):          # psi of NFWSph, 2 ks rs^2 g(x)
#         x = mp.mpf(r) / rs
#         if x < 1: g = mp.log(x / 2)**2 - mp.atanh(mp.sqrt(1 - x*x))**2
#         elif x > 1: g = mp.log(x / 2)**2 + mp.atan(mp.sqrt(x*x - 1))**2
#         else: g = mp.log(2)**2
#         return 2 * ks * rs**2 * g
#
#     def pi05(x, y, eps, rc):                    # Lenstool pi05, as written (e_pcpx.c)
#         sqe = mp.sqrt(eps); ci = (1 - eps**2) / (2*sqe)
#         rem2 = x**2 / (1 + eps)**2 + y**2 / (1 - eps)**2
#         e1 = 2*sqe / (1 - eps); e2 = 2*sqe / (1 + eps); z = mp.sqrt(x*x + y*y)
#         eta = -mp.asinh(e1*y/z) / 2 + 0.5j * mp.asin(e2*x/z)
#         zeta = mp.log((mp.sqrt(rem2) + mp.sqrt(rc**2 + rem2)) / rc) / 2
#         b1 = mp.cosh(eta + zeta); b2 = mp.cosh(eta - zeta)
#         ckk = mp.sinh(2*eta) * mp.log(mp.cosh(eta)**2 / (b1*b2)) + mp.sinh(2*zeta) * mp.log(b1/b2)
#         return ci * rc / mp.sqrt(rem2) * (ckk.imag*x - ckk.real*y)
#
#     def dpie_psi(x, y, e, a=0.05, s=5.0, b0=0.3):  # psi of dPIEMassB0
#         return b0 * s / (s - a) * (pi05(x, y, e, a) - pi05(x, y, e, s))
#
#     def pi05_circular(r, rc):                   # pi05 at eps = 0, for the Sph (before, its psi was
#         S = mp.sqrt(r*r + rc*rc)                # that of Lenstool's eps = 1e-5 clamp, 3e-6 lower)
#         return S - rc - rc * mp.log((S + rc) / (2*rc))
#
#     def plc_psi(x, y, q, g, s=0.01, theta=1.2):  # psi of PowerLawCore (Keeton 2001), mp.quad
#         p = (3 - g) / 2; E = (3 - g) / (1 + q) * theta**(g - 1)
#         def f(u):
#             sh = 1 - (1 - q*q)*u; eta = mp.sqrt(u*(x*x + y*y/sh))
#             return (eta/u) / ((3 - g)*eta) * ((s*s + eta*eta)**p - s**(2*p)) / mp.sqrt(sh)
#         return E * q * mp.quad(f, [0, 1])       # q = 0.95 / 1.05 in float64 (ell_comps (0, 0.05))
#
# with (y, x) = (0.6, 0.8) * RADII and psi = 0 at the centre. The Yang et al. (2024) central
# convergence and deflection are integrals of its closed-form density along the whole line of
# sight (30 digits; PyAutoGalaxy#778 removed the profile's former line-of-sight truncation at
# max(500 r_s, 50 r_c), which had lowered these values by ~2e-6):
#
#     rho = lambda r: rho_s / (((r**4 + r_c**4)**0.25 / r_s) * (1 + r / r_s)**2)
#     kappa_0 = 2 * mp.quad(rho, [0, r_c, r_s, 10*r_s, 1000*r_s, mp.inf])
#     alpha = lambda R: (M3(R) + mp.quad(lambda r: 4*mp.pi*r*r*rho(r) * (1 - mp.sqrt(1 - (R/r)**2)),
#                                        [R, r_c, r_s, 10*r_s, 1000*r_s, mp.inf])) / (mp.pi * R)
#
# (the projected mass inside R over pi R; M3(R) = mp.quad(4 pi r^2 rho, [0, ..., R]), the
# breakpoints taken where they are below or above R) with (rho_s, r_s, r_c) the evolved
# parameters of YangSIDMSph(kappa_s=0.05, scale_radius=1.0, tau=0.5). The Kaplinghat central
# convergence integrates the profile's own (linearly interpolated Lane-Emden) density through the
# core in float64 with a 16-point Gauss-Legendre rule on every table segment (the interpolant is
# exactly smooth there), plus the NFW envelope beyond the interaction radius in closed form.
# ---------------------------------------------------------------------------------------------

# psi of NFWSph(kappa_s=0.25, scale_radius=100.0) at RADII.
NFW_SPH_PSI = np.array(
    [
        0.0,
        8.232334620619146e-24,
        7.656688347370634e-22,
        7.081042074122124e-20,
        6.505395800873613e-18,
        5.929749527625101e-16,
        5.354103254376589e-14,
        4.7784569811280776e-12,
        4.202810707879582e-10,
        3.627164434632384e-08,
        3.0515181614938503e-06,
    ]
)

# psi of the same NFWSph either side of x = 1 (r = 100") and beyond it.
NFW_SPH_PSI_LARGE_RADII = np.array([50.0, 100.0 * (1 - 1e-9), 100.0, 100.0 * (1 + 1e-9), 400.0])
NFW_SPH_PSI_LARGE = np.array(
    [
        937.1697670008477,
        2402.265066522479,
        2402.265069591007,
        2402.2650726595357,
        11089.41496133829,
    ]
)

# psi of dPIEMassB0(ell_comps=(0.0, 0.05), ra=0.05, rs=5.0, b0=0.3) at (y, x) = (0.6, 0.8) * RADII.
DPIE_MASS_PSI = np.array(
    [
        0.0,
        1.4789999999999999e-24,
        1.4789999999999998e-22,
        1.4790000000000002e-20,
        1.479e-18,
        1.4789999999999926e-16,
        1.4789999999992666e-14,
        1.4789999999266744e-12,
        1.4789999926674784e-10,
        1.4789992667487801e-08,
        1.4789266843643154e-06,
    ]
)

# psi of dPIEMassB0Sph(ra=0.05, rs=5.0, b0=0.3) at (y, x) = (0.6, 0.8) * RADII.
DPIE_MASS_SPH_PSI = np.array(
    [
        0.0,
        1.4999999999999998e-24,
        1.4999999999999997e-22,
        1.5e-20,
        1.5000000000000001e-18,
        1.4999999999999923e-16,
        1.4999999999992423e-14,
        1.4999999999242422e-12,
        1.4999999924242498e-10,
        1.4999992424260102e-08,
        1.4999242525991165e-06,
    ]
)

# psi of PowerLawCore(ell_comps=(0.0, 0.05), einstein_radius=1.2, slope=2.3, core_radius=0.01), its
# Sph form, and IsothermalCore(ell_comps=(0.0, 0.05), einstein_radius=1.2, core_radius=0.01) at
# (y, x) = (0.6, 0.8) * RADII.
POWER_LAW_CORE_PSI = np.array(
    [
        0.0,
        9.141971910739567e-23,
        9.141971910739567e-21,
        9.14197191073957e-19,
        9.141971910739553e-17,
        9.14197191073796e-15,
        9.14197191057879e-13,
        9.141971894661913e-11,
        9.14197030297488e-09,
        9.141811140577769e-07,
        9.12595762983026e-05,
    ]
)
POWER_LAW_CORE_SPH_PSI = np.array(
    [
        0.0,
        8.830263605466596e-23,
        8.830263605466596e-21,
        8.830263605466597e-19,
        8.830263605466583e-17,
        8.830263605465162e-15,
        8.830263605323104e-13,
        8.830263591117417e-11,
        8.830262170549288e-09,
        8.830120118944112e-07,
        8.815966780854526e-05,
    ]
)
ISOTHERMAL_CORE_PSI = np.array(
    [
        0.0,
        3.1059e-23,
        3.1059e-21,
        3.1059000000000003e-19,
        3.1058999999999964e-17,
        3.10589999999958e-15,
        3.1058999999579825e-13,
        3.1058999957982816e-11,
        3.105899579828361e-09,
        3.1058579843344696e-07,
        3.101713342699857e-05,
    ]
)

# The central convergence of YangSIDMSph(kappa_s=0.05, scale_radius=1.0, tau=0.5), and its
# deflection at radii where it is computed by quadrature.
YANG_KAPPA_0 = 0.17620094170354272
YANG_QUAD_RADII = np.array([1e-3, 1e-2, 0.1])
YANG_QUAD = np.array([0.00017619878929110998, 0.0017606059367139921, 0.01695121347835836])

# The central convergence of KaplinghatCoredNFWSph() (defaults).
KAPLINGHAT_KAPPA_0 = 0.34852354361981686

# The SIDM profiles are evaluated by fixed Gauss-Legendre quadrature (PyAutoGalaxy#778): ~1e-11 for
# the smooth Yang density, ~1e-8 for the Kaplinghat density, whose interpolated Lane-Emden table has
# a kink at every node. This tolerance covers both.
RTOL_QUAD = 1.0e-7


def _potential_at(profile, points, backend="numpy"):
    grid = ag.Grid2DIrregular(values=[tuple(p) for p in points])
    if backend == "numpy":
        return np.asarray(profile.potential_2d_from(grid=grid))

    import jax
    import jax.numpy as jnp

    with jax.enable_x64(True):
        return np.asarray(profile.potential_2d_from(grid=grid, xp=jnp).array)


RAY_POINTS = np.stack([0.6 * RADII, 0.8 * RADII], axis=1)


@pytest.mark.parametrize("backend", _backends())
def test__nfw_sph__potential_at_small_radii_matches_reference(backend):
    """
    psi was inf - inf (NaN) at r = 0, and its two squared logarithms cancelled to garbage below
    r ~ 1e-4 r_s; the factorised form is exact to round-off and 0 at the centre.
    """
    profile = ag.mp.NFWSph(kappa_s=0.25, scale_radius=100.0)

    potential = _potential_at(profile, RAY_POINTS, backend)

    assert potential == pytest.approx(NFW_SPH_PSI, rel=RTOL, abs=0.0)


@pytest.mark.parametrize("backend", _backends())
def test__nfw_sph__potential_continuous_across_x_equal_one(backend):
    profile = ag.mp.NFWSph(kappa_s=0.25, scale_radius=100.0)
    points = [(0.0, r) for r in NFW_SPH_PSI_LARGE_RADII]

    potential = _potential_at(profile, points, backend)

    assert potential == pytest.approx(NFW_SPH_PSI_LARGE, rel=RTOL, abs=0.0)


@pytest.mark.parametrize("backend", _backends())
def test__dpie_mass__potential_at_small_radii_matches_reference(backend):
    """
    _pi05 was 0/0 (NaN) at the centre and its logarithms of ratios near 1 lost every digit below
    r ~ 1e-9"; the log1p / arctanh form is exact to round-off and 0 at the centre.
    """
    profile = ag.mp.dPIEMassB0(ell_comps=(0.0, 0.05), ra=0.05, rs=5.0, b0=0.3)

    assert _potential_at(profile, RAY_POINTS, backend) == pytest.approx(
        DPIE_MASS_PSI, rel=RTOL, abs=0.0
    )

    profile = ag.mp.dPIEMassB0Sph(ra=0.05, rs=5.0, b0=0.3)

    assert _potential_at(profile, RAY_POINTS, backend) == pytest.approx(
        DPIE_MASS_SPH_PSI, rel=RTOL, abs=0.0
    )


@pytest.mark.parametrize(
    "profile_fn, reference",
    [
        (
            lambda: ag.mp.PowerLawCore(
                ell_comps=(0.0, 0.05), einstein_radius=1.2, slope=2.3, core_radius=0.01
            ),
            POWER_LAW_CORE_PSI,
        ),
        (
            lambda: ag.mp.PowerLawCoreSph(
                einstein_radius=1.2, slope=2.3, core_radius=0.01
            ),
            POWER_LAW_CORE_SPH_PSI,
        ),
        (
            lambda: ag.mp.IsothermalCore(
                ell_comps=(0.0, 0.05), einstein_radius=1.2, core_radius=0.01
            ),
            ISOTHERMAL_CORE_PSI,
        ),
    ],
    ids=["PowerLawCore", "PowerLawCoreSph", "IsothermalCore"],
)
def test__power_law_core__potential_at_small_radii_matches_reference(profile_fn, reference):
    """The quadrature integrand was 0 * inf (NaN) at the centre (NumPy only: scipy quad)."""
    potential = _potential_at(profile_fn(), RAY_POINTS)

    assert potential == pytest.approx(reference, rel=1.0e-12, abs=0.0)


@requires_jax
@pytest.mark.parametrize(
    "profile_fn",
    [
        lambda c: ag.mp.NFWSph(centre=c, kappa_s=0.25, scale_radius=100.0),
        lambda c: ag.mp.dPIEMassB0(
            centre=c, ell_comps=(0.0, 0.05), ra=0.05, rs=5.0, b0=0.3
        ),
    ],
    ids=["NFWSph", "dPIEMassB0"],
)
def test__potential__jax_grad_at_centre_is_zero(profile_fn):
    """d(psi) / d(centre) at r = 0 is minus the deflection there, 0, and finite (double-where)."""
    import jax
    import jax.numpy as jnp

    grid = ag.Grid2DIrregular(values=[(0.0, 0.0)])

    def potential(centre):
        profile = profile_fn((centre[0], centre[1]))
        return jnp.sum(profile.potential_2d_from(grid=grid, xp=jnp).array)

    with jax.enable_x64(True):
        gradient = np.asarray(jax.grad(potential)(jnp.zeros(2, dtype=jnp.float64)))

    assert np.all(gradient == 0.0)


def test__yang_sidm__small_radii_match_reference():
    """
    The deflection was cut to 0 below 1e-8"; below 1e-6 of the core radius it is now the
    small-radius limit kappa(0) r, continuous with the quadrature above it.
    """
    profile = ag.mp.YangSIDMSph(kappa_s=0.05, scale_radius=1.0, tau=0.5)
    switch = profile.SMALL_RADIUS_FRACTION * profile.core_radius_evolved
    radii = RADII[RADII < switch]

    alpha_x, alpha_y = _radial_deflections(profile, radii)

    assert alpha_x[0] == 0.0
    assert np.all(alpha_y == 0.0)
    assert alpha_x[1:] == pytest.approx(YANG_KAPPA_0 * radii[1:], rel=1.0e-12, abs=0.0)

    alpha_x, _ = _radial_deflections(profile, YANG_QUAD_RADII)

    assert alpha_x == pytest.approx(YANG_QUAD, rel=RTOL_QUAD, abs=0.0)


@pytest.mark.parametrize(
    "profile_fn, scale, kappa_0",
    [
        (
            lambda: ag.mp.YangSIDMSph(kappa_s=0.05, scale_radius=1.0, tau=0.5),
            "core_radius_evolved",
            YANG_KAPPA_0,
        ),
        (lambda: ag.mp.KaplinghatCoredNFWSph(), "isothermal_radius", KAPLINGHAT_KAPPA_0),
    ],
    ids=["YangSIDMSph", "KaplinghatCoredNFWSph"],
)
def test__sidm__continuous_across_small_radius_switch(profile_fn, scale, kappa_0):
    profile = profile_fn()
    switch = profile.SMALL_RADIUS_FRACTION * getattr(profile, scale)
    radii = switch * np.array([1 - 1e-9, 1.0, 1 + 1e-9])

    alpha_x, _ = _radial_deflections(profile, radii)

    assert alpha_x / radii == pytest.approx(kappa_0, rel=RTOL_QUAD)
    assert (alpha_x / radii)[2] == pytest.approx((alpha_x / radii)[0], rel=1.0e-9)


def test__kaplinghat__small_radii_match_reference():
    """As for Yang: kappa(0) r below 1e-6 of the isothermal radius instead of 0 below 1e-8"."""
    profile = ag.mp.KaplinghatCoredNFWSph()
    radii = RADII[RADII <= 1.0e-5]

    alpha_x, alpha_y = _radial_deflections(profile, radii)

    assert alpha_x[0] == 0.0
    assert np.all(alpha_y == 0.0)
    assert alpha_x[1:] / radii[1:] == pytest.approx(KAPLINGHAT_KAPPA_0, rel=RTOL_QUAD)

    potential = _potential_at(profile, [(0.0, r) for r in radii])

    assert potential[0] == 0.0
    assert potential[1:] == pytest.approx(
        0.5 * KAPLINGHAT_KAPPA_0 * radii[1:] ** 2, rel=RTOL_QUAD
    )


@pytest.mark.parametrize("backend", _backends())
def test__dpie_potential__convergence_at_centre_is_central_value(backend):
    """
    The asymmetric term was 0/0 (NaN) at r = 0; its limit there is 0, so kappa(0) is that of the
    circular profile, b0 / 2 * rs / (rs - ra) * (1 / ra - 1 / rs) = 3.
    """
    profile = ag.mp.dPIEPotential(ell_comps=(0.1, 0.05), ra=0.05, rs=5.0, b0=0.3)
    grid = ag.Grid2DIrregular(values=[(0.0, 0.0), (0.6e-12, 0.8e-12), (1e-9, 0.0)])

    if backend == "numpy":
        convergence = np.asarray(profile.convergence_2d_from(grid=grid))
    else:
        import jax
        import jax.numpy as jnp

        with jax.enable_x64(True):
            convergence = np.asarray(
                profile.convergence_2d_from(grid=grid, xp=jnp).array
            )

    assert convergence == pytest.approx([3.0, 3.0, 3.0], rel=1.0e-14)


ELLIPTICAL_GRADIENT_PROFILES = [
    pytest.param(
        lambda e: ag.mp.NFW(ell_comps=e, kappa_s=0.25, scale_radius=2.0), id="NFW"
    ),
    pytest.param(lambda e: ag.mp.PIEMass(ell_comps=e, ra=0.05, b0=0.3), id="PIEMass"),
    pytest.param(
        lambda e: ag.mp.dPIEMassB0(ell_comps=e, ra=0.05, rs=5.0, b0=0.3),
        id="dPIEMassB0",
    ),
    pytest.param(
        lambda e: ag.mp.dPIEPotential(ell_comps=e, ra=0.05, rs=5.0, b0=0.3),
        id="dPIEPotential",
    ),
]


@requires_jax
@pytest.mark.parametrize("profile_fn", ELLIPTICAL_GRADIENT_PROFILES)
def test__ell_comps_gradient_finite_at_zero_and_matches_finite_difference(profile_fn):
    """
    d(sum alpha) / d(ell_comps) at an off-centre point: finite at ell_comps = (0, 0), where
    sqrt(e1^2 + e2^2) has a 0/0 derivative (nudged off the origin, `convert._nudge_off_origin`),
    and equal to a central finite difference at small e. (At exactly e = 0 the elliptical NFW's
    gradient is a one-sided value, as it has a |e| term and is not differentiable there.
    PIEMass / dPIEMassB0 are smooth through e = 0, with no 1e-5 clamp since PyAutoGalaxy#777;
    their gradient at e = 0 is checked against the finite-difference limit in the next test.)
    """
    import jax
    import jax.numpy as jnp

    grid = ag.Grid2DIrregular(values=[(0.3, 0.7), (-0.5, 0.2)])

    def summed(ell_comps, xp):
        profile = profile_fn((ell_comps[0], ell_comps[1]))
        deflections = profile.deflections_yx_2d_from(grid=grid, xp=xp)
        return xp.sum(xp.asarray(deflections.array if xp is jnp else deflections))

    with jax.enable_x64(True):
        gradient = jax.grad(lambda e: summed(e, jnp))
        at_zero = np.asarray(gradient(jnp.zeros(2, dtype=jnp.float64)))
        e0 = np.array([2.0e-3, -1.0e-3])
        at_small_e = np.asarray(gradient(jnp.asarray(e0)))

    assert np.all(np.isfinite(at_zero))

    step = 1.0e-6
    finite_difference = [
        (summed(e0 + step * d, np) - summed(e0 - step * d, np)) / (2.0 * step)
        for d in np.eye(2)
    ]

    assert at_small_e == pytest.approx(finite_difference, rel=1.0e-6, abs=1.0e-9)


DPIE_SMOOTH_GRADIENT_PROFILES = [
    pytest.param(lambda e: ag.mp.PIEMass(ell_comps=e, ra=0.05, b0=0.3), id="PIEMass"),
    pytest.param(
        lambda e: ag.mp.dPIEMassB0(ell_comps=e, ra=0.05, rs=5.0, b0=0.3),
        id="dPIEMassB0",
    ),
]


@requires_jax
@pytest.mark.parametrize("profile_fn", DPIE_SMOOTH_GRADIENT_PROFILES)
def test__dpie_ell_comps_gradient_at_and_near_zero_matches_finite_difference_limit(
    profile_fn,
):
    """
    PIEMass / dPIEMassB0 are smooth in ell_comps through e = 0 (PyAutoGalaxy#777; previously |e|
    was clamped at 1e-5, so the gradient at e = 0 was that of a fixed 1e-5 ellipse turning with
    the angle, ~(-20, 0) for PIEMass against a true ~(-0.02, -0.23)). The JAX gradient at e = 0
    and at |e| = 1e-7, 1e-6 must match central finite differences taken only at |e| >= 1e-4
    (steps h = 1e-4 and 2e-4, Richardson-extrapolated to h -> 0).

    At e = 0 the gradient is evaluated at the nudged |e| = 1e-8, which moves it by ~1e-8; the
    angle derivative also loses ~1e-16 / |e| absolute through the coordinate rotation.
    """
    import jax
    import jax.numpy as jnp

    grid = ag.Grid2DIrregular(values=[(0.3, 0.7), (-0.5, 0.2)])

    def summed(ell_comps, xp):
        profile = profile_fn((ell_comps[0], ell_comps[1]))
        deflections = profile.deflections_yx_2d_from(grid=grid, xp=xp)
        return xp.sum(xp.asarray(deflections.array if xp is jnp else deflections))

    def finite_difference_limit(e, h=1.0e-4):
        def central(step):
            return np.array(
                [
                    (summed(e + step * d, np) - summed(e - step * d, np)) / (2.0 * step)
                    for d in np.eye(2)
                ]
            )

        return (4.0 * central(h) - central(2.0 * h)) / 3.0

    with jax.enable_x64(True):
        gradient = jax.grad(lambda e: summed(e, jnp))

        for e in [
            np.zeros(2),
            np.array([0.6e-7, 0.8e-7]),
            np.array([-1.0e-7, 0.0]),
            np.array([0.6e-6, -0.8e-6]),
        ]:
            jax_gradient = np.asarray(gradient(jnp.asarray(e)))
            reference = finite_difference_limit(e)

            assert jax_gradient == pytest.approx(reference, rel=1.0e-6, abs=1.0e-7)
