"""
Accuracy of the Sersic-family CSE deflections, and NumPy / JAX agreement.

Sersic deflections come from a cored steep ellipsoid (CSE) decomposition whose
amplitudes are the least-squares solution of a very ill-conditioned system
(condition number 1e16 to 6e17). NumPy used to solve it with SciPy's SVD-based
``lstsq``, which drops the small singular values and returns a rank-deficient
fit that misses the core. JAX solved it by QR. Both backends now use QR.

The reference deflections are pinned below (mpmath is not a test dependency).
For a spherical Sersic, alpha(r) = 2 M(<r) / r, with M(<r) the projected mass
inside r. They were generated at 40 digits with:

    import mpmath as mp

    mp.mp.dps = 40

    def reference(p, r):
        n, Re, I, ML = map(
            mp.mpf,
            (p.sersic_index, p.effective_radius, p.intensity, p.mass_to_light_ratio),
        )
        b = mp.mpf(p.sersic_constant)
        r = mp.mpf(r)
        mass = (
            ML * I * n * Re**2 * mp.e**b * b ** (-2 * n)
            * mp.gammainc(2 * n, 0, b * (r / Re) ** (1 / n))
        )
        return 2 * mass / r

Tolerances are set from the measured accuracy, which is the same for NumPy and
JAX. The worst relative errors are 3.0e-5 at r = 1e-3 (n = 0.6, then 2.3e-5 for
n = 4) and 2.4e-6 at r >= 1e-2. The tests use rtol = 1e-4 at r = 1e-3 and
rtol = 1e-5 elsewhere. The old NumPy solver missed these by orders of
magnitude for n = 0.6.

The two QR implementations (LAPACK for NumPy, XLA for JAX) do not give equal
amplitudes to round-off: on this conditioning the amplitudes are only fixed to
about 1e-6 of the largest one, even for an identical matrix. The amplitude test
therefore compares the difference relative to the largest amplitude (measured
up to 4e-7, tolerance 1e-5; the old solver gave 0.3 to 1.0) and the fitted
convergence (measured up to 1e-7, tolerance 1e-6).

A Sersic index of 0.9 or below has a fit whose errors are relative to the
convergence plus a floor (see `sersic_cse_spec_from`), because the convergence
is negligible at the largest radii. Its convergence is compared on that scale.
Its amplitudes are larger and cancel more, so they agree to 3e-5 (tolerance
1e-4), while its convergence agrees to 1e-9. NumPy and JAX deflections
agree to 1e-5 (measured up to 4.2e-6, at r = 1e-4 for the elliptical
SersicGradient; below 3e-8 at r >= 1e-3).
"""

import numpy as np
import pytest

import autogalaxy as ag

radii = [1.0e-3, 1.0e-2, 0.1, 1.0, 2.0]

rtol_at_radius = [1.0e-4, 1.0e-5, 1.0e-5, 1.0e-5, 1.0e-5]

# Each profile is paired with its 40-digit reference |alpha| at the radii above.
# All have effective_radius = 0.6, intensity = 0.1 and mass_to_light_ratio = 1.0;
# r = 2.0 lies inside the fitted range (r_max is 3.4" for n = 0.6).
reference_profiles = [
    (
        ag.mp.SersicSph(sersic_index=0.6),
        [
            0.00024305087748590556,
            0.0024292563927416965,
            0.023720112917425014,
            0.092360542363768637,
            0.055457134749236794,
        ],
    ),
    (
        ag.mp.SersicSph(sersic_index=1.0),
        [
            0.00053469376546587767,
            0.0052580574638363368,
            0.044553300991160314,
            0.1052170061889097,
            0.06678084363085277,
        ],
    ),
    (
        ag.mp.SersicSph(sersic_index=4.0),
        [
            0.0547094539507408,
            0.19301571359047106,
            0.31987553175738352,
            0.16662786515203747,
            0.10527804589864094,
        ],
    ),
    (
        ag.mp.ExponentialSph(),
        [
            0.00053469376546587767,
            0.0052580574638363368,
            0.044553300991160314,
            0.1052170061889097,
            0.06678084363085277,
        ],
    ),
    (
        ag.mp.DevVaucouleursSph(),
        [
            0.0547094539507408,
            0.19301571359047106,
            0.31987553175738352,
            0.16662786515203747,
            0.10527804589864094,
        ],
    ),
]

reference_ids = [
    "sersic_sph_n0.6",
    "sersic_sph_n1",
    "sersic_sph_n4",
    "exponential_sph",
    "dev_vaucouleurs_sph",
]

# Points along the unit direction (y, x) = (0.6, 0.8), off the axes.
reference_grid = ag.Grid2DIrregular([(0.6 * r, 0.8 * r) for r in radii])

agreement_grid = ag.Grid2DIrregular(
    [(1e-4, 0.7e-4), (1e-3, -2e-3), (0.01, 0.02), (0.3, -0.2), (1.0, 0.5), (3.0, -2.0)]
)


def _deflection_magnitudes(deflections):
    deflections = np.asarray(deflections)
    return np.hypot(deflections[:, 0], deflections[:, 1])


@pytest.mark.parametrize("profile, reference", reference_profiles, ids=reference_ids)
def test__deflections_match_mpmath_reference__numpy(profile, reference):
    magnitudes = _deflection_magnitudes(
        profile.deflections_yx_2d_from(grid=reference_grid)
    )

    for magnitude, expected, rtol in zip(magnitudes, reference, rtol_at_radius):
        assert magnitude == pytest.approx(expected, rel=rtol)


@pytest.mark.parametrize("profile, reference", reference_profiles, ids=reference_ids)
def test__deflections_match_mpmath_reference__jax(profile, reference):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    with jax.enable_x64(True):
        magnitudes = _deflection_magnitudes(
            profile.deflections_yx_2d_from(grid=reference_grid, xp=jnp)
        )

    for magnitude, expected, rtol in zip(magnitudes, reference, rtol_at_radius):
        assert magnitude == pytest.approx(expected, rel=rtol)


amplitude_profiles = [
    ag.mp.SersicSph(sersic_index=0.6),
    ag.mp.SersicSph(sersic_index=1.0),
    ag.mp.SersicSph(sersic_index=4.0),
    ag.mp.Sersic(ell_comps=(0.2, 0.1), sersic_index=0.6),
]


@pytest.mark.parametrize(
    "profile, amplitude_tolerance",
    list(zip(amplitude_profiles, [1.0e-4, 1.0e-5, 1.0e-5, 1.0e-4])),
    ids=["sersic_sph_n0.6", "sersic_sph_n1", "sersic_sph_n4", "sersic_ell_n0.6"],
)
def test__cse_amplitudes__numpy_matches_jax(profile, amplitude_tolerance):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    amplitudes_np, core_radii_np = profile.decompose_convergence_via_cse(
        grid_radii=np.array([0.5])
    )

    with jax.enable_x64(True):
        amplitudes_jax, core_radii_jax = profile.decompose_convergence_via_cse(
            grid_radii=jnp.array([0.5]), xp=jnp
        )
        amplitudes_jax = np.asarray(amplitudes_jax)
        core_radii_jax = np.asarray(core_radii_jax)

    assert core_radii_np == pytest.approx(core_radii_jax, rel=1.0e-12)

    largest_amplitude = np.max(np.abs(amplitudes_jax))
    assert (
        np.max(np.abs(amplitudes_np - amplitudes_jax))
        < amplitude_tolerance * largest_amplitude
    )

    sample_radii = np.logspace(
        np.log10(core_radii_np[0]), np.log10(core_radii_np[-1]), 200
    )
    cse_matrix = profile.convergence_cse_1d_from(
        grid_radii=sample_radii[:, None], core_radius=core_radii_np[None, :]
    )
    convergence_np = cse_matrix @ amplitudes_np
    convergence_jax = cse_matrix @ amplitudes_jax

    # The floor is zero for an index above 0.9.
    floor = profile.cse_spec(grid_radii=np.array([0.5])).fit_floor_from(sample_radii)

    assert np.all(
        np.abs(convergence_np - convergence_jax) < 1.0e-6 * (convergence_jax + floor)
    )

    # The floor is large near the centre, so where most of the light is the convergence is
    # also compared without it.
    bright = (sample_radii > 2.0e-3 * profile.effective_radius) & (
        sample_radii < 3.0 * profile.effective_radius
    )
    assert convergence_np[bright] == pytest.approx(convergence_jax[bright], rel=1.0e-6)


@pytest.mark.parametrize(
    "profile",
    [
        ag.mp.Sersic(ell_comps=(0.2, 0.1), sersic_index=0.6),
        ag.mp.Sersic(ell_comps=(0.1, -0.05), sersic_index=1.0),
        ag.mp.Sersic(ell_comps=(0.3, 0.0), sersic_index=4.0),
        ag.mp.SersicGradient(ell_comps=(0.2, 0.1), mass_to_light_gradient=0.3),
        ag.mp.SersicGradientSph(sersic_index=1.5, mass_to_light_gradient=1.0),
    ],
    ids=[
        "sersic_ell_n0.6",
        "sersic_ell_n1",
        "sersic_ell_n4",
        "sersic_gradient_ell",
        "sersic_gradient_sph",
    ],
)
def test__deflections__numpy_matches_jax(profile):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    deflections_np = np.asarray(profile.deflections_yx_2d_from(grid=agreement_grid))

    with jax.enable_x64(True):
        deflections_jax = np.asarray(
            profile.deflections_yx_2d_from(grid=agreement_grid, xp=jnp)
        )

    difference = _deflection_magnitudes(deflections_np - deflections_jax)
    magnitude = _deflection_magnitudes(deflections_jax)

    # Measured up to 4.2e-6 (SersicGradient at r = 1e-4, where the cuspy profile
    # is carried by the smallest CSEs) and below 3e-8 elsewhere.
    assert np.all(difference < 1.0e-5 * magnitude)
