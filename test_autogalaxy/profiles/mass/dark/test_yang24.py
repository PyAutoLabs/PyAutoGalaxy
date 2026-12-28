import importlib.util

import numpy as np
import pytest

import autogalaxy as ag

from autogalaxy.profiles.mass.dark.yang24 import _yang24_parameter_ratios_from
from autogalaxy.profiles.mass.dark.yang24_mcr import _sigma_eff_over_m_from

from test_autogalaxy.profiles.mass.dark.test_kaplinghat import (
    LENSING_QUANTITIES,
    _radial_quantities,
    assert_grad_matches_finite_differences,
    assert_native_parameters_match_numpy,
    assert_physical_grad_matches_finite_differences,
    gradient_from,
)

# The `vmapped_deflections_from` path is jax-backed; these tests need jax
# installed to run (it ships via the `[optional]` extras). The NumPy-only
# Python-version matrix has no jax, so skip there rather than fail.
requires_jax = pytest.mark.skipif(
    importlib.util.find_spec("jax") is None,
    reason="requires jax (installed via the [optional] extras; absent on the NumPy-only matrix env)",
)


def test__parameter_ratios_are_exact_nfw_at_zero_tau():
    rho_s_ratio, r_s_ratio, r_c_ratio = _yang24_parameter_ratios_from(tau=0.0)

    assert rho_s_ratio == pytest.approx(1.0, abs=1.0e-12)
    assert r_s_ratio == pytest.approx(1.0, abs=1.0e-12)
    assert r_c_ratio == 0.0


def test__zero_tau_limit_matches_nfw():
    yang = ag.mp.YangSIDMSph(
        centre=(0.1, -0.2),
        kappa_s=0.2,
        scale_radius=2.0,
        tau=0.0,
    )
    nfw = ag.mp.NFWSph(centre=(0.1, -0.2), kappa_s=0.2, scale_radius=2.0)

    grid = ag.Grid2DIrregular([[0.5, 0.2], [1.0, -0.2], [2.0, 1.0]])

    assert yang.convergence_2d_from(grid=grid) == pytest.approx(
        nfw.convergence_2d_from(grid=grid).array,
        rel=1.0e-8,
    )
    assert yang.deflections_yx_2d_from(grid=grid) == pytest.approx(
        nfw.deflections_yx_2d_from(grid=grid).array,
        rel=1.0e-8,
    )


def test__evolved_halo_has_constant_density_core():
    profile = ag.mp.YangSIDMSph(
        kappa_s=0.2,
        scale_radius=2.0,
        tau=0.5,
    )

    assert profile.core_radius_evolved > 0.0

    density_centre = profile.density_3d_func(ag.ArrayIrregular([1.0e-6]))[0]

    # At the centre the beta = 4 cored form tends to the finite value
    # rho_s * r_s / r_c.
    analytic_centre = (
        profile.rho_s_evolved
        * profile.scale_radius_evolved
        / profile.core_radius_evolved
    )

    assert np.isfinite(density_centre)
    assert density_centre == pytest.approx(analytic_centre, rel=1.0e-4)

    nfw_density = ag.mp.NFWSph(kappa_s=0.2, scale_radius=2.0).density_3d_func(
        ag.ArrayIrregular([1.0e-6])
    )[0]
    assert density_centre < nfw_density


def test__tau_is_truncated_into_fitted_range():
    profile = ag.mp.YangSIDMSph(kappa_s=0.2, scale_radius=2.0, tau=1.7)
    truncated = ag.mp.YangSIDMSph(kappa_s=0.2, scale_radius=2.0, tau=1.0)

    assert profile.tau == 1.0
    assert profile.rho_s_evolved == truncated.rho_s_evolved

    assert ag.mp.YangSIDMSph(kappa_s=0.2, scale_radius=2.0, tau=-0.3).tau == 0.0


def test__lensing_quantities_are_finite_and_positive():
    profile = ag.mp.YangSIDMSph(
        kappa_s=0.2,
        scale_radius=2.0,
        tau=0.5,
    )
    grid = ag.Grid2DIrregular([[0.0, 0.0], [0.2, 0.0], [1.0, 0.0]])

    convergence = np.asarray(profile.convergence_2d_from(grid=grid).array)
    deflections = np.asarray(profile.deflections_yx_2d_from(grid=grid).array)
    potential = np.asarray(profile.potential_2d_from(grid=grid).array)

    assert np.isfinite(convergence).all()
    assert np.isfinite(deflections).all()
    assert np.isfinite(potential).all()
    assert (convergence > 0.0).all()
    assert deflections[0] == pytest.approx(np.array([0.0, 0.0]), abs=1.0e-8)


@requires_jax
def test__vmapped_deflections_match_instance_path_for_zero_tau():
    profile = ag.mp.YangSIDMSph(
        centre=(0.1, -0.2),
        kappa_s=0.2,
        scale_radius=2.0,
        tau=0.0,
    )
    grid = np.array([[0.5, 0.2], [1.0, -0.2], [2.0, 1.0]])

    params = np.array(
        [
            [
                profile.centre[0],
                profile.centre[1],
                profile.rho_s_evolved,
                profile.scale_radius_evolved,
                profile.core_radius_evolved,
            ]
        ]
    )
    mask = np.array([True])

    vmapped = ag.mp.YangSIDMSph.vmapped_deflections_from(
        grid=grid,
        params_batch=params,
        mask=mask,
    )

    np.testing.assert_allclose(
        np.asarray(vmapped),
        profile.deflections_yx_2d_from(grid=ag.Grid2DIrregular(grid)).array,
        rtol=1.0e-6,
        atol=1.0e-8,
    )


@requires_jax
def test__vmapped_deflections_match_instance_path_for_evolved_halo():
    profile = ag.mp.YangSIDMSph(
        centre=(0.1, -0.2),
        kappa_s=0.2,
        scale_radius=2.0,
        tau=0.5,
    )
    grid = np.array([[0.5, 0.2], [1.0, -0.2], [2.0, 1.0]])

    params = np.array(
        [
            [
                profile.centre[0],
                profile.centre[1],
                profile.rho_s_evolved,
                profile.scale_radius_evolved,
                profile.core_radius_evolved,
            ]
        ]
    )
    mask = np.array([True])

    vmapped = ag.mp.YangSIDMSph.vmapped_deflections_from(
        grid=grid,
        params_batch=params,
        mask=mask,
    )

    np.testing.assert_allclose(
        np.asarray(vmapped),
        profile.deflections_yx_2d_from(grid=ag.Grid2DIrregular(grid)).array,
        rtol=1.0e-12,
        atol=0.0,
    )


def test__mcr_constructor_reduces_to_nfw_when_cross_section_is_zero():
    yang = ag.mp.YangSIDMMCRLudlowSph(
        centre=(1.0, 2.0),
        mass_at_200=1.0e9,
        sigma_over_m=0.0,
        t_age=10.0,
        redshift_object=0.6,
        redshift_source=2.5,
    )
    nfw = ag.mp.NFWSph(
        centre=(1.0, 2.0),
        kappa_s=yang.kappa_s,
        scale_radius=yang.scale_radius,
    )

    grid = ag.Grid2DIrregular([[1.0, 1.0], [2.0, 2.0]])

    assert yang.tau == 0.0
    assert yang.deflections_yx_2d_from(grid=grid) == pytest.approx(
        nfw.deflections_yx_2d_from(grid=grid).array,
        rel=1.0e-8,
    )


def test__mcr_constructor_tau_increases_with_cross_section():
    taus = [
        ag.mp.YangSIDMMCRLudlowSph(
            mass_at_200=1.0e9,
            sigma_over_m=sigma_over_m,
            t_age=10.0,
            redshift_object=0.6,
            redshift_source=2.5,
        ).tau_physical
        for sigma_over_m in [1.0, 10.0, 100.0]
    ]

    assert taus[0] > 0.0
    assert taus[0] < taus[1] < taus[2]
    assert taus[1] == pytest.approx(10.0 * taus[0], rel=1.0e-8)


def test__effective_cross_section_velocity_dependence():
    nu_eff = 20.0

    constant = _sigma_eff_over_m_from(
        sigma_over_m=3.0,
        velocity_exponent=0.0,
        velocity_ref=10.0,
        nu_eff_km_s=nu_eff,
    )
    assert constant == 3.0

    # For sigma ~ v^-a quoted at a reference velocity below the halo's
    # characteristic velocity, the effective cross section is suppressed.
    suppressed = _sigma_eff_over_m_from(
        sigma_over_m=3.0,
        velocity_exponent=1.0,
        velocity_ref=10.0,
        nu_eff_km_s=nu_eff,
    )
    assert suppressed < constant

    # An a = 2 power law has the closed form (v0 / 2 nu)^2 * Gamma(3) / 6.
    analytic = 3.0 * (10.0 / (2.0 * nu_eff)) ** 2 * 2.0 / 6.0
    assert _sigma_eff_over_m_from(
        sigma_over_m=3.0,
        velocity_exponent=2.0,
        velocity_ref=10.0,
        nu_eff_km_s=nu_eff,
    ) == pytest.approx(analytic, rel=1.0e-12)

    with pytest.raises(ValueError):
        _sigma_eff_over_m_from(
            sigma_over_m=3.0,
            velocity_exponent=8.0,
            velocity_ref=10.0,
            nu_eff_km_s=nu_eff,
        )


# Pinned references (PyAutoGalaxy#778) for YangSIDMSph(kappa_s=0.05, scale_radius=1.0, tau=0.5),
# generated with mpmath (30 digits) from the closed-form density along the whole line of sight:
#
#     rho = lambda r: rho_s / (((r**4 + r_c**4)**0.25 / r_s) * (1 + r / r_s)**2)
#     pts = [0, r_c, r_s, 10*r_s, 1000*r_s, mp.inf]       # breakpoints, split at R where needed
#     kappa = 2 * mp.quad(lambda z: rho(mp.sqrt(R*R + z*z)), [0, R, r_c, r_s, ..., mp.inf])
#     alpha = (mp.quad(4 pi r^2 rho, [0, ..., R])
#              + mp.quad(lambda r: 4 pi r^2 rho(r) (1 - mp.sqrt(1 - (R/r)**2)), [R, ..., mp.inf]))
#             / (pi R)
#     psi = mp.quad(lambda r: 4 r^2 rho(r) F(R / r), [0, ..., R, ..., mp.inf])
#
# with F(u) = ln((1 + sqrt(1 - u^2)) / 2) + 1 - sqrt(1 - u^2) for u < 1 and 1 - ln 2 + ln u above,
# and (rho_s, r_s, r_c) the profile's evolved parameters.
YANG_RADII = [1e-4, 0.01, 0.1, 0.375, 1.0, 3.0, 20.0]
YANG_KAPPA = [
    0.17620088529776168,
    0.17593648819733612,
    0.16433366018931028,
    0.10518823431070518,
    0.03684235127399611,
    0.006844215703835101,
    0.00020339272446449495,
]
YANG_ALPHA = [
    1.7620091268718922e-05,
    0.0017606059367139921,
    0.01695121347835836,
    0.0496258161627715,
    0.06831505471455321,
    0.059244891042920966,
    0.02287902037207582,
]
YANG_PSI = [
    8.810046339431723e-10,
    8.806335250194252e-06,
    0.0008623552761909184,
    0.010539883344229341,
    0.049608926222242326,
    0.1797423101018287,
    0.7707731203976109,
]


def test__lensing_quantities_match_references():
    profile = ag.mp.YangSIDMSph(kappa_s=0.05, scale_radius=1.0, tau=0.5)

    for value, reference in zip(
        _radial_quantities(profile, YANG_RADII), (YANG_KAPPA, YANG_ALPHA, YANG_PSI)
    ):
        assert value == pytest.approx(reference, rel=1.0e-10, abs=0.0)


def test__mcr_constructor_matches_previous_values():
    from autogalaxy.profiles.mass.dark.ludlow16 import ludlow16_concentration

    # The Ludlow concentration for the matter density of Planck15 rounded to 0.3089, which these values were
    # computed with. It is now that of the cosmology, which differs by 1e-5.
    concentration = ludlow16_concentration(
        1.0e9 * 0.6774,
        0.6,
        h=0.6774,
        Om0=0.3089,
        Ob0=0.0486,
        Tcmb0=2.7255,
        sigma8=0.8159,
        ns=0.9667,
    )

    kwargs = dict(
        mass_at_200=1.0e9,
        sigma_over_m=10.0,
        velocity_exponent=1.0,
        t_age=10.0,
        redshift_object=0.6,
        redshift_source=2.5,
        cosmology=ag.cosmo.Planck15(),
    )
    profile = ag.mp.YangSIDMM200Sph(c200=concentration, **kwargs)

    # The values before PyAutoGalaxy#778 made the constructor traceable.
    assert profile.nu_eff == pytest.approx(12.741327283827605, rel=1.0e-12)
    assert profile.sigma_eff_over_m == pytest.approx(2.1736033306004985, rel=1.0e-12)
    assert profile.tau_physical == pytest.approx(0.015898354083742034, rel=1.0e-12)
    assert profile.core_radius_evolved == pytest.approx(
        0.056045156550085774, rel=1.0e-12
    )

    profile = ag.mp.YangSIDMMCRLudlowSph(**kwargs)
    assert profile.nu_eff == pytest.approx(12.741327283827605, rel=1.0e-5)


@requires_jax
@pytest.mark.parametrize("tau", [0.5, 0.0], ids=["evolved", "nfw_limit"])
def test__numpy_and_jax_agree(tau):
    import jax
    import jax.numpy as jnp

    profile = ag.mp.YangSIDMSph(centre=(0.1, -0.2), kappa_s=0.05, tau=tau)
    radii = [0.0, 1.0e-9, 1.0e-4, 0.03, 0.4, 1.0, 4.0]

    with jax.enable_x64(True):
        values_jax = _radial_quantities(profile, radii, xp=jnp)
    values_np = _radial_quantities(profile, radii)

    for value_np, value_jax in zip(values_np, values_jax):
        np.testing.assert_allclose(value_jax, value_np, rtol=1.0e-12, atol=0.0)


NATIVE_NAMES = ("cy", "cx", "kappa_s", "scale_radius", "tau")


@requires_jax
@pytest.mark.usefixtures("fast_jax_compiles")
@pytest.mark.parametrize("quantity", LENSING_QUANTITIES)
def test__jax_grad_matches_finite_differences(quantity):
    assert_grad_matches_finite_differences(
        cls=ag.mp.YangSIDMSph,
        names=NATIVE_NAMES,
        quantity=quantity,
        theta=[0.05, -0.1, 0.1, 1.2, 0.4],
        rtol=1.0e-6,
    )


MCR_NAMES = (
    "mass_at_200",
    "sigma_over_m",
    "velocity_exponent",
    "velocity_ref",
    "t_age",
    "redshift_object",
    "redshift_source",
)
MCR_THETA = [1.0e9, 30.0, 1.0, 10.0, 10.0, 0.6, 2.5]


@requires_jax
@pytest.mark.usefixtures("fast_jax_compiles")
def test__mcr__native_parameters_match_numpy():
    assert_native_parameters_match_numpy(
        cls=ag.mp.YangSIDMMCRLudlowSph,
        names=MCR_NAMES,
        native_names=NATIVE_NAMES,
        theta=MCR_THETA,
    )


@requires_jax
@pytest.mark.usefixtures("fast_jax_compiles")
@pytest.mark.parametrize("quantity", LENSING_QUANTITIES)
def test__mcr__jax_grad_matches_finite_differences(quantity):
    assert_physical_grad_matches_finite_differences(
        cls=ag.mp.YangSIDMMCRLudlowSph,
        names=MCR_NAMES,
        native_cls=ag.mp.YangSIDMSph,
        native_names=NATIVE_NAMES,
        quantity=quantity,
        theta=MCR_THETA,
        rtol=1.0e-6,
    )


@requires_jax
@pytest.mark.usefixtures("fast_jax_compiles")
@pytest.mark.parametrize("quantity", LENSING_QUANTITIES)
def test__jax_grad_finite_at_zero_tau(quantity):
    """sqrt(tau) has an infinite derivative at tau = 0; a double-where keeps the gradient finite."""
    gradient = gradient_from(
        ag.mp.YangSIDMSph, NATIVE_NAMES, quantity, [0.0, 0.0, 0.05, 1.0, 0.0]
    )

    assert np.all(np.isfinite(gradient))


@requires_jax
@pytest.mark.usefixtures("fast_jax_compiles")
def test__jit_constructs_profile_from_traced_parameters():
    import jax
    import jax.numpy as jnp

    grid = ag.Grid2DIrregular([(0.3, 0.7), (-0.5, 0.2), (0.0, 0.0)])

    def deflections(mass_at_200, sigma_over_m, redshift_object):
        profile = ag.mp.YangSIDMMCRLudlowSph(
            mass_at_200=mass_at_200,
            sigma_over_m=sigma_over_m,
            redshift_object=redshift_object,
        )
        return profile.deflections_yx_2d_from(grid=grid, xp=jnp).array

    with jax.enable_x64(True):
        jitted = np.asarray(jax.jit(deflections)(1.0e9, 30.0, 0.5))

    expected = ag.mp.YangSIDMMCRLudlowSph(
        mass_at_200=1.0e9, sigma_over_m=30.0, redshift_object=0.5
    ).deflections_yx_2d_from(grid=grid)

    np.testing.assert_allclose(jitted, np.asarray(expected), rtol=1.0e-12, atol=0.0)
