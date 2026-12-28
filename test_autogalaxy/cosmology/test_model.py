import pytest
import numpy as np

import autofit as af
import autogalaxy as ag


def test__arcsec_to_kpc_conversion():

    cosmology = ag.cosmology.Planck15()

    arcsec_per_kpc = cosmology.arcsec_per_kpc_from(redshift=0.1)

    assert arcsec_per_kpc == pytest.approx(0.525060, 1e-5)

    kpc_per_arcsec = cosmology.kpc_per_arcsec_from(redshift=0.1)

    assert kpc_per_arcsec == pytest.approx(1.904544, 1e-5)

    arcsec_per_kpc = cosmology.arcsec_per_kpc_from(redshift=1.0)

    assert arcsec_per_kpc == pytest.approx(0.1214785, 5e-5)

    kpc_per_arcsec = cosmology.kpc_per_arcsec_from(redshift=1.0)

    assert kpc_per_arcsec == pytest.approx(8.231907, 5e-5)


def test__angular_diameter_distance_z1z2():

    cosmology = ag.cosmology.FlatLambdaCDM(H0=70, Om0=0.3, Tcmb0=2.725, m_nu=0.0)

    angular_diameter_distance = cosmology.angular_diameter_distance_kpc_z1z2(0.1, 1.0)

    assert angular_diameter_distance == pytest.approx(1442537.80833, 1.0e-4)


def test__angular_diameter_distances():

    cosmology = ag.cosmology.Planck15()

    angular_diameter_distance_to_earth_kpc = (
        cosmology.angular_diameter_distance_to_earth_in_kpc_from(redshift=0.1)
    )

    assert angular_diameter_distance_to_earth_kpc == pytest.approx(392840, 1e-5)

    angular_diameter_distance_between_redshifts_kpc = (
        cosmology.angular_diameter_distance_between_redshifts_in_kpc_from(
            redshift_0=0.1, redshift_1=1.0
        )
    )

    assert angular_diameter_distance_between_redshifts_kpc == pytest.approx(
        1481890.4, 5e-5
    )


def test__cosmic_average_densities_solar_mass_per_kpc3():

    cosmology = ag.cosmology.Planck15()

    cosmic_average_density = cosmology.cosmic_average_density_from(redshift=0.6)

    assert cosmic_average_density == pytest.approx(81280.09116133313, 1.0e-4)

    cosmic_average_density = cosmology.cosmic_average_density_solar_mass_per_kpc3_from(
        redshift=0.6
    )

    assert cosmic_average_density == pytest.approx(249.20874, 1.0e-4)


def test__critical_surface_mass_densities():

    cosmology = ag.cosmology.Planck15()

    critical_surface_density = (
        cosmology.critical_surface_density_between_redshifts_from(
            redshift_0=0.1, redshift_1=1.0
        )
    )

    assert critical_surface_density == pytest.approx(17593241668, 1e-2)

    critical_surface_density = (
        cosmology.critical_surface_density_between_redshifts_solar_mass_per_kpc2_from(
            redshift_0=0.1, redshift_1=1.0
        )
    )

    assert critical_surface_density == pytest.approx(4.85e9, 1e-2)


def test__critical_surface_density():

    cosmology = ag.cosmology.FlatLambdaCDM()

    critical_surface_density = (
        cosmology.critical_surface_density_between_redshifts_from(
            redshift_0=0.1, redshift_1=1.0
        )
    )

    assert critical_surface_density == pytest.approx(17613991217.945473, 1.0e-4)


def test__scaling_factor_between_redshifts_from():

    cosmology = ag.cosmology.FlatLambdaCDM()

    scaling_factor = cosmology.scaling_factor_between_redshifts_from(
        redshift_0=0.5, redshift_1=1.0, redshift_final=2.0
    )

    assert scaling_factor == pytest.approx(0.6739452581456, 1e-4)


def test__luminosity_distance():

    cosmology = ag.cosmology.Planck15()

    # D_A(0, 0.1) = 392840 kpc = 392.840 Mpc (verified by test__angular_diameter_distances)
    # D_L(0.1) = (1 + 0.1)^2 * 392.840 = 1.21 * 392.840 = 475.3364 Mpc
    luminosity_distance = cosmology.luminosity_distance(z=0.1)

    assert luminosity_distance == pytest.approx(475.336, 1e-4)


def test__velocity_dispersion_from():

    cosmology = ag.cosmology.Planck15()

    velocity_dispersion = cosmology.velocity_dispersion_from(
        redshift_0=0.5, redshift_1=1.0, einstein_radius=1.0
    )

    assert velocity_dispersion == pytest.approx(284.935499691701, 1.0e-4)

    velocity_dispersion = cosmology.velocity_dispersion_from(
        redshift_0=0.5, redshift_1=1.0, einstein_radius=2.0
    )

    assert velocity_dispersion == pytest.approx(np.sqrt(2) * 284.935499691701, 1.0e-4)


def test__default_cosmology_is_planck18():
    cosmology = ag.cosmo.default_cosmology()

    assert type(cosmology) is ag.cosmo.Planck18
    assert ag.cosmo.is_same_cosmology(cosmology, ag.cosmo.FlatLambdaCDM())

    # Each call gives a new object, so changing one does not change the default.
    cosmology.H0 = 50.0
    assert ag.cosmo.default_cosmology().H0 == 67.66


def angular_diameter_distance_z1z2_from(reference, z1, z2):
    """
    The angular diameter distance in Mpc between two redshifts of a flat astropy cosmology.

    Astropy 8 deprecated `angular_diameter_distance_z1z2` for a two-redshift call of `angular_diameter_distance` which
    earlier versions do not have, so it is formed from the comoving distances, which every version has.
    """
    assert reference.Ok0 == 0.0

    return (
        reference.comoving_distance(z2).value - reference.comoving_distance(z1).value
    ) / (1.0 + z2)


@pytest.mark.parametrize("name", ["Planck15", "Planck18"])
def test__planck_cosmologies_match_astropy(name):
    astropy_cosmology = pytest.importorskip("astropy.cosmology")

    cosmology = getattr(ag.cosmo, name)()
    reference = getattr(astropy_cosmology, name)

    for z1, z2 in [(0.0, 0.5), (0.5, 2.0), (1.0, 6.0)]:
        assert cosmology.angular_diameter_distance_kpc_z1z2(z1, z2) == pytest.approx(
            1.0e3 * angular_diameter_distance_z1z2_from(reference, z1, z2), rel=5.0e-5
        )

    assert cosmology.Om0_total_from() == pytest.approx(
        reference.Om0 + reference.Onu0, rel=5.0e-4
    )
    assert cosmology.Ob0 == reference.Ob0
    assert cosmology.sigma8 == reference.meta["sigma8"]
    assert cosmology.ns == reference.meta["n"]


def test__flat_wcdm_matches_astropy():
    astropy_cosmology = pytest.importorskip("astropy.cosmology")

    kwargs = dict(H0=70.0, Om0=0.3, w0=-0.8, Tcmb0=2.7255, Neff=3.046)

    cosmology = ag.cosmo.FlatwCDM(m_nu=0.0, **kwargs)
    reference = astropy_cosmology.FlatwCDM(**kwargs)

    assert cosmology.angular_diameter_distance_kpc_z1z2(0.5, 2.0) == pytest.approx(
        1.0e3 * angular_diameter_distance_z1z2_from(reference, 0.5, 2.0), rel=1.0e-5
    )
    assert ag.cosmo.is_same_cosmology(ag.cosmo.FlatwCDM(), ag.cosmo.FlatLambdaCDM())


def test__scalar_neutrino_mass_is_the_sum_in_one_species():
    kwargs = dict(redshift=1.0)

    cosmology = ag.cosmo.FlatLambdaCDM(m_nu=0.06)
    cosmology_list = ag.cosmo.FlatLambdaCDM(m_nu=[0.0, 0.0, 0.06])

    assert cosmology.kpc_per_arcsec_from(**kwargs) == pytest.approx(
        cosmology_list.kpc_per_arcsec_from(**kwargs), rel=1.0e-14
    )


def test__distance_follows_a_parameter_changed_after_construction():
    cosmology = ag.cosmo.Planck18()
    cosmology.angular_diameter_distance_kpc_z1z2(0.0, 1.0)
    cosmology.H0 = 50.0

    assert cosmology.angular_diameter_distance_kpc_z1z2(0.0, 1.0) == ag.cosmo.Planck18(
        H0=50.0
    ).angular_diameter_distance_kpc_z1z2(0.0, 1.0)


@pytest.mark.parametrize("cls", [ag.cosmo.Planck15, ag.cosmo.Planck18])
def test__model_of_a_named_cosmology_has_its_values_and_can_be_freed(cls):
    model = af.Model(cls)

    assert model.prior_count == 0
    assert ag.cosmo.is_same_cosmology(model.instance_from_prior_medians(), cls())

    model.Om0 = af.UniformPrior(lower_limit=0.1, upper_limit=0.5)

    assert model.prior_count == 1
    assert ag.cosmo.is_same_cosmology(model.instance_from_prior_medians(), cls(Om0=0.3))


@pytest.mark.parametrize("name", ["H0", "Om0", "w0", "Tcmb0", "Neff", "m_nu"])
@pytest.mark.parametrize("x64", [True, False])
def test__every_parameter_can_be_traced_by_jax(name, x64):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    def critical_surface_density_from(value, xp=jnp):
        return ag.cosmo.FlatwCDM(
            **{name: value}
        ).critical_surface_density_between_redshifts_solar_mass_per_kpc2_from(
            redshift_0=0.5, redshift_1=1.0, xp=xp
        )

    value = getattr(ag.cosmo.FlatwCDM(), name)
    step = 1.0e-3 * abs(value)

    with jax.enable_x64(x64):
        jitted = float(jax.jit(critical_surface_density_from)(value))
        gradient = float(jax.grad(critical_surface_density_from)(value))

    finite_difference = (
        critical_surface_density_from(value + step, xp=np)
        - critical_surface_density_from(value - step, xp=np)
    ) / (2.0 * step)

    # Single precision was NaN, because the density in SI units overflows it.
    assert jitted == pytest.approx(
        critical_surface_density_from(value, xp=np), rel=1.0e-12 if x64 else 1.0e-5
    )
    assert gradient == pytest.approx(finite_difference, rel=1.0e-5 if x64 else 2.0e-2)


def test__angular_diameter_distance__jax_uses_the_stored_number_unless_traced():
    """
    Between fixed redshifts the compiled function holds the distance as a number, and not the integral over
    redshift. Traced redshifts and cosmological parameters are still integrated, so they have a gradient.
    """
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    cosmology = ag.cosmo.FlatwCDM(H0=70.0, Om0=0.3, w0=-0.9)

    def scaling_factor_from(redshift, cosmology=cosmology):
        return cosmology.scaling_factor_between_redshifts_from(
            redshift_0=0.5, redshift_1=redshift, redshift_final=2.0, xp=jnp
        )

    expected = cosmology.scaling_factor_between_redshifts_from(
        redshift_0=0.5, redshift_1=1.0, redshift_final=2.0
    )

    assert "8193" not in str(jax.make_jaxpr(lambda: scaling_factor_from(1.0))())
    assert "8193" in str(jax.make_jaxpr(scaling_factor_from)(1.0))

    assert jax.jit(lambda: scaling_factor_from(1.0))() == pytest.approx(
        expected, rel=1.0e-12
    )
    assert jax.jit(scaling_factor_from)(1.0) == pytest.approx(expected, rel=1.0e-12)
    assert jax.grad(scaling_factor_from)(1.0) > 0.0

    for name, value in (("H0", 70.0), ("Om0", 0.3), ("w0", -0.9), ("m_nu", 0.06)):
        parameters = {"H0": 70.0, "Om0": 0.3, "w0": -0.9, "m_nu": 0.06}

        def factor_of_parameter_from(parameter):
            return scaling_factor_from(
                1.0, cosmology=ag.cosmo.FlatwCDM(**{**parameters, name: parameter})
            )

        assert "8193" in str(jax.make_jaxpr(factor_of_parameter_from)(value))
        assert jax.jit(factor_of_parameter_from)(value) == pytest.approx(
            expected, rel=1.0e-12
        )
