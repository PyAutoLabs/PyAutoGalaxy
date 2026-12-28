"""
The cosmology of mass profiles with physical parameters (see `profiles.mass.abstract.cosmology`).
"""

import inspect

import numpy as np
import pytest

import autofit as af
import autogalaxy as ag
from autogalaxy.profiles.mass.abstract.cosmology import galaxies_in_cosmology_from

grid = ag.Grid2DIrregular([(1.0, 0.5), (0.3, -1.2)])

COSMOLOGY = ag.cosmo.FlatLambdaCDM(H0=50.0, Om0=0.3)

PROFILE_CLASSES = [
    cls
    for _, cls in sorted(vars(ag.mp).items())
    if inspect.isclass(cls)
    and issubclass(cls, ag.mp.MassProfile)
    and "cosmology" in inspect.signature(cls.__init__).parameters
]


def deflections_from(profile):
    return np.array(profile.deflections_yx_2d_from(grid=grid))


def profile_in_cosmology_from(profile, cosmology):
    galaxies = [ag.Galaxy(redshift=0.5, mass=profile)]
    return galaxies_in_cosmology_from(galaxies=galaxies, cosmology=cosmology)[0].mass


def test__every_profile_with_a_source_redshift_has_an_optional_cosmology():
    for cls in vars(ag.mp).values():
        if not inspect.isclass(cls):
            continue

        parameters = inspect.signature(cls.__init__).parameters

        if "redshift_source" in parameters:
            assert parameters["cosmology"].default is None, cls


@pytest.mark.parametrize("cls", PROFILE_CLASSES)
def test__profile_without_a_cosmology_follows_the_lens_system(cls):
    profile = cls(centre=(0.01, 0.02))
    deflections = deflections_from(profile)

    in_system = profile_in_cosmology_from(profile, COSMOLOGY)
    expected = deflections_from(cls(centre=(0.01, 0.02), cosmology=COSMOLOGY))

    assert deflections_from(in_system) == pytest.approx(expected, rel=1.0e-12)
    assert not np.allclose(expected, deflections, rtol=1.0e-6)

    # The user's profile is not changed, and the copy follows the next system it is put in.
    assert (deflections_from(profile) == deflections).all()
    assert in_system.cosmology is None
    assert in_system.cosmology_in_use is COSMOLOGY

    in_default = profile_in_cosmology_from(in_system, ag.cosmo.default_cosmology())
    assert deflections_from(in_default) == pytest.approx(deflections, rel=1.0e-12)


def test__same_cosmology__galaxies_are_not_copied():
    galaxies = [ag.Galaxy(redshift=0.5, mass=ag.mp.NFWM200Sph())]

    assert (
        galaxies_in_cosmology_from(galaxies, cosmology=ag.cosmo.Planck18()) is galaxies
    )
    assert (
        galaxies_in_cosmology_from(galaxies, cosmology=ag.cosmo.FlatLambdaCDM())
        is galaxies
    )


def test__copied_galaxy_is_equal_to_the_input_and_keeps_its_other_attributes():
    galaxy = ag.Galaxy(
        redshift=0.5, bulge=ag.lp.Sersic(), mass=ag.mp.gNFWVirialMassConcSph()
    )
    copied = galaxies_in_cosmology_from([galaxy], cosmology=COSMOLOGY)[0]

    assert copied is not galaxy
    assert copied == galaxy
    assert {galaxy: 1}[copied] == 1
    assert copied.bulge is galaxy.bulge


def test__profile_given_another_cosmology_raises():
    profile = ag.mp.NFWM200Sph(cosmology=ag.cosmo.Planck15())

    assert profile_in_cosmology_from(profile, ag.cosmo.Planck15()) is profile

    with pytest.raises(ag.exc.ProfileException, match="cosmology"):
        profile_in_cosmology_from(profile, COSMOLOGY)


def test__profiles_inside_other_objects_follow_the_lens_system():
    expected = ag.mp.NFWM200Sph(cosmology=COSMOLOGY).kappa_s

    basis = ag.lp_basis.Basis(profile_list=[ag.mp.NFWM200Sph(), ag.mp.IsothermalSph()])
    in_system = profile_in_cosmology_from(basis, COSMOLOGY)

    assert in_system.profile_list[0].kappa_s == expected
    assert in_system.profile_list[1] is basis.profile_list[1]
    assert basis.profile_list[0].kappa_s != expected

    frame = ag.mp.MassSheetFrame(profile_list=[ag.mp.NFWM200Sph()])
    assert (
        profile_in_cosmology_from(frame, COSMOLOGY).profile_list[0].kappa_s == expected
    )

    field = ag.MassField(redshift=0.5, halo=ag.mp.NFWM200Sph())
    assert galaxies_in_cosmology_from([field], COSMOLOGY)[0].halo.kappa_s == expected


def test__model_instance_keeps_its_names():
    model = af.Collection(
        lens=af.Model(ag.Galaxy, redshift=0.5, mass=ag.mp.NFWM200Sph),
        source=af.Model(ag.Galaxy, redshift=1.0),
    )
    instance = model.instance_from_prior_medians()
    galaxies = galaxies_in_cosmology_from(instance, cosmology=COSMOLOGY)

    assert galaxies.lens.mass.cosmology_in_use is COSMOLOGY
    assert galaxies.source is instance.source


def test__model_composition_does_not_change():
    model = af.Model(ag.mp.NFWM200Sph)

    # centre (x2) and mass_at_200.
    assert model.prior_count == 3
    assert model.cosmology is None


def test__mass_is_that_which_was_input_in_the_cosmology_of_the_profile():
    profile = ag.mp.NFWM200Sph(mass_at_200=1.0e13, c200=6.0)
    in_system = profile_in_cosmology_from(profile, COSMOLOGY)

    for mp in (profile, in_system):
        assert mp.mass_at_200_solar_masses(
            redshift_object=0.5, redshift_source=1.0
        ) == pytest.approx(1.0e13, rel=1.0e-6)


def test__dpie__h0_and_om0_are_deprecated():
    with pytest.warns(FutureWarning, match="deprecated"):
        profile = ag.mp.dPIEMassSph(H0=70.0, Om0=0.3)

    expected = ag.mp.dPIEMassSph(
        cosmology=ag.cosmo.FlatLambdaCDM(H0=70.0, Om0=0.3, m_nu=0.0)
    )

    assert profile.b0 == expected.b0

    # A cosmology set by the deprecated parameters does not follow the system, as before.
    assert profile_in_cosmology_from(profile, COSMOLOGY) is profile

    with pytest.raises(ValueError, match="both"):
        ag.mp.dPIEMassSph(H0=70.0, cosmology=COSMOLOGY)


@pytest.mark.parametrize(
    "cls",
    [
        ag.mp.NFWMCRLudlowSph,
        ag.mp.NFWMCRDuffySph,
        ag.mp.dPIEMassSph,
        ag.mp.dPIEMassSigma0,
        ag.mp.dPIEMassSigma0Sph,
        ag.mp.SMBH,
    ],
)
@pytest.mark.usefixtures("fast_jax_compiles")
def test__free_cosmology__jax_gradient_matches_finite_differences(cls):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    profile = cls()

    def deflections_sum_from(om0, xp=jnp):
        in_system = profile_in_cosmology_from(profile, ag.cosmo.Planck18(Om0=om0))
        return xp.sum(in_system.deflections_yx_2d_from(grid=grid, xp=xp).array ** 2.0)

    with jax.enable_x64(True):
        gradient = float(jax.jit(jax.grad(deflections_sum_from))(0.3))

    finite_difference = (
        deflections_sum_from(0.3001, xp=np) - deflections_sum_from(0.2999, xp=np)
    ) / 0.0002

    assert gradient == pytest.approx(finite_difference, rel=1.0e-5)


def test__concentration_relation_defined_without_a_cosmology():
    class Relation(ag.mp.ConcentrationRelation):
        def concentration_from(self, mass_at_200, redshift_object, xp=np):
            return 8.0

    assert (
        ag.mp.NFWM200Sph(c200=Relation(), cosmology=COSMOLOGY).kappa_s
        == ag.mp.NFWM200Sph(c200=8.0, cosmology=COSMOLOGY).kappa_s
    )


def test__ludlow_relation_follows_every_parameter_of_the_cosmology():
    def concentration_from(**kwargs):
        return ag.mp.Ludlow16().concentration_from(
            mass_at_200=1.0e12,
            redshift_object=0.5,
            cosmology=ag.cosmo.Planck18(**kwargs),
        )

    concentration = concentration_from()

    for name, value in dict(H0=75.0, Om0=0.25, Ob0=0.06, sigma8=0.7, ns=0.9).items():
        assert concentration_from(**{name: value}) != pytest.approx(
            concentration, rel=1.0e-3
        )
