import numpy as np
import pytest
from scipy.integrate import quad

import autofit as af
import autogalaxy as ag
from autogalaxy.profiles.mass.dark import mcr_util

REDSHIFTS = {"redshift_object": 0.5, "redshift_source": 1.0}

GRID = ag.Grid2DIrregular([(0.3, 0.5), (1.0, 0.4), (2.0, -1.1)])


@pytest.mark.parametrize("use_jax", [False, True])
@pytest.mark.parametrize("f_c", [1.0e-4, 0.01, 0.1, 0.3, 0.5])
def test__cnfw__encloses_mass_at_200_inside_r200(f_c, use_jax):
    mass_at_200 = 1.0e13

    if use_jax:
        mass_at_200 = pytest.importorskip("jax.numpy").asarray(mass_at_200)

    halo = ag.mp.cNFWM200Sph(mass_at_200=mass_at_200, c200=5.0, f_c=f_c, **REDSHIFTS)

    _, critical_surface_density, kpc_per_arcsec = mcr_util.lensing_units_from(
        **REDSHIFTS
    )
    scale_radius_kpc = float(halo.scale_radius) * kpc_per_arcsec
    rho_s = float(halo.kappa_s) * critical_surface_density / scale_radius_kpc
    integral = quad(
        lambda x: x**2 / ((x + f_c) * (1.0 + x) ** 2), 0.0, 5.0, epsrel=1e-11, limit=400
    )[0]

    assert 4.0 * np.pi * rho_s * scale_radius_kpc**3 * integral == pytest.approx(
        1.0e13, rel=1e-6
    )
    assert float(halo.core_radius) == pytest.approx(
        f_c * float(halo.scale_radius), rel=1e-12
    )


def test__cnfw__small_core_is_nfw():
    cored = ag.mp.cNFWM200Sph(mass_at_200=1.0e13, f_c=1.0e-8, **REDSHIFTS)
    nfw = ag.mp.NFWM200Sph(mass_at_200=1.0e13, **REDSHIFTS)

    assert cored.kappa_s == pytest.approx(nfw.kappa_s, rel=1e-6)
    assert cored.scale_radius == nfw.scale_radius


@pytest.mark.parametrize("mass_at_200", [1.0e8, 1.0e10, 1.0e13])
def test__truncated_and_sidm_halos_reproduce_the_combination_classes(mass_at_200):
    """
    The default `c200` is the Ludlow relation of the combination classes. It passes through a log10
    for its scatter, which the self-interacting combination classes do not have, hence the tolerance.
    """
    kwargs = {"mass_at_200": mass_at_200, **REDSHIFTS}
    sidm = {"sigma_over_m": 2.0, "t_age": 8.0}
    velocity = {"velocity_exponent": 1.0, "velocity_ref": 30.0}

    for halo, combination, names in (
        (
            ag.mp.NFWTruncatedM200Sph(**kwargs),
            ag.mp.NFWTruncatedMCRLudlowSph(**kwargs),
            ("truncation_radius",),
        ),
        (
            ag.mp.NFWTruncatedM200Sph(c200=ag.mp.Duffy08(), **kwargs),
            ag.mp.NFWTruncatedMCRDuffySph(**kwargs),
            ("truncation_radius",),
        ),
        (
            ag.mp.KaplinghatCoredNFWM200Sph(**sidm, **kwargs),
            ag.mp.KaplinghatCoredNFWMCRLudlowSph(**sidm, **kwargs),
            ("interaction_radius",),
        ),
        (
            ag.mp.YangSIDMM200Sph(**sidm, **velocity, **kwargs),
            ag.mp.YangSIDMMCRLudlowSph(**sidm, **velocity, **kwargs),
            ("tau", "tau_physical", "nu_eff", "sigma_eff_over_m"),
        ),
    ):
        for name in ("kappa_s", "scale_radius") + names:
            assert getattr(halo, name) == pytest.approx(
                getattr(combination, name), rel=1e-12
            )

        assert halo.deflections_yx_2d_from(GRID).array == pytest.approx(
            combination.deflections_yx_2d_from(GRID).array, rel=1e-8
        )


def test__truncation_factor_is_in_units_of_r200():
    halo = ag.mp.NFWTruncatedM200Sph(
        mass_at_200=1.0e10, c200=8.0, truncation_factor=0.5, **REDSHIFTS
    )

    assert halo.truncation_radius / halo.scale_radius == pytest.approx(4.0, rel=1e-12)


@pytest.mark.parametrize(
    "cls",
    [
        ag.mp.cNFWM200,
        ag.mp.cNFWM200Sph,
        ag.mp.NFWTruncatedM200Sph,
        ag.mp.KaplinghatCoredNFWM200Sph,
        ag.mp.YangSIDMM200Sph,
    ],
)
@pytest.mark.parametrize("c200", ["number", "relation"])
def test__model_with_free_mass_and_concentration_under_jit(cls, c200):
    """
    The mass and the concentration (or the scatter of its relation) are free together, and `jit`
    gives the NumPy deflections and finite gradients.
    """
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    model = af.Model(
        cls,
        centre=(0.0, 0.0),
        mass_at_200=af.LogUniformPrior(lower_limit=1.0e9, upper_limit=1.0e11),
        c200=(
            af.UniformPrior(lower_limit=5.0, upper_limit=15.0)
            if c200 == "number"
            else af.Model(
                ag.mp.Ludlow16, scatter_sigma=af.GaussianPrior(mean=0.5, sigma=1.0)
            )
        ),
        **(
            {"sigma_over_m": 2.0, "t_age": 8.0} if "sigma_over_m" in dir_of(cls) else {}
        ),
        **(
            {"velocity_exponent": 0.0, "velocity_ref": 10.0}
            if "velocity_ref" in dir_of(cls)
            else {}
        ),
        **({"f_c": 0.1} if "f_c" in dir_of(cls) else {}),
        **({"ell_comps": (0.1, 0.05)} if "ell_comps" in dir_of(cls) else {}),
    )

    assert model.prior_count == 2

    vector = model.physical_values_from_prior_medians
    grid = ag.Grid2DIrregular(jnp.asarray(GRID.array))

    def deflections_from(vector):
        profile = model.instance_from_vector(vector)
        return profile.deflections_yx_2d_from(grid, xp=jnp).array

    expected = model.instance_from_vector(vector).deflections_yx_2d_from(GRID).array

    assert np.asarray(jax.jit(deflections_from)(jnp.asarray(vector))) == pytest.approx(
        expected, rel=1e-4, abs=1e-8
    )
    assert np.isfinite(
        np.asarray(jax.jit(jax.jacrev(deflections_from))(jnp.asarray(vector)))
    ).all()


def dir_of(cls):
    """
    The names of the constructor arguments of a class.
    """
    import inspect

    return set(inspect.signature(cls).parameters)
