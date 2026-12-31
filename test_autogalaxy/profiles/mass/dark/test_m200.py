import json

import numpy as np
import pytest
from scipy.integrate import quad

import autofit as af
import autogalaxy as ag
from autogalaxy.profiles.mass.dark import mcr_util
from autonerves.dictable import from_dict, to_dict

REDSHIFTS = {"redshift_object": 0.5, "redshift_source": 1.0}

GRID = ag.Grid2DIrregular([(0.3, 0.5), (1.0, 0.4), (2.0, -1.1)])


def mass_inside_r200_from(halo, concentration, inner_slope):
    """
    The 3D mass inside `concentration` scale radii, integrated from the density profile.
    """
    _, critical_surface_density, kpc_per_arcsec = mcr_util.lensing_units_from(
        **REDSHIFTS
    )
    scale_radius_kpc = float(halo.scale_radius) * kpc_per_arcsec
    rho_s = float(halo.kappa_s) * critical_surface_density / scale_radius_kpc

    integral = quad(
        lambda x: x ** (2.0 - inner_slope) * (1.0 + x) ** (inner_slope - 3.0),
        0.0,
        concentration,
        epsrel=1e-11,
        limit=400,
    )[0]

    return 4.0 * np.pi * rho_s * scale_radius_kpc**3 * integral


@pytest.mark.parametrize("use_jax", [False, True])
@pytest.mark.parametrize("inner_slope", [0.5, 1.0, 1.5, 2.0, 2.4])
def test__gnfw__encloses_mass_at_200_inside_r200(inner_slope, use_jax):
    mass_at_200 = 1.0e13

    if use_jax:
        jnp = pytest.importorskip("jax.numpy")
        mass_at_200 = jnp.asarray(mass_at_200)

    halo = ag.mp.gNFWM200Sph(
        mass_at_200=mass_at_200, c200=5.0, inner_slope=inner_slope, **REDSHIFTS
    )

    assert mass_inside_r200_from(halo, 5.0, inner_slope) == pytest.approx(
        1.0e13, rel=1e-6
    )
    assert halo.mass_at_200_solar_masses(**REDSHIFTS) == pytest.approx(1.0e13, rel=1e-6)
    assert halo.concentration(
        redshift_profile=0.5, redshift_source=1.0
    ) == pytest.approx(5.0, rel=1e-6)


def test__nfw__is_gnfw_of_slope_one():
    nfw = ag.mp.NFWM200Sph(mass_at_200=1.0e13, c200=5.0, **REDSHIFTS)
    gnfw = ag.mp.gNFWM200Sph(mass_at_200=1.0e13, c200=5.0, **REDSHIFTS)

    assert nfw.kappa_s == pytest.approx(gnfw.kappa_s, rel=1e-12)
    assert nfw.scale_radius == pytest.approx(gnfw.scale_radius, rel=1e-12)


@pytest.mark.parametrize("mass_at_200", [1.0e8, 1.0e10, 1.0e13])
def test__relations_reproduce_the_combination_classes(mass_at_200):
    kwargs = {"mass_at_200": mass_at_200, **REDSHIFTS}
    scatter = ag.mp.Ludlow16(scatter_sigma=0.7)
    ell_comps = (0.1, 0.05)

    for halo, combination in (
        (ag.mp.NFWM200Sph(**kwargs), ag.mp.NFWMCRLudlowSph(**kwargs)),
        (
            ag.mp.NFWM200Sph(c200=ag.mp.Duffy08(), **kwargs),
            ag.mp.NFWMCRDuffySph(**kwargs),
        ),
        (
            ag.mp.NFWM200(c200=scatter, ell_comps=ell_comps, **kwargs),
            ag.mp.NFWMCRScatterLudlow(scatter_sigma=0.7, ell_comps=ell_comps, **kwargs),
        ),
        (
            ag.mp.gNFWM200(inner_slope=1.6, ell_comps=ell_comps, **kwargs),
            ag.mp.gNFWMCRLudlow(inner_slope=1.6, ell_comps=ell_comps, **kwargs),
        ),
    ):
        assert halo.kappa_s == combination.kappa_s
        assert halo.scale_radius == combination.scale_radius
        assert (
            halo.deflections_yx_2d_from(GRID).array
            == combination.deflections_yx_2d_from(GRID).array
        ).all()


def model_from(c200):
    return af.Collection(
        galaxies=af.Collection(
            lens=af.Model(
                ag.Galaxy,
                redshift=0.5,
                dark=af.Model(
                    ag.mp.gNFWM200Sph,
                    centre=(0.0, 0.0),
                    mass_at_200=af.LogUniformPrior(
                        lower_limit=1.0e12, upper_limit=1.0e14
                    ),
                    c200=c200,
                    inner_slope=af.UniformPrior(lower_limit=0.5, upper_limit=1.9),
                ),
            )
        )
    )


@pytest.mark.parametrize(
    "c200_from, total_free",
    [
        (lambda: None, 2),
        (lambda: 6.0, 2),
        (lambda: ag.mp.Duffy08(), 2),
        (lambda: ag.mp.Ludlow16(scatter_sigma=0.7), 2),
        (lambda: af.UniformPrior(lower_limit=2.0, upper_limit=20.0), 3),
        (lambda: af.Model(ag.mp.Ludlow16), 3),
    ],
)
def test__c200_in_a_model(c200_from, total_free):
    """
    Each kind of `c200` gives the right free parameters, the same halo under `jax.jit` (with the
    instance passed as an argument, as a fit does), and survives being written to JSON.
    """
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from autofit.jax.pytrees import enable_pytrees, register_model

    model = model_from(c200_from())

    assert model.prior_count == total_free

    vector = model.physical_values_from_prior_medians
    instance = model.instance_from_vector(vector)
    deflections = instance.galaxies.lens.deflections_yx_2d_from(GRID).array

    enable_pytrees()
    register_model(model)
    grid = ag.Grid2DIrregular(jnp.asarray(GRID.array))

    def deflections_from(instance):
        return instance.galaxies.lens.deflections_yx_2d_from(grid, xp=jnp).array

    traced = jax.jit(lambda v: deflections_from(model.instance_from_vector(v)))(
        jnp.asarray(vector)
    )
    crossed = jax.jit(deflections_from)(instance)

    assert np.asarray(traced) == pytest.approx(deflections, abs=1e-6)
    assert np.asarray(crossed) == pytest.approx(deflections, abs=1e-6)

    halo = instance.galaxies.lens.dark
    reloaded = from_dict(json.loads(json.dumps(to_dict(halo))))

    assert type(reloaded.c200) is type(halo.c200)
    assert reloaded.kappa_s == halo.kappa_s

    model_reloaded = af.AbstractPriorModel.from_dict(
        json.loads(json.dumps(model.dict()))
    )
    reloaded = model_reloaded.instance_from_vector(vector).galaxies.lens.dark

    assert model_reloaded.prior_count == total_free
    assert reloaded.kappa_s == halo.kappa_s


def test__gradients_match_finite_differences():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    def native_from(vector):
        halo = ag.mp.gNFWM200Sph(
            mass_at_200=10.0 ** vector[0],
            c200=ag.mp.Ludlow16(scatter_sigma=vector[1]),
            inner_slope=vector[2],
            **REDSHIFTS,
        )
        return jnp.stack([jnp.log(halo.kappa_s), jnp.log(halo.scale_radius)])

    jacobian_from = jax.jit(jax.jacfwd(native_from))
    native_from = jax.jit(native_from)

    vector = jnp.asarray([13.0, 0.5, 1.3])
    step = 1.0e-5

    differences = np.stack(
        [
            np.asarray(
                native_from(vector.at[i].add(step))
                - native_from(vector.at[i].add(-step))
            )
            / (2.0 * step)
            for i in range(3)
        ],
        axis=1,
    )

    assert np.asarray(jacobian_from(vector)) == pytest.approx(
        differences, abs=1e-6
    )


@pytest.mark.parametrize(
    "profile_from",
    [
        lambda x: ag.mp.gNFWMCRLudlow(mass_at_200=x(1.0e13), inner_slope=x(1.3)),
        lambda x: ag.mp.gNFWVirialMassConcSph(log10m_vir=x(13.0), inner_slope=x(1.3)),
        lambda x: ag.mp.gNFWM200(mass_at_200=x(1.0e13), c200=x(5.0)),
        lambda x: ag.mp.gNFWM200Sph(c200=ag.mp.Ludlow16(scatter_sigma=x(1.0))),
        lambda x: ag.mp.SersicStellarMass(effective_radius=x(0.8)),
    ],
)
def test__galaxy_deflections__parameters_are_jax_values_outside_jit(profile_from):
    """
    The deflections memo evaluates such a profile with NumPy, so it must convert the native
    parameters the constructor computed as well as the constructor's own.
    """
    jnp = pytest.importorskip("jax.numpy")

    grid = ag.Grid2DIrregular(jnp.asarray(GRID.array))

    via_jax = ag.Galaxy(redshift=0.5, mass=profile_from(jnp.asarray))
    via_numpy = ag.Galaxy(redshift=0.5, mass=profile_from(float))

    assert np.asarray(
        via_jax.deflections_yx_2d_from(grid, xp=jnp).array
    ) == pytest.approx(via_numpy.deflections_yx_2d_from(GRID).array, abs=1e-6)


def test__deflections_memo_separates_halos_by_concentration():
    """
    A `c200` which is an object still gives a memo key that follows its value.
    """

    def deflections_from(c200):
        halo = ag.mp.gNFWM200Sph(mass_at_200=1.0e13, c200=c200, **REDSHIFTS)
        via_galaxy = ag.Galaxy(redshift=0.5, dark=halo).deflections_yx_2d_from(GRID)
        assert (via_galaxy.array == halo.deflections_yx_2d_from(GRID).array).all()
        return via_galaxy.array

    low = deflections_from(ag.mp.Ludlow16(scatter_sigma=0.0))
    high = deflections_from(ag.mp.Ludlow16(scatter_sigma=1.0))

    assert (high != low).all()
