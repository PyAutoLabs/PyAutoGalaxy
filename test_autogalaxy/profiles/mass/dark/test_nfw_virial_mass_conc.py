import numpy as np
import pytest

import autogalaxy as ag


def test__kappa_s_and_scale_radius__numpy_values():
    mp = ag.mp.NFWVirialMassConcSph(
        virial_mass=1e10,
        concentration=20.0,
        redshift_object=0.5,
        redshift_source=1.0,
        cosmology=ag.cosmo.Planck15(),
    )

    assert mp.kappa_s == pytest.approx(0.03545305365717094, 1.0e-8)
    assert mp.scale_radius == pytest.approx(0.30064229478964527, 1.0e-8)


def test__deflections_yx_2d_from__jax_jit_over_mass_and_concentration_matches_numpy():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    grid = ag.Grid2D.uniform(shape_native=(10, 10), pixel_scales=0.1)

    kwargs = dict(centre=(0.1, -0.2), redshift_object=0.222, redshift_source=0.609)

    deflections_numpy = ag.mp.NFWVirialMassConcSph(
        virial_mass=10.0**9.5, concentration=50.0, **kwargs
    ).deflections_yx_2d_from(grid=grid)

    @jax.jit
    def deflections_from(virial_mass, concentration):
        mp = ag.mp.NFWVirialMassConcSph(
            virial_mass=virial_mass, concentration=concentration, **kwargs
        )
        return mp.deflections_yx_2d_from(grid=grid, xp=jnp).array

    deflections_jax = deflections_from(10.0**9.5, 50.0)

    assert np.asarray(deflections_jax) == pytest.approx(
        np.asarray(deflections_numpy), rel=1.0e-10
    )


@pytest.mark.parametrize(
    "name",
    [
        "virial_mass",
        "concentration",
        "virial_overdens",
        "redshift_object",
        "redshift_source",
    ],
)
def test__kappa_s_and_scale_radius__jax_jit_over_any_one_input_matches_numpy(name):
    """
    Any one input can be the free parameter of a fit while the others are fixed numbers, so each must select the
    JAX backend by itself. The gradient is checked against a central finite difference of the NumPy path.
    """
    jax = pytest.importorskip("jax")

    from autogalaxy.profiles.mass.dark.nfw_virial_mass_conc import (
        kappa_s_and_scale_radius,
    )

    jax.config.update("jax_enable_x64", True)

    kwargs = dict(
        virial_mass=1.0e10,
        concentration=20.0,
        virial_overdens=200.0,
        redshift_object=0.5,
        redshift_source=1.0,
    )

    def values_from(value):
        return kappa_s_and_scale_radius(**{**kwargs, name: value})

    value = kwargs[name]

    values_jax = jax.jit(values_from)(value)

    assert np.asarray(values_jax) == pytest.approx(
        np.asarray(values_from(value)), rel=1.0e-8
    )

    step = 1.0e-4 * value

    gradient_numpy = (
        np.asarray(values_from(value + step)) - np.asarray(values_from(value - step))
    ) / (2.0 * step)

    gradient_jax = np.asarray(jax.jacfwd(values_from)(value))

    # Per fractional change of the input: d(kappa_s) / d(virial_mass) is only 1e-12 per solar mass.
    assert value * gradient_jax == pytest.approx(
        value * gradient_numpy, rel=1.0e-5, abs=1.0e-9
    )
