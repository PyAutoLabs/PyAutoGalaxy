import numpy as np
import pytest
from scipy.special import hyp2f1

import autogalaxy as ag
from autogalaxy.profiles.mass.abstract.backend import xp_from
from autogalaxy.profiles.mass.dark.mcr_util import (
    hyp2f1_enclosed_mass_from,
    kappa_s_and_scale_radius_for_duffy,
    kappa_s_and_scale_radius_for_ludlow,
    kappa_s_and_scale_radius_for_ludlow_gnfw,
    radius_at_200_arcsec_from,
)

INNER_SLOPES = np.linspace(0.0, 2.4, 13)
CONCENTRATIONS = np.geomspace(1.0, 200.0, 20)


def test__hyp2f1_enclosed_mass_from__numpy_is_scipy():
    for inner_slope in INNER_SLOPES:
        a = 3.0 - inner_slope
        for c in CONCENTRATIONS:
            assert hyp2f1_enclosed_mass_from(a=a, concentration=c) == hyp2f1(
                a, a, a + 1.0, -c
            )


def test__hyp2f1_enclosed_mass_from__jax_jit_matches_scipy():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    a, c = np.meshgrid(3.0 - INNER_SLOPES, CONCENTRATIONS)

    values = jax.jit(
        lambda a, c: hyp2f1_enclosed_mass_from(a=a, concentration=c, xp=jnp)
    )(jnp.array(a), jnp.array(c))

    assert np.asarray(values) == pytest.approx(hyp2f1(a, a, a + 1.0, -c), rel=1.0e-12)


LUDLOW_KWARGS = dict(
    mass_at_200=1.3e12, scatter_sigma=0.7, redshift_object=0.5, redshift_source=1.0
)
LUDLOW_GNFW_KWARGS = dict(**LUDLOW_KWARGS, inner_slope=1.3)
DUFFY_KWARGS = dict(mass_at_200=1.3e12, redshift_object=0.5, redshift_source=1.0)


def _assert_jax_over_one_input_matches_numpy(values_from, value):
    """
    Check `values_from` under JAX with its single input traced: its values against the NumPy path, and its
    forward and reverse mode gradients against a central finite difference of the NumPy path.
    """
    jax = pytest.importorskip("jax")

    jax.config.update("jax_enable_x64", True)

    # One compiled program: outside `jax.jit`, JAX compiles each of the ~100 operations of a derivative on its own.
    values, *jacobians = jax.jit(
        lambda value: (
            values_from(value),
            jax.jacfwd(values_from)(value),
            jax.jacrev(values_from)(value),
        )
    )(value)

    assert np.asarray(values) == pytest.approx(
        np.asarray(values_from(value)), rel=1.0e-10
    )

    step = 1.0e-4 * value

    gradient_numpy = (
        np.asarray(values_from(value + step)) - np.asarray(values_from(value - step))
    ) / (2.0 * step)

    for jacobian in jacobians:
        # Per fractional change of the input: d(kappa_s) / d(mass_at_200) is only 1e-14 per solar mass.
        assert value * np.asarray(jacobian) == pytest.approx(
            value * gradient_numpy, rel=1.0e-5, abs=1.0e-9
        )


@pytest.mark.parametrize(
    "function, kwargs, name",
    [
        (function, kwargs, name)
        for function, kwargs in [
            (kappa_s_and_scale_radius_for_ludlow, LUDLOW_KWARGS),
            (kappa_s_and_scale_radius_for_ludlow_gnfw, LUDLOW_GNFW_KWARGS),
            (kappa_s_and_scale_radius_for_duffy, DUFFY_KWARGS),
        ]
        for name in kwargs
    ],
)
def test__kappa_s_and_scale_radius_for_relation__jax_over_any_one_input_matches_numpy(
    function, kwargs, name
):
    """
    Any one input can be the free parameter of a fit while the others are fixed numbers, so each must select the
    JAX backend by itself.
    """
    _assert_jax_over_one_input_matches_numpy(
        values_from=lambda value: function(**{**kwargs, name: value}),
        value=kwargs[name],
    )


@pytest.mark.parametrize("name", ["radius_at_200", "redshift_object"])
def test__radius_at_200_arcsec_from__jax_over_any_one_input_matches_numpy(name):
    """
    The backend was selected from the radius alone, so a free redshift with a fixed radius raised a
    `ConcretizationTypeError`.
    """
    kwargs = dict(radius_at_200=200.0, redshift_object=0.5)

    _assert_jax_over_one_input_matches_numpy(
        values_from=lambda value: radius_at_200_arcsec_from(**{**kwargs, name: value}),
        value=kwargs[name],
    )


@pytest.mark.parametrize(
    "cls", [ag.mp.NFWMCRScatterLudlowSph, ag.mp.NFWTruncatedMCRScatterLudlowSph]
)
def test__mcr_scatter_profile__fixed_mass_and_free_scatter__jax_matches_numpy(cls):
    grid = ag.Grid2DIrregular([(0.3, 0.4), (1.1, -0.7), (-2.0, 0.5)])

    def deflections_from(scatter_sigma):
        return (
            cls(**{**LUDLOW_KWARGS, "scatter_sigma": scatter_sigma})
            .deflections_yx_2d_from(grid=grid, xp=xp_from(scatter_sigma))
            .array
        )

    _assert_jax_over_one_input_matches_numpy(values_from=deflections_from, value=0.7)
