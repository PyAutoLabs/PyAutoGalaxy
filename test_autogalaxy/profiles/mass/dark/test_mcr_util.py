import numpy as np
import pytest
from scipy.special import hyp2f1

from autogalaxy.profiles.mass.dark.mcr_util import hyp2f1_enclosed_mass_from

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
