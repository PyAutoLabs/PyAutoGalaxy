"""
The sum over the cored steep ellipsoids (CSEs) of a mass profile, which JAX evaluates as one
array and NumPy as a loop (see `MassProfileCSE.sum_over_cses_from`).
"""

import numpy as np
import pytest

import autogalaxy as ag

jax = pytest.importorskip("jax")
jnp = jax.numpy

GRID = ag.Grid2DIrregular([(1.0, 0.5), (0.3, -1.1), (-0.02, 0.01), (-2.0, 2.5)])

METHODS = ["deflections_2d_via_cse_from", "potential_2d_via_cse_from"]


def sersic_from(params):
    return ag.mp.Sersic(
        centre=(0.01, -0.02),
        ell_comps=(params[0], 0.05),
        effective_radius=params[1],
        sersic_index=params[2],
        mass_to_light_ratio=params[3],
        intensity=1.0,
    )


PARAMS = np.array([0.1, 0.8, 4.0, 0.6])


def values_from(params, method, xp):
    values = getattr(sersic_from(params), method)(grid=GRID, xp=xp)
    return xp.asarray(getattr(values, "array", values))


def looped(func, amplitude_list, core_radius_list, xp=np):
    return sum(
        a * xp.asarray(func(s)) for a, s in zip(amplitude_list, core_radius_list)
    )


@pytest.mark.parametrize("method", METHODS)
def test__jax__values_and_gradients_match_the_loop(method, monkeypatch):
    def values_and_jacobian():
        func = lambda params: values_from(params, method, jnp)
        return func(jnp.array(PARAMS)), jax.jacfwd(func)(jnp.array(PARAMS))

    values, jacobian = values_and_jacobian()

    monkeypatch.setattr(
        ag.mp.Sersic, "sum_over_cses_from", staticmethod(looped), raising=True
    )
    values_loop, jacobian_loop = values_and_jacobian()

    # Compared with the largest value: the CSE amplitudes cancel, so a small value keeps only
    # the absolute accuracy of the sum.
    assert values == pytest.approx(
        np.array(values_loop), rel=0.0, abs=1e-12 * np.abs(values_loop).max()
    )
    assert jacobian == pytest.approx(
        np.array(jacobian_loop), rel=0.0, abs=1e-10 * np.abs(jacobian_loop).max()
    )


def test__jax__convergence_matches_numpy():
    profile = sersic_from(PARAMS)
    radii = np.array([0.01, 0.1, 1.0, 3.0])

    assert profile._convergence_2d_via_cse_from(
        grid_radii=jnp.array(radii), xp=jnp
    ) == pytest.approx(
        profile._convergence_2d_via_cse_from(grid_radii=radii), rel=1.0e-5
    )


@pytest.mark.parametrize("method", METHODS)
def test__jax__program_size_does_not_grow_with_the_number_of_cses(method, monkeypatch):
    """
    With a loop the compiled program has one copy of the formula per CSE, and the second
    derivatives of the critical curve solver then take minutes to compile. The size of the
    program is tested and not the compile time, which depends on the machine.
    """

    def lines_from(total_cses):
        original = ag.mp.Sersic.cse_spec

        def cse_spec(self, grid_radii, xp=np):
            spec = original(self, grid_radii=grid_radii, xp=xp)
            spec.total_cses = total_cses
            return spec

        with monkeypatch.context() as context:
            context.setattr(ag.mp.Sersic, "cse_spec", cse_spec)
            jacobian = jax.jacfwd(lambda params: values_from(params, method, jnp))
            lowered = jax.jit(jacobian).lower(jnp.array(PARAMS))

        return len(lowered.as_text().splitlines())

    assert lines_from(total_cses=40) == lines_from(total_cses=10)
