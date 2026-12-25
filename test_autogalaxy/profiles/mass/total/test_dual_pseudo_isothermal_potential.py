import numpy as np
import pytest

import autoarray as aa
import autogalaxy as ag

grid = ag.Grid2DIrregular([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [2.0, 4.0]])


def test__convergence_2d_from__returns_array2d_not_vector():
    # Regression test for a copy-paste typo: convergence_2d_from used to be
    # decorated with @aa.decorators.to_vector_yx (the deflections decorator
    # directly above it) which wrapped the scalar convergence in a VectorYX2D.
    # The correct decorator is @aa.decorators.to_array.
    mp = ag.mp.dPIEPotential(centre=(0.0, 0.0), ell_comps=(0.05, 0.0), ra=0.2, rs=2.0, b0=1.0)

    convergence = mp.convergence_2d_from(grid=grid)

    assert isinstance(convergence, aa.ArrayIrregular)


# fmt: off
# profile_cls, kwargs, point, deflection_y, deflection_x, rel
@pytest.mark.parametrize(
    "profile_cls, kwargs, point, deflection_y, deflection_x, rel",
    [
        (ag.mp.dPIEPotentialSph, dict(centre=(-0.7, 0.5), b0=5.2, ra=2.0, rs=3.0), [0.1875, 0.1625], 1.033080741, -0.39286169026, 1e-4),
        (ag.mp.dPIEPotentialSph, dict(centre=(-0.1, 0.1), b0=20.0, ra=2.0, rs=3.0), [0.1875, 0.1625], 1.4212977207, 0.308977765378, 1e-4),
        (ag.mp.dPIEPotential, dict(centre=(0, 0), ell_comps=(0.0, 0.333333), b0=4.0, ra=2.0, rs=3.0), [0.1625, 0.1625], 0.215169000609, 0.107584580993, 1e-10),
    ],
    ids=["sph_config_1", "sph_config_2", "elliptical"],
)
# fmt: on
def test__deflections_yx_2d_from(
    profile_cls, kwargs, point, deflection_y, deflection_x, rel
):
    mp = profile_cls(**kwargs)

    deflections = mp.deflections_yx_2d_from(grid=ag.Grid2DIrregular([point]))

    assert deflections[0, 0] == pytest.approx(deflection_y, rel)
    assert deflections[0, 1] == pytest.approx(deflection_x, rel)


@pytest.mark.parametrize(
    "func",
    ["deflections_yx_2d_from", "convergence_2d_from"],
    ids=["deflections", "convergence"],
)
def test__elliptical_vs_spherical(func):
    elliptical = ag.mp.dPIEPotential(
        centre=(1.1, 1.1), ell_comps=(0.0, 0.0), b0=12.0, ra=2.0, rs=3.0
    )
    spherical = ag.mp.dPIEPotentialSph(centre=(1.1, 1.1), b0=12.0, ra=2.0, rs=3.0)

    assert getattr(elliptical, func)(grid=grid).array == pytest.approx(
        getattr(spherical, func)(grid=grid).array, 1e-4
    )


# fmt: off
# profile_cls, kwargs, expected, rel
@pytest.mark.parametrize(
    "profile_cls, kwargs, expected, rel",
    [
        (ag.mp.dPIEPotentialSph, dict(centre=(0.0, 0.0), b0=8.0, ra=2.0, rs=3.0), 1.57182995, 1e-3),
        (ag.mp.dPIEPotential, dict(centre=(0.0, 0.0), ell_comps=(0.0, 0.0), b0=4.0, ra=2.0, rs=3.0), 0.78591498, 1e-3),
        (ag.mp.dPIEPotential, dict(centre=(0.0, 0.0), ell_comps=(0.0, 0.0), b0=8.0, ra=2.0, rs=3.0), 1.57182995, 1e-3),
        (ag.mp.dPIEPotential, dict(centre=(0.0, 0.0), ell_comps=(0.0, 0.333333), b0=4.0, ra=2.0, rs=3.0), 0.87182837, 1e-3),
    ],
    ids=["sph", "elliptical_no_ell_comps_b0_4", "elliptical_no_ell_comps_b0_8", "elliptical_with_ell_comps"],
)
# fmt: on
def test__convergence_2d_from(profile_cls, kwargs, expected, rel):
    mp = profile_cls(**kwargs)

    convergence = mp.convergence_2d_from(grid=ag.Grid2DIrregular([[0.0, 1.0]]))

    assert convergence == pytest.approx(expected, rel)


def test__convergence_func__matches_private_helper():
    """Regression: dPIEPotential must override the abstract `convergence_func`
    so MGEDecomposer.decompose_convergence_via_mge doesn't fall through to the
    abstract NotImplementedError. The shim delegates to the existing
    `_convergence` radial helper that `convergence_2d_from` already uses."""

    mp = ag.mp.dPIEPotential(centre=(0.0, 0.0), b0=5.2, ra=2.0, rs=3.0)

    assert mp.convergence_func(1.5) == pytest.approx(mp._convergence(1.5), 1e-12)

    radii = np.array([0.1, 0.5, 1.0, 2.5, 5.0])
    expected = mp._convergence(radii)
    actual = mp.convergence_func(radii)
    assert actual.shape == radii.shape
    assert actual == pytest.approx(expected, 1e-12)

    sph = ag.mp.dPIEPotentialSph(centre=(0.0, 0.0), b0=5.2, ra=2.0, rs=3.0)
    assert sph.convergence_func(1.5) == pytest.approx(sph._convergence(1.5), 1e-12)


def test__potential_2d_from__jax_matches_numpy_with_every_parameter_traced():
    """
    The potential raised a `TypeError` under JAX when `ra` was traced.
    """
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    def potential_from(parameters, xp=np):
        e_0, e_1, ra, rs, b0 = parameters

        return (
            ag.mp.dPIEPotential(ell_comps=(e_0, e_1), ra=ra, rs=rs, b0=b0)
            .potential_2d_from(grid=grid, xp=xp)
            .array
        )

    parameters = np.array([[0.1, 0.05, ra, 2.0, 1.3] for ra in (0.0, 0.0005, 0.1)])

    with jax.enable_x64(True):
        # `vmap` traces the parameters as `jit` does, without its 30 seconds of compilation.
        potential = jax.vmap(lambda p: potential_from(p, xp=jnp))(
            jnp.asarray(parameters)
        )

    assert np.asarray(potential) == pytest.approx(
        np.stack([potential_from(p) for p in parameters]), rel=1.0e-12
    )


@pytest.mark.parametrize("ra", [0.0, 0.1])
@pytest.mark.parametrize("ell_comps", [(0.0, 0.0), (0.0, 0.1), (0.3, -0.2)])
def test__deflections_potential_and_convergence__are_derivatives_of_one_potential(
    ell_comps, ra
):
    """
    The elliptical deflections used to have one factor of `sqrt(1 +- ellip)` where the gradient of the potential has
    two, so they had a curl and disagreed with the potential and the convergence.
    """
    mp = ag.mp.dPIEPotential(
        centre=(0.1, -0.2), ell_comps=ell_comps, ra=ra, rs=2.0, b0=1.3
    )
    points = np.array([[1.0, 0.7], [-0.4, 1.9], [0.3, -0.6], [-2.5, -1.1]])
    step = 1.0e-5

    def difference_from(func, axis):
        shift = np.zeros(2)
        shift[axis] = step

        upper, lower = (
            np.asarray(func(grid=ag.Grid2DIrregular(points + sign * shift)).array)
            for sign in (1.0, -1.0)
        )
        return (upper - lower) / (2.0 * step)

    deflections = mp.deflections_yx_2d_from(grid=ag.Grid2DIrregular(points)).array
    convergence = mp.convergence_2d_from(grid=ag.Grid2DIrregular(points)).array

    for axis in (0, 1):
        assert difference_from(mp.potential_2d_from, axis) == pytest.approx(
            deflections[:, axis], abs=1.0e-9
        )

    d_dy = difference_from(mp.deflections_yx_2d_from, 0)
    d_dx = difference_from(mp.deflections_yx_2d_from, 1)

    assert d_dy[:, 1] == pytest.approx(d_dx[:, 0], abs=1.0e-9)
    assert 0.5 * (d_dy[:, 0] + d_dx[:, 1]) == pytest.approx(convergence, abs=1.0e-9)
