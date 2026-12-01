import numpy as np
import pytest

import autogalaxy as ag

grid = ag.Grid2DIrregular([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [2.0, 4.0]])


def test__deflections_2d_via_analytic_from():
    mp = ag.mp.Chameleon(
        centre=(-0.4, -0.2),
        ell_comps=(-0.07142, -0.085116),
        intensity=5.0,
        core_radius_0=0.2,
        core_radius_1=0.4,
        mass_to_light_ratio=3.0,
    )

    deflections = mp.deflections_2d_via_analytic_from(
        grid=ag.Grid2DIrregular([[0.1625, 0.1625]])
    )

    assert deflections[0, 0] == pytest.approx(2.12608, 1e-3)
    assert deflections[0, 1] == pytest.approx(1.55252, 1e-3)


@pytest.mark.parametrize(
    "profile_cls",
    [
        ag.mp.Chameleon,
        ag.mp.ChameleonSph,
    ],
    ids=["chameleon", "chameleon_sph"],
)
def test__deflections_yx_2d_from__matches_analytic(profile_cls):
    mp = profile_cls()

    deflections = mp.deflections_yx_2d_from(grid=ag.Grid2DIrregular([[1.0, 0.0]]))
    deflections_via_analytic = mp.deflections_2d_via_analytic_from(
        grid=ag.Grid2DIrregular([[1.0, 0.0]])
    )

    assert deflections == pytest.approx(deflections_via_analytic.array, 1.0e-4)


@pytest.mark.parametrize(
    "func",
    ["deflections_yx_2d_from", "convergence_2d_from"],
    ids=["deflections", "convergence"],
)
def test__elliptical_vs_spherical(func):
    elliptical = ag.mp.Chameleon(
        centre=(0.0, 0.0),
        ell_comps=(0.0, 0.0),
        intensity=1.0,
        mass_to_light_ratio=1.0,
    )

    spherical = ag.mp.ChameleonSph(
        centre=(0.0, 0.0), intensity=1.0, mass_to_light_ratio=1.0
    )

    assert getattr(elliptical, func)(grid=grid).array == pytest.approx(
        getattr(spherical, func)(grid=grid).array, 1.0e-4
    )


# fmt: off
# kwargs, point, expected, rel
@pytest.mark.parametrize(
    "kwargs, point, expected, rel",
    [
        (dict(ell_comps=(0.0, 0.0), intensity=1.0, core_radius_0=0.1, core_radius_1=0.3, mass_to_light_ratio=2.0), [0.0, 1.0], 2.0 * 0.018605, 1e-3),
        (dict(ell_comps=(0.5, 0.0), intensity=3.0, core_radius_0=0.2, core_radius_1=0.4, mass_to_light_ratio=1.0), [0.0, 1.5], 0.007814, 1e-3),
    ],
    ids=["chameleon_config_1", "chameleon_config_2"],
)
# fmt: on
def test__convergence_2d_from(kwargs, point, expected, rel):
    mp = ag.mp.Chameleon(**kwargs)

    convergence = mp.convergence_2d_from(grid=ag.Grid2DIrregular([point]))

    assert convergence == pytest.approx(expected, rel)


def _potential_gradient_from(mp, points, h=1.0e-4):
    def potential(shift):
        return np.asarray(
            mp.potential_2d_from(grid=ag.Grid2DIrregular(points + shift))
        )

    gradient_y = (potential([h, 0.0]) - potential([-h, 0.0])) / (2.0 * h)
    gradient_x = (potential([0.0, h]) - potential([0.0, -h])) / (2.0 * h)

    return np.stack([gradient_y, gradient_x], axis=-1)


_potential_points = np.array([[0.7, 0.3], [-0.5, 0.9], [1.2, -1.0], [2.5, 1.5]])

_potential_profiles = [
    ag.mp.Chameleon(ell_comps=(0.2, -0.1), intensity=1.0),
    ag.mp.ChameleonSph(intensity=1.0),
    ag.mp.Chameleon(
        centre=(0.1, -0.2),
        ell_comps=(0.2, -0.1),
        intensity=1.0,
        core_radius_0=0.1,
        core_radius_1=0.5,
        mass_to_light_ratio=2.0,
    ),
]


@pytest.mark.parametrize("mp", _potential_profiles)
def test__potential_2d_from__gradient_matches_deflections(mp):
    deflections = np.asarray(
        mp.deflections_yx_2d_from(grid=ag.Grid2DIrregular(_potential_points))
    )

    gradient = _potential_gradient_from(mp=mp, points=_potential_points)

    assert np.max(np.abs(gradient - deflections)) < 1.0e-4 * np.max(
        np.abs(deflections)
    )


@pytest.mark.parametrize("mp", _potential_profiles)
def test__potential_2d_from__laplacian_is_twice_convergence(mp):
    h = 1.0e-3

    def potential(shift):
        return np.asarray(
            mp.potential_2d_from(grid=ag.Grid2DIrregular(_potential_points + shift))
        )

    laplacian = (
        potential([h, 0.0])
        + potential([-h, 0.0])
        + potential([0.0, h])
        + potential([0.0, -h])
        - 4.0 * potential([0.0, 0.0])
    ) / h**2

    convergence = np.asarray(
        mp.convergence_2d_from(grid=ag.Grid2DIrregular(_potential_points))
    )

    assert laplacian == pytest.approx(2.0 * convergence, rel=1.0e-3)


def test__potential_2d_from():
    mp = ag.mp.Chameleon(
        centre=(-0.4, -0.2),
        ell_comps=(-0.07142, -0.085116),
        intensity=5.0,
        core_radius_0=0.2,
        core_radius_1=0.4,
        mass_to_light_ratio=3.0,
    )

    potential = mp.potential_2d_from(
        grid=ag.Grid2DIrregular([[-0.4, -0.2], [0.1625, 0.1625]])
    )

    assert potential[0] == pytest.approx(0.0, abs=1.0e-8)
    assert potential[1] == pytest.approx(1.68326, 1e-4)


def test__jit_over_ell_comps_matches_numpy():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    with jax.enable_x64(True):
        grid = ag.Grid2DIrregular(_potential_points)

        def mp_from(ell_comps):
            return ag.mp.Chameleon(
                centre=(0.1, -0.2), ell_comps=ell_comps, intensity=1.0
            )

        @jax.jit
        def f(e):
            mp = mp_from(ell_comps=(e[0], e[1]))
            return (
                mp.deflections_yx_2d_from(grid=grid, xp=jnp).array,
                mp.potential_2d_from(grid=grid, xp=jnp).array,
            )

        deflections, potential = f(jnp.asarray([0.2, -0.1]))

        mp = mp_from(ell_comps=(0.2, -0.1))

        assert np.asarray(deflections) == pytest.approx(
            np.asarray(mp.deflections_yx_2d_from(grid=grid)), abs=1.0e-12
        )
        assert np.asarray(potential) == pytest.approx(
            np.asarray(mp.potential_2d_from(grid=grid)), abs=1.0e-12
        )
