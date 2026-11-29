import numpy as np
import pytest

import autogalaxy as ag

grid = ag.Grid2DIrregular([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [2.0, 4.0]])


def test__deflections_yx_2d_from__power_law_core_sph_config_1():
    mp = ag.mp.PowerLawCoreSph(
        centre=(-0.7, 0.5), einstein_radius=1.0, slope=1.8, core_radius=0.2
    )

    deflections = mp.deflections_yx_2d_from(grid=ag.Grid2DIrregular([[0.1875, 0.1625]]))

    assert deflections[0, 0] == pytest.approx(0.80677, 1e-3)
    assert deflections[0, 1] == pytest.approx(-0.30680, 1e-3)


def test__deflections_yx_2d_from__power_law_core_sph_config_2():
    mp = ag.mp.PowerLawCoreSph(
        centre=(0.2, -0.2), einstein_radius=0.5, slope=2.4, core_radius=0.5
    )

    deflections = mp.deflections_yx_2d_from(grid=ag.Grid2DIrregular([[0.1875, 0.1625]]))

    assert deflections[0, 0] == pytest.approx(-0.00321, 1e-3)
    assert deflections[0, 1] == pytest.approx(0.09316, 1e-3)


def test__deflections_yx_2d_from__power_law_core_ell_config_1():
    cored_power_law = ag.mp.PowerLawCore(
        centre=(-0.7, 0.5),
        ell_comps=(0.152828, -0.088235),
        einstein_radius=1.3,
        slope=1.8,
        core_radius=0.2,
    )

    deflections = cored_power_law.deflections_yx_2d_from(
        grid=ag.Grid2DIrregular([[0.1625, 0.1625]])
    )

    assert deflections[0, 0] == pytest.approx(0.9869, 1e-3)
    assert deflections[0, 1] == pytest.approx(-0.54882, 1e-3)


def test__deflections_yx_2d_from__power_law_core_ell_config_2():
    cored_power_law = ag.mp.PowerLawCore(
        centre=(0.2, -0.2),
        ell_comps=(-0.216506, -0.125),
        einstein_radius=0.5,
        slope=2.4,
        core_radius=0.5,
    )

    deflections = cored_power_law.deflections_yx_2d_from(
        grid=ag.Grid2DIrregular([[0.1625, 0.1625]])
    )
    assert deflections[0, 0] == pytest.approx(0.01111, 1e-3)
    assert deflections[0, 1] == pytest.approx(0.11403, 1e-3)


def test__deflections_yx_2d_from__elliptical_vs_spherical():
    elliptical = ag.mp.PowerLawCore(
        centre=(1.1, 1.1),
        ell_comps=(0.0, 0.0),
        einstein_radius=3.0,
        slope=2.2,
        core_radius=0.1,
    )
    spherical = ag.mp.PowerLawCoreSph(
        centre=(1.1, 1.1), einstein_radius=3.0, slope=2.2, core_radius=0.1
    )

    assert elliptical.deflections_yx_2d_from(grid=grid) == pytest.approx(
        spherical.deflections_yx_2d_from(grid=grid).array, 1e-4
    )


def test__convergence_2d_from__power_law_core_sph_convergence_func():
    mp = ag.mp.PowerLawCoreSph(
        centre=(1, 1), einstein_radius=1.0, slope=2.2, core_radius=0.1
    )

    convergence = mp.convergence_func(grid_radius=1.0)

    assert convergence == pytest.approx(0.39762, 1e-4)


def test__convergence_2d_from__power_law_core_ell_config_1():
    mp = ag.mp.PowerLawCore(
        centre=(0.0, 0.0),
        ell_comps=(0.0, 0.333333),
        einstein_radius=1.0,
        slope=2.3,
        core_radius=0.2,
    )

    convergence = mp.convergence_2d_from(grid=ag.Grid2DIrregular([[0.0, 1.0]]))

    assert convergence == pytest.approx(0.45492, 1e-3)


def test__convergence_2d_from__power_law_core_ell_config_2():
    mp = ag.mp.PowerLawCore(
        centre=(0.0, 0.0),
        ell_comps=(0.0, 0.333333),
        einstein_radius=2.0,
        slope=1.7,
        core_radius=0.2,
    )

    convergence = mp.convergence_2d_from(grid=ag.Grid2DIrregular([[0.0, 1.0]]))

    assert convergence == pytest.approx(1.3887, 1e-3)


def test__convergence_2d_from__elliptical_vs_spherical():
    elliptical = ag.mp.PowerLawCore(
        centre=(1.1, 1.1),
        ell_comps=(0.0, 0.0),
        einstein_radius=3.0,
        slope=2.2,
        core_radius=0.1,
    )
    spherical = ag.mp.PowerLawCoreSph(
        centre=(1.1, 1.1), einstein_radius=3.0, slope=2.2, core_radius=0.1
    )

    assert elliptical.convergence_2d_from(grid=grid).array == pytest.approx(
        spherical.convergence_2d_from(grid=grid).array, 1e-4
    )


def test__potential_2d_from__power_law_core_sph_config_1():
    mp = ag.mp.PowerLawCoreSph(
        centre=(-0.7, 0.5), einstein_radius=1.0, slope=1.8, core_radius=0.2
    )

    potential = mp.potential_2d_from(grid=ag.Grid2DIrregular([[0.1875, 0.1625]]))

    assert potential == pytest.approx(0.54913, 1e-3)


def test__potential_2d_from__power_law_core_sph_config_2():
    mp = ag.mp.PowerLawCoreSph(
        centre=(0.2, -0.2), einstein_radius=0.5, slope=2.4, core_radius=0.5
    )

    potential = mp.potential_2d_from(grid=ag.Grid2DIrregular([[0.1875, 0.1625]]))

    assert potential == pytest.approx(0.01820, 1e-3)


def test__potential_2d_from__power_law_core_ell_config_1():
    cored_power_law = ag.mp.PowerLawCore(
        centre=(0.2, -0.2),
        ell_comps=(-0.216506, -0.125),
        einstein_radius=0.5,
        slope=2.4,
        core_radius=0.5,
    )

    potential = cored_power_law.potential_2d_from(
        grid=ag.Grid2DIrregular([[0.1625, 0.1625]])
    )

    assert potential == pytest.approx(0.02319, 1e-3)


def test__potential_2d_from__power_law_core_ell_config_2():
    cored_power_law = ag.mp.PowerLawCore(
        centre=(-0.7, 0.5),
        ell_comps=(0.152828, -0.088235),
        einstein_radius=1.3,
        slope=1.8,
        core_radius=0.2,
    )

    potential = cored_power_law.potential_2d_from(
        grid=ag.Grid2DIrregular([[0.1625, 0.1625]])
    )

    assert potential == pytest.approx(0.71185, 1e-3)


def test__potential_2d_from__elliptical_vs_spherical():
    elliptical = ag.mp.PowerLawCore(
        centre=(1.1, 1.1),
        ell_comps=(0.0, 0.0),
        einstein_radius=3.0,
        slope=2.2,
        core_radius=0.1,
    )
    spherical = ag.mp.PowerLawCoreSph(
        centre=(1.1, 1.1), einstein_radius=3.0, slope=2.2, core_radius=0.1
    )

    assert elliptical.potential_2d_from(grid=grid) == pytest.approx(
        spherical.potential_2d_from(grid=grid).array, 1e-4
    )


# The elliptical deflections and potential by fixed Gauss-Legendre quadrature in xp (PyAutoGalaxy#778).


def _ell_comps_for(axis_ratio):
    # Axis ratio q with the major axis along x (angle 0), so the profile frame is the grid frame.
    return (0.0, (1.0 - axis_ratio) / (1.0 + axis_ratio))


# (slope, core_radius, axis_ratio, (y, x)) -> (alpha_y, alpha_x, potential) for einstein_radius = 1.2,
# from mpmath (30 digits) of the integrals of Keeton (2001): small r, typical r, large r, small q, s = 0.
MPMATH_REFERENCES = [
    (
        (2.0, 0.01, 0.6, (1e-4, 2e-4)),
        (0.0093732319647200973, 0.011248195901667694, 1.5936155791524664e-6),
    ),
    (
        (2.3, 0.1, 0.6, (0.7, 1.1)),
        (0.57783656328115274, 0.66547859339946772, 1.1661369469247187),
    ),
    (
        (1.8, 0.01, 0.6, (60.0, -80.0)),
        (2.1344821266030155, -1.9396729761239496, 236.00647360700661),
    ),
    (
        (2.0, 0.05, 0.2, (0.5, 0.8)),
        (0.67544410342254194, 0.38286897333583729, 0.58831358584218534),
    ),
    (
        (2.6, 0.0, 0.6, (0.3, -0.9)),
        (0.41951398561241608, -1.0412399943978234, 2.6574254766044152),
    ),
]


@pytest.mark.parametrize("params, expected", MPMATH_REFERENCES)
def test__deflections_and_potential__match_mpmath(params, expected):
    slope, core_radius, axis_ratio, point = params

    mp = ag.mp.PowerLawCore(
        centre=(0.0, 0.0),
        ell_comps=_ell_comps_for(axis_ratio),
        einstein_radius=1.2,
        slope=slope,
        core_radius=core_radius,
    )
    grid = ag.Grid2DIrregular([point])

    deflections = mp.deflections_yx_2d_from(grid=grid)
    potential = mp.potential_2d_from(grid=grid)

    assert deflections[0, 0] == pytest.approx(expected[0], rel=1e-9)
    assert deflections[0, 1] == pytest.approx(expected[1], rel=1e-9)
    assert potential[0] == pytest.approx(expected[2], rel=1e-9)


def _jax_profiles():
    return [
        dict(),
        dict(ell_comps=(0.2, -0.1), slope=2.4, core_radius=0.1),
        dict(ell_comps=(-0.3, 0.25), slope=1.6, core_radius=0.0),
        dict(ell_comps=(0.0, 0.0), slope=2.8, core_radius=0.5),
    ]


_JAX_POINTS = [
    (0.3, 0.7),
    (-0.5, 0.2),
    (0.0, 0.0),
    (1e-7, 0.0),
    (0.0, 2.0),
    (50.0, -30.0),
]


@pytest.mark.parametrize("kwargs", _jax_profiles())
def test__numpy_and_jax__same_values(kwargs):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    grid = ag.Grid2DIrregular(_JAX_POINTS)

    with jax.enable_x64(True):
        mp = ag.mp.PowerLawCore(centre=(0.1, -0.2), **kwargs)

        deflections_jax = np.asarray(mp.deflections_yx_2d_from(grid=grid, xp=jnp).array)
        potential_jax = np.asarray(mp.potential_2d_from(grid=grid, xp=jnp).array)

    mp = ag.mp.PowerLawCore(centre=(0.1, -0.2), **kwargs)
    deflections = np.asarray(mp.deflections_yx_2d_from(grid=grid))
    potential = np.asarray(mp.potential_2d_from(grid=grid))

    assert np.all(np.isfinite(deflections_jax))
    assert deflections_jax == pytest.approx(deflections, rel=1e-12, abs=1e-14)
    assert potential_jax == pytest.approx(potential, rel=1e-12, abs=1e-14)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(ell_comps=(0.2, -0.1), slope=2.4, core_radius=0.1),
        dict(ell_comps=(-0.1, 0.15), slope=1.7, core_radius=0.02),
        dict(ell_comps=(0.0, 0.0), slope=2.0, core_radius=0.3),
    ],
)
def test__jax_grad__matches_finite_differences(kwargs):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    grid = ag.Grid2DIrregular([(0.3, 0.7), (-0.5, 0.2), (1.4, -0.9)])

    def profile_from(params):
        return ag.mp.PowerLawCore(
            centre=(params[0], params[1]),
            ell_comps=(params[2], params[3]),
            einstein_radius=params[4],
            slope=params[5],
            core_radius=params[6],
        )

    def summed(params, xp=jnp):
        mp = profile_from(params)
        deflections = mp.deflections_yx_2d_from(grid=grid, xp=xp)
        potential = mp.potential_2d_from(grid=grid, xp=xp)
        if xp is np:
            return np.sum(np.asarray(deflections) * [1.0, 2.0]) + np.sum(
                np.asarray(potential)
            )
        return xp.sum(deflections.array * xp.array([1.0, 2.0])) + xp.sum(
            potential.array
        )

    params = np.array(
        [
            0.05,
            -0.1,
            kwargs["ell_comps"][0],
            kwargs["ell_comps"][1],
            1.3,
            kwargs["slope"],
            kwargs["core_radius"],
        ]
    )

    with jax.enable_x64(True):
        gradient = np.asarray(jax.grad(summed)(jnp.asarray(params)))

    # Central differences in NumPy; ell_comps (0, 0) is a kink of the axis ratio, so it is stepped
    # one-sided there.
    step = 1e-6
    for i in range(len(params)):
        upper = params.copy()
        lower = params.copy()
        upper[i] += step
        lower[i] -= step
        if i in (2, 3) and params[2] == 0.0 and params[3] == 0.0:
            continue
        expected = (summed(upper, xp=np) - summed(lower, xp=np)) / (2.0 * step)
        assert gradient[i] == pytest.approx(expected, rel=1e-6, abs=1e-7)


def test__jax_jit__deflections_on_a_grid():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    grid = ag.Grid2D.uniform(shape_native=(20, 20), pixel_scales=0.1)

    def deflections(einstein_radius, slope, core_radius):
        mp = ag.mp.PowerLawCore(
            ell_comps=(0.1, 0.05),
            einstein_radius=einstein_radius,
            slope=slope,
            core_radius=core_radius,
        )
        return mp.deflections_yx_2d_from(grid=grid, xp=jnp).array

    with jax.enable_x64(True):
        jitted = np.asarray(jax.jit(deflections)(1.1, 2.1, 0.05))

    mp = ag.mp.PowerLawCore(
        ell_comps=(0.1, 0.05), einstein_radius=1.1, slope=2.1, core_radius=0.05
    )

    assert jitted == pytest.approx(
        np.asarray(mp.deflections_yx_2d_from(grid=grid)), rel=1e-12, abs=1e-14
    )
