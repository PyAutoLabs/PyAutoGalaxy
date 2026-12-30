import numpy as np
import pytest

import autogalaxy as ag

grid = ag.Grid2DIrregular([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [2.0, 4.0]])


# fmt: off
# kwargs, deflection_y, deflection_x, rel
@pytest.mark.parametrize(
    "kwargs, deflection_y, deflection_x, rel",
    [
        (dict(m=4, centre=(0.1, 0.2), einstein_radius=2.0, slope=2.2, multipole_comps=(0.1, 0.2)), -0.036120991, -0.0476260676, 1e-3),
        (dict(m=4, centre=(0.2, 0.3), einstein_radius=3.0, slope=1.7, multipole_comps=(0.2, 0.3)), -0.096376665, -0.1298677210, 1e-3),
    ],
    ids=["config_1", "config_2"],
)
# fmt: on
def test__deflections_yx_2d_from(kwargs, deflection_y, deflection_x, rel):
    mp = ag.mp.PowerLawMultipole(**kwargs)

    deflections = mp.deflections_yx_2d_from(grid=ag.Grid2DIrregular([[1.0, 0.0]]))

    assert deflections[0, 0] == pytest.approx(deflection_y, rel)
    assert deflections[0, 1] == pytest.approx(deflection_x, rel)


# fmt: off
# kwargs, expected, rel
@pytest.mark.parametrize(
    "kwargs, expected, rel",
    [
        (dict(m=4, centre=(0.1, 0.2), einstein_radius=2.0, slope=2.2, multipole_comps=(0.1, 0.2)), 0.25958037, 1e-3),
        (dict(m=4, centre=(0.2, 0.3), einstein_radius=3.0, slope=1.7, multipole_comps=(0.2, 0.3)), 0.2875647, 1e-3),
    ],
    ids=["config_1", "config_2"],
)
# fmt: on
def test__convergence_2d_from(kwargs, expected, rel):
    mp = ag.mp.PowerLawMultipole(**kwargs)

    convergence = mp.convergence_2d_from(grid=ag.Grid2DIrregular([[1.0, 0.0]]))

    assert convergence[0] == pytest.approx(expected, rel)


@pytest.mark.parametrize(
    "m, slope", [(1, 1.6), (1, 2.3), (3, 2.0), (4, 2.0), (4, 2.2), (4, 1.7)]
)
def test__potential_2d_from__its_gradient_is_the_deflections(m, slope):
    mp = ag.mp.PowerLawMultipole(
        m=m,
        centre=(0.1, 0.2),
        einstein_radius=1.5,
        slope=slope,
        multipole_comps=(0.1, 0.2),
    )

    points = np.array([[1.0, 0.0], [-0.7, 1.3], [0.4, -2.0], [-1.1, -0.6]])
    step = 1.0e-5

    def derivative(axis):
        offset = step * np.eye(2)[axis]
        upper, lower = (
            mp.potential_2d_from(grid=ag.Grid2DIrregular(points + sign * offset)).array
            for sign in (1.0, -1.0)
        )
        return (upper - lower) / (2.0 * step)

    gradient = np.stack([derivative(axis=0), derivative(axis=1)], axis=-1)
    deflections = mp.deflections_yx_2d_from(grid=ag.Grid2DIrregular(points)).array

    assert np.abs(deflections).max() > 1.0e-2
    np.testing.assert_allclose(gradient, deflections, atol=1.0e-9, rtol=0)


@pytest.mark.parametrize("m", [3, 4])
def test__potential_2d_from__matches_elliptical_multipole_of_a_circle(m):
    # For m = 1 the deflections of the two profiles differ by a constant, which only moves the source.
    kwargs = dict(
        m=m,
        centre=(0.1, 0.2),
        einstein_radius=1.5,
        slope=2.2,
        multipole_comps=(0.1, 0.2),
    )

    np.testing.assert_allclose(
        ag.mp.PowerLawMultipole(**kwargs).potential_2d_from(grid=grid).array,
        ag.mp.PowerLawMultipoleElliptical(**kwargs).potential_2d_from(grid=grid).array,
        atol=1.0e-10,
        rtol=0,
    )


def test__potential_2d_from__is_zero_at_the_centre_with_a_finite_gradient():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    def potential(centre_x, xp):
        mp = ag.mp.PowerLawMultipole(
            m=4, centre=(0.1, centre_x), slope=2.2, multipole_comps=(0.1, 0.2)
        )
        points = ag.Grid2DIrregular([(0.1, 0.2), (1.0, 0.0)])
        return mp.potential_2d_from(grid=points, xp=xp).array

    expected = potential(0.2, xp=np)

    assert expected[0] == 0.0
    assert expected[1] != 0.0
    np.testing.assert_allclose(
        jax.jit(lambda x: potential(x, xp=jnp))(0.2), expected, atol=1.0e-12, rtol=0
    )
    assert np.isfinite(jax.jacfwd(lambda x: potential(x, xp=jnp))(0.2)).all()



def test__convergence_func__returns_zero_monopole():
    """Regression: PowerLawMultipole overrides the abstract `convergence_func` to return
    the zero monopole. The multipole convergence is angle-dependent (cos(m(phi - phi_m)))
    so its azimuthal average is identically zero — a pure multipole encloses zero net
    azimuthally-symmetric mass. `convergence_func` is reached only by radial mass
    integration (`mass_integral` -> `mass_angular_within_circle_from`)."""

    import numpy as np

    mp = ag.mp.PowerLawMultipole(
        m=4,
        centre=(0.0, 0.0),
        einstein_radius=1.0,
        slope=2.0,
        multipole_comps=(0.1, 0.2),
    )

    assert mp.convergence_func(1.5) == pytest.approx(0.0, 1e-12)

    radii = np.array([0.1, 0.5, 1.0, 2.5])
    actual = mp.convergence_func(radii)
    assert actual.shape == radii.shape
    assert actual == pytest.approx(np.zeros_like(radii), 1e-12)

    # A pure multipole encloses zero net mass.
    assert mp.mass_angular_within_circle_from(radius=2.0) == pytest.approx(0.0, 1e-9)


@pytest.mark.parametrize("slope", [2, 2.0, np.float64(2.0)])
def test_isothermal_dipole_rejected_at_construction(slope):
    with pytest.raises(ag.exc.ModelParameterException, match="m=1 / slope=2"):
        ag.mp.PowerLawMultipole(m=1, slope=slope, multipole_comps=(0.01, 0.0))


@pytest.mark.parametrize("m,slope", [(1, 1.9), (1, 2.1), (2, 2.0), (4, 2.0)])
def test_supported_multipoles_remain_finite(m, slope):
    profile = ag.mp.PowerLawMultipole(m=m, slope=slope, multipole_comps=(0.01, 0.0))
    grid = ag.Grid2DIrregular([(0.1, 0.2), (-0.3, 0.4)])
    assert np.isfinite(profile.deflections_yx_2d_from(grid).array).all()
