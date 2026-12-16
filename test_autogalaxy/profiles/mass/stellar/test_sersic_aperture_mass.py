import numpy as np
import pytest
from scipy.integrate import quad

import autofit as af
import autogalaxy as ag
from autogalaxy.profiles.mass.aperture import ring_mass_and_convergence_from

grid = ag.Grid2DIrregular([[0.3, 0.1], [1.0, 1.0], [2.0, -1.5], [-3.0, 4.0]])

PARAMETERS = {
    "centre": (0.1, -0.2),
    "ell_comps": (0.1, 0.2),
    "intensity": 2.0,
    "effective_radius": 0.8,
    "sersic_index": 3.0,
    "mass_ap": 3.0,
    "theta_ap": 1.6,
}


def _jax():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    return jax, jax.numpy


def _mass_within_circle(mp, radius):
    """
    The integral of the profile's `convergence_2d_from` over a circle about its centre, by
    nested adaptive quadratures in polar coordinates.
    """

    def convergence_from(r, angle):
        y, x = mp.centre
        points = [[y + r * np.sin(angle), x + r * np.cos(angle)]]
        return mp.convergence_2d_from(grid=ag.Grid2DIrregular(points)).array[0]

    angle = np.radians(mp.angle())

    def radial_integral(r):
        # Two quadrants from the major axis, which the other two repeat.
        return (
            4.0
            * r
            * quad(
                lambda phi: convergence_from(r, angle + phi),
                0.0,
                0.5 * np.pi,
                epsabs=0.0,
                epsrel=1.0e-10,
            )[0]
        )

    edges = radius * np.array([0.0, 1.0e-4, 1.0e-2, 0.1, 1.0])

    return sum(
        quad(radial_integral, lower, upper, epsabs=1.0e-10, epsrel=1.0e-10)[0]
        for lower, upper in zip(edges[:-1], edges[1:])
    )


@pytest.mark.parametrize(
    "sersic_index, ell_comps, effective_radius",
    [
        (0.8, (0.4, 0.35), 0.16),
        (1.0, (0.1, 0.2), 1.6),
        (4.0, (0.0, 0.0), 0.5),
        (4.0, (0.4, 0.35), 16.0),
        (5.5, (0.1, 0.2), 0.8),
    ],
)
def test__aperture_encloses_mass_ap(sersic_index, ell_comps, effective_radius):
    parameters = {
        **PARAMETERS,
        "sersic_index": sersic_index,
        "ell_comps": ell_comps,
        "effective_radius": effective_radius,
    }
    mp = ag.mp.SersicApertureMass(**parameters)

    assert _mass_within_circle(mp=mp, radius=1.6) == pytest.approx(3.0, rel=1.0e-8)

    jax, jnp = _jax()

    ratio = jax.jit(lambda p: ag.mp.SersicApertureMass(**p).mass_to_light_ratio)(
        parameters
    )
    assert float(ratio) == pytest.approx(mp.mass_to_light_ratio, rel=1.0e-10)


def test__deflections_enclose_mass_ap_to_the_accuracy_of_the_cse_fit():
    mp = ag.mp.SersicApertureMass(**PARAMETERS)

    mass, _ = ring_mass_and_convergence_from(
        mass_obj=mp, radius=1.6, centre=PARAMETERS["centre"]
    )
    assert mass == pytest.approx(3.0, rel=1.0e-6)


def test__intensity_does_not_change_the_mass():
    mp_0 = ag.mp.SersicApertureMass(**{**PARAMETERS, "intensity": 1.0})
    mp_1 = ag.mp.SersicApertureMass(**{**PARAMETERS, "intensity": 50.0})

    assert mp_0.mass_to_light_ratio == pytest.approx(
        50.0 * mp_1.mass_to_light_ratio, rel=1.0e-12
    )
    assert mp_0.convergence_2d_from(grid=grid).array == pytest.approx(
        mp_1.convergence_2d_from(grid=grid).array, rel=1.0e-12
    )

    # A model of the mass alone has no flat direction in `intensity`.
    model = af.Model(ag.mp.SersicApertureMass)
    assert model.intensity == 1.0
    assert model.prior_count == 7


@pytest.mark.parametrize("cls", [ag.mp.SersicApertureMass, ag.lmp.SersicApertureMass])
@pytest.mark.parametrize("name", PARAMETERS)
def test__jax_jit_and_grad__one_parameter_traced_and_the_rest_floats(name, cls):
    jax, jnp = _jax()

    def deflections_from(value, xp=jnp):
        mp = cls(**{**PARAMETERS, name: value})
        return mp.deflections_yx_2d_from(
            grid=ag.Grid2DIrregular(xp.asarray(grid.array), xp=xp), xp=xp
        ).array

    value = PARAMETERS[name]
    expected = deflections_from(value, xp=np)

    # The NumPy and JAX solves for the cored steep ellipsoids agree to ~1e-7.
    assert np.asarray(jax.jit(deflections_from)(value)) == pytest.approx(
        expected, rel=1.0e-6
    )

    if cls is ag.lmp.SersicApertureMass:
        return

    gradient = jax.jacrev(deflections_from)(value)
    assert all(np.isfinite(leaf).all() for leaf in jax.tree_util.tree_leaves(gradient))

    if name == "mass_ap":
        assert np.asarray(gradient) == pytest.approx(expected / 3.0, rel=1.0e-6)
