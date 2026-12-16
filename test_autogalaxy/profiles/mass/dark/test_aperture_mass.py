import numpy as np
import pytest

import autogalaxy as ag
from autogalaxy.profiles.mass.aperture import ring_mass_and_convergence_from

grid = ag.Grid2DIrregular([[0.3, 0.1], [1.0, 1.0], [2.0, -1.5], [-3.0, 4.0]])

PARAMETERS = {
    ag.mp.gNFWApertureMassSph: {
        "mass_ap": 3.0,
        "inner_slope": 1.4,
        "scale_radius": 10.0,
        "theta_ap": 1.6,
    },
    ag.mp.NFWApertureMassSph: {
        "mass_ap": 3.0,
        "scale_radius": 10.0,
        "theta_ap": 1.6,
    },
}

SHAPES = [(ag.mp.NFWApertureMassSph, {})] + [
    (ag.mp.gNFWApertureMassSph, {"inner_slope": inner_slope})
    for inner_slope in (0.0, 1.0, 1.5, 2.0, 2.4)
]


def _jax():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    return jax, jax.numpy


@pytest.mark.parametrize("cls, shape", SHAPES)
@pytest.mark.parametrize(
    "scale_radius, theta_ap", [(1.0, 1.6), (10.0, 0.5), (30.0, 1.6)]
)
def test__aperture_encloses_mass_ap(cls, shape, scale_radius, theta_ap):
    jax, jnp = _jax()

    centre = (0.1, -0.2)

    def mass_from(params, xp=jnp):
        mp = cls(centre=centre, theta_ap=theta_ap, **params)
        return ring_mass_and_convergence_from(
            mass_obj=mp, radius=theta_ap, centre=centre, xp=xp
        )[0]

    params = {"mass_ap": 3.0, "scale_radius": scale_radius, **shape}

    assert mass_from(params, xp=np) == pytest.approx(3.0, rel=1.0e-8)
    assert float(jax.jit(mass_from)(params)) == pytest.approx(3.0, rel=1.0e-8)


@pytest.mark.parametrize("scale_radius, rel", [(1.0, 5.0e-4), (10.0, 5.0e-5)])
def test__nfw_agrees_with_gnfw_of_inner_slope_1(scale_radius, rel):
    """
    The gNFW deflections are a multi-Gaussian expansion with inner slope 1, the NFW's are
    analytic; they agree to the accuracy of the expansion.
    """
    nfw = ag.mp.NFWApertureMassSph(mass_ap=3.0, scale_radius=scale_radius)
    gnfw = ag.mp.gNFWApertureMassSph(
        mass_ap=3.0, inner_slope=1.0, scale_radius=scale_radius
    )

    assert gnfw.kappa_s == pytest.approx(nfw.kappa_s, rel=rel)
    assert gnfw.deflections_yx_2d_from(grid=grid).array == pytest.approx(
        nfw.deflections_yx_2d_from(grid=grid).array, rel=rel
    )


@pytest.mark.parametrize("cls", PARAMETERS)
def test__deflections_are_those_of_the_shape_with_the_kappa_s(cls):
    parameters = PARAMETERS[cls]
    mp = cls(centre=(0.1, -0.2), **parameters)

    shape = cls.__bases__[0](
        centre=(0.1, -0.2),
        kappa_s=mp.kappa_s,
        **{k: v for k, v in parameters.items() if k in ("inner_slope", "scale_radius")},
    )

    assert mp.mass_ap == 3.0
    assert mp.theta_ap == 1.6
    assert mp.deflections_yx_2d_from(grid=grid).array == pytest.approx(
        shape.deflections_yx_2d_from(grid=grid).array, rel=1.0e-6
    )


@pytest.mark.parametrize(
    "cls, name",
    [(cls, name) for cls, parameters in PARAMETERS.items() for name in parameters]
    + [(cls, "centre") for cls in PARAMETERS],
)
def test__jax_jit_and_grad__one_parameter_traced_and_the_rest_floats(cls, name):
    jax, jnp = _jax()

    parameters = {"centre": (0.1, -0.2), **PARAMETERS[cls]}

    def deflections_from(value, xp=jnp):
        mp = cls(**{**parameters, name: value})
        return mp.deflections_yx_2d_from(
            grid=ag.Grid2DIrregular(xp.asarray(grid.array), xp=xp), xp=xp
        ).array

    value = parameters[name]
    expected = deflections_from(value, xp=np)

    # The NumPy and JAX expansions of the gNFW differ by their rounding errors, ~1e-7.
    assert np.asarray(jax.jit(deflections_from)(value)) == pytest.approx(
        expected, rel=2.0e-6 if cls is ag.mp.gNFWApertureMassSph else 1.0e-8
    )

    gradient = jax.jacrev(deflections_from)(value)
    assert all(np.isfinite(leaf).all() for leaf in jax.tree_util.tree_leaves(gradient))

    if name == "mass_ap":
        assert np.asarray(gradient) == pytest.approx(expected / 3.0, rel=2.0e-6)
