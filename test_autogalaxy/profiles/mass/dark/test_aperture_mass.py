import numpy as np
import pytest

import autofit as af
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


ELLIPTICAL = {
    ag.mp.gNFWApertureMass: ag.mp.gNFWApertureMassSph,
    ag.mp.NFWApertureMass: ag.mp.NFWApertureMassSph,
}

ELLIPTICAL_SHAPES = [(ag.mp.NFWApertureMass, {})] + [
    (ag.mp.gNFWApertureMass, {"inner_slope": inner_slope})
    for inner_slope in (0.0, 1.0, 1.5, 2.4)
]


def _fine_ring_mass(mp, radius, total_angles=1024):
    """
    The mass inside a circle from many more points than `ring_mass_from` uses, which would
    show an error of its 64 angles that normalising with the same 64 hides.
    """
    angles = 2.0 * np.pi * np.arange(total_angles) / total_angles
    directions = np.stack((np.sin(angles), np.cos(angles)), axis=-1)
    deflections = mp.deflections_yx_2d_from(
        grid=ag.Grid2DIrregular(np.array(mp.centre) + radius * directions)
    )
    return np.pi * radius * np.mean(np.sum(deflections.array * directions, axis=1))


def _convergence_mass(mp, radius):
    """
    The integral of `convergence_2d_from` over a circle about the profile's centre, with
    r = radius u^4 and the angles of one quadrant from the major axis.
    """
    nodes, weights = np.polynomial.legendre.leggauss(80)
    nodes, weights = 0.5 * (nodes + 1.0), 0.5 * weights
    angles = np.radians(mp.angle()) + 0.5 * np.pi * (np.arange(32) + 0.5) / 32

    directions = np.stack((np.sin(angles), np.cos(angles)), axis=-1)
    points = np.array(mp.centre) + (radius * nodes**4)[:, None, None] * directions
    convergence = mp.convergence_2d_from(
        grid=ag.Grid2DIrregular(points.reshape(-1, 2))
    ).array.reshape(80, 32)

    return (
        8.0 * np.pi * radius**2 * np.sum(weights * nodes**7 * convergence.mean(axis=1))
    )


@pytest.mark.parametrize("cls, shape", ELLIPTICAL_SHAPES)
@pytest.mark.parametrize(
    "axis_ratio, centre, scale_radius, theta_ap",
    [
        (0.7, (0.1, -0.2), 1.0, 1.6),
        (0.3, (0.0, 0.0), 10.0, 0.5),
        (0.3, (-0.3, 0.2), 1.0, 1.6),
    ],
)
def test__elliptical__circular_aperture_encloses_mass_ap(
    cls, shape, axis_ratio, centre, scale_radius, theta_ap
):
    jax, jnp = _jax()

    def mass_from(params, xp=jnp):
        mp = cls(centre=centre, theta_ap=theta_ap, **params)
        return ring_mass_and_convergence_from(
            mass_obj=mp, radius=theta_ap, centre=centre, xp=xp
        )[0]

    params = {
        "ell_comps": ag.convert.ell_comps_from(axis_ratio=axis_ratio, angle=25.0),
        "mass_ap": 3.0,
        "scale_radius": scale_radius,
        **shape,
    }

    assert mass_from(params, xp=np) == pytest.approx(3.0, rel=1.0e-8)
    assert float(jax.jit(mass_from)(params)) == pytest.approx(3.0, rel=1.0e-8)

    mp = cls(centre=centre, theta_ap=theta_ap, **params)

    assert _fine_ring_mass(mp=mp, radius=theta_ap) == pytest.approx(3.0, rel=1.0e-8)

    # The gNFW deflections are a multi-Gaussian expansion; its convergence is not.
    assert _convergence_mass(mp=mp, radius=theta_ap) == pytest.approx(
        3.0, rel=2.0e-4 if cls is ag.mp.gNFWApertureMass else 1.0e-8
    )


@pytest.mark.parametrize("cls, shape", ELLIPTICAL_SHAPES)
def test__elliptical__no_ellipticity_is_the_spherical_class(cls, shape):
    parameters = {"centre": (0.1, -0.2), "mass_ap": 3.0, "theta_ap": 1.6, **shape}

    mp = cls(scale_radius=10.0, **parameters)
    sph = ELLIPTICAL[cls](scale_radius=10.0, **parameters)

    assert mp.kappa_s == pytest.approx(sph.kappa_s, rel=1.0e-12)
    assert mp.deflections_yx_2d_from(grid=grid).array == pytest.approx(
        sph.deflections_yx_2d_from(grid=grid).array, rel=1.0e-12
    )


@pytest.mark.parametrize("cls", ELLIPTICAL)
def test__elliptical__kappa_s_does_not_depend_on_the_angle(cls):
    kappa_s = [
        cls(
            ell_comps=ag.convert.ell_comps_from(axis_ratio=0.4, angle=angle),
            mass_ap=3.0,
            scale_radius=10.0,
        ).kappa_s
        for angle in (0.0, 17.0, 45.0, 90.0, 140.0)
    ]

    assert kappa_s == pytest.approx(5 * [kappa_s[0]], rel=1.0e-10)


@pytest.mark.parametrize(
    "cls, name, value",
    [
        (cls, name, value)
        for cls, sph in ELLIPTICAL.items()
        for name, value in [
            ("centre", (0.1, -0.2)),
            ("ell_comps", (0.1, 0.2)),
            ("ell_comps", (0.0, 0.0)),
            *PARAMETERS[sph].items(),
        ]
    ],
)
def test__elliptical__jax_jit_and_grad__one_parameter_traced_and_the_rest_floats(
    cls, name, value
):
    jax, jnp = _jax()

    parameters = {
        "centre": (0.1, -0.2),
        "ell_comps": (0.1, 0.2),
        **PARAMETERS[ELLIPTICAL[cls]],
    }

    def deflections_from(value, xp=jnp):
        mp = cls(**{**parameters, name: value})
        return mp.deflections_yx_2d_from(
            grid=ag.Grid2DIrregular(xp.asarray(grid.array), xp=xp), xp=xp
        ).array

    if cls is ag.mp.NFWApertureMass:
        # A traced ellipticity of zero is moved off the origin by ~1e-8 (`convert._nudge_off_origin`).
        rel = 1.0e-7 if value == (0.0, 0.0) else 1.0e-8
    elif value == (0.0, 0.0):
        # A traced ellipticity of zero is evaluated at an axis ratio of 0.9999 (a `gNFW`
        # behaviour), where NumPy uses the spherical form.
        rel = 2.0e-4
    else:
        rel = 2.0e-6

    assert np.asarray(jax.jit(deflections_from)(value)) == pytest.approx(
        deflections_from(value, xp=np), rel=rel
    )

    gradient = jax.jacrev(deflections_from)(value)
    assert all(np.isfinite(leaf).all() for leaf in jax.tree_util.tree_leaves(gradient))


@pytest.mark.parametrize(
    "cls, prior_count",
    [
        (ag.mp.gNFWApertureMass, 7),
        (ag.mp.gNFWApertureMassSph, 5),
        (ag.mp.NFWApertureMass, 6),
        (ag.mp.NFWApertureMassSph, 4),
    ],
)
def test__default_model(cls, prior_count):
    model = af.Model(cls)

    assert model.prior_count == prior_count
    assert model.theta_ap == 1.0
