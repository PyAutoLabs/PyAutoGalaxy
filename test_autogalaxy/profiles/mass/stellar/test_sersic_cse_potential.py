"""
The Sersic-family lensing potential and the SersicCore deflections, both from the cored
steep ellipsoid (CSE) decomposition (PyAutoGalaxy#871).

The potential used to come from its own expansion in 30 Gaussians. Its gradient was off from
the deflections by 400% at a Sersic index of 0.5, 9% at 0.6, 1% at 4 and 7% at 8. The
SersicCore deflections used 20 Gaussians and were off by 4% at 0.2 arcsec.

The reference deflections are a direct integral of `convergence_func` over homoeoids, which
uses no decomposition.
"""

import numpy as np
import pytest

import autoarray as aa
import autogalaxy as ag

# The major axis is along x, the frame of the direct integral below.
ell_comps = (0.0, 0.15)

radii = np.repeat([0.05, 0.2, 1.0, 3.0], 3)
angles = np.tile([0.1, 0.8, 1.4], 4)
points = np.stack([radii * np.sin(angles), radii * np.cos(angles)], axis=-1)


def _sersic(sersic_index, effective_radius=1.0, ell_comps=ell_comps):
    return ag.mp.Sersic(
        ell_comps=ell_comps,
        effective_radius=effective_radius,
        sersic_index=sersic_index,
    )


def _core(ell_comps=ell_comps, **kwargs):
    return ag.mp.SersicCore(ell_comps=ell_comps, effective_radius=1.0, **kwargs)


sersic_profiles = [
    pytest.param(_sersic(0.5), id="sersic_n0.5"),
    pytest.param(_sersic(0.6), id="sersic_n0.6"),
    pytest.param(_sersic(1.0), id="sersic_n1"),
    pytest.param(_sersic(4.0), id="sersic_n4"),
    pytest.param(_sersic(8.0), id="sersic_n8"),
    pytest.param(_sersic(10.0), id="sersic_n10"),
    pytest.param(_sersic(4.0, effective_radius=0.1), id="sersic_n4_small"),
    pytest.param(_sersic(4.0, ell_comps=(0.0, 0.6)), id="sersic_n4_flat"),
    pytest.param(_sersic(4.0, ell_comps=(0.0, 0.0)), id="sersic_n4_circular"),
    pytest.param(
        ag.mp.SersicGradient(
            ell_comps=ell_comps,
            effective_radius=1.0,
            sersic_index=4.0,
            mass_to_light_gradient=1.0,
        ),
        id="sersic_gradient",
    ),
    pytest.param(
        ag.mp.SersicApertureMass(
            ell_comps=ell_comps, effective_radius=1.0, sersic_index=4.0
        ),
        id="sersic_aperture_mass",
    ),
    pytest.param(
        ag.lmp.Sersic(ell_comps=ell_comps, effective_radius=1.0, sersic_index=4.0),
        id="lmp_sersic",
    ),
]

core_profiles = [
    pytest.param(_core(), id="core_default"),
    pytest.param(_core(radius_break=0.1), id="core_wide_break"),
    pytest.param(_core(sersic_index=2.0, radius_break=0.05), id="core_n2"),
    pytest.param(_core(radius_break=0.1, gamma=0.0), id="core_flat"),
    pytest.param(_core(radius_break=0.1, alpha=10.0), id="core_sharp_break"),
]


def _deflections_via_integral_from(mp, points):
    nodes, weights = np.polynomial.legendre.leggauss(400)
    power = 12.0
    nodes, weights = 0.5 * (nodes + 1.0), 0.5 * weights

    # u = s^12 resolves the cusp of a high Sersic index.
    u = nodes**power
    weights = weights * power * nodes ** (power - 1.0)

    q = float(mp.axis_ratio())
    y, x = points[:, 0:1], points[:, 1:2]
    denominator = 1.0 - (1.0 - q**2) * u

    # The eccentric radius, sqrt(q) times the major-axis radius.
    radius = np.sqrt(q * u * (x**2 + y**2 / denominator))
    convergence = mp.convergence_func(aa.ArrayIrregular(radius))
    convergence = np.asarray(getattr(convergence, "array", convergence))

    return np.stack(
        [
            q * y[:, 0] * np.sum(weights * convergence / denominator**1.5, axis=1),
            q * x[:, 0] * np.sum(weights * convergence / denominator**0.5, axis=1),
        ],
        axis=-1,
    )


def _potential_gradient_from(mp, points, rel_step=1.0e-3):
    def potential(p):
        return np.asarray(mp.potential_2d_from(grid=ag.Grid2DIrregular(p)))

    step = rel_step * np.hypot(points[:, 0], points[:, 1])[:, None]

    return np.stack(
        [
            (
                8.0 * (potential(points + step * d) - potential(points - step * d))
                - (
                    potential(points + 2.0 * step * d)
                    - potential(points - 2.0 * step * d)
                )
            )
            / (12.0 * step[:, 0])
            for d in np.eye(2)
        ],
        axis=-1,
    )


def _deflections_from(mp, points):
    return np.asarray(mp.deflections_yx_2d_from(grid=ag.Grid2DIrregular(points)).array)


def _max_relative_error(values, reference):
    return np.max(
        np.linalg.norm(values - reference, axis=1) / np.linalg.norm(reference, axis=1)
    )


@pytest.mark.parametrize("mp", sersic_profiles + core_profiles)
def test__potential_2d_from__gradient_matches_deflections(mp):
    gradient = _potential_gradient_from(mp=mp, points=points)

    assert _max_relative_error(gradient, _deflections_from(mp, points)) < 1.0e-5


@pytest.mark.parametrize("mp", sersic_profiles + core_profiles)
def test__deflections_and_potential__match_direct_integral(mp):
    reference = _deflections_via_integral_from(mp=mp, points=points)

    assert _max_relative_error(_deflections_from(mp, points), reference) < 2.0e-4
    assert (
        _max_relative_error(_potential_gradient_from(mp, points), reference) < 2.0e-4
    )


@pytest.mark.parametrize(
    "mp",
    [
        pytest.param(_sersic(n, effective_radius=r), id=f"sersic_n{n}_re{r}")
        for n in [1.0, 4.0, 8.0]
        for r in [1.0, 5.0]
    ]
    + [
        pytest.param(
            ag.mp.SersicCore(ell_comps=ell_comps, effective_radius=5.0), id="core"
        ),
        pytest.param(
            ag.mp.SersicGradient(
                ell_comps=ell_comps,
                effective_radius=5.0,
                sersic_index=4.0,
                mass_to_light_gradient=0.2,
            ),
            id="gradient",
        ),
    ],
)
def test__deflections_and_potential__match_direct_integral_at_large_radii(mp):
    """
    The CSEs used to be fitted only out to 7 arcsec whatever the effective radius, and the
    deflections beyond it were wrong by up to 6e-3 (effective radius 1) and 4e-2 (5).
    """
    large_radii = np.repeat([3.0, 7.0, 15.0, 40.0], 3)
    large_points = points * (large_radii / radii)[:, None]

    reference = _deflections_via_integral_from(mp=mp, points=large_points)

    assert _max_relative_error(_deflections_from(mp, large_points), reference) < 1.0e-4
    assert (
        _max_relative_error(_potential_gradient_from(mp, large_points), reference)
        < 1.0e-4
    )


@pytest.mark.parametrize("effective_radius", [0.1, 1.0, 20.0])
@pytest.mark.parametrize(
    "profile_fn",
    [
        pytest.param(
            lambda n=n, **kwargs: ag.mp.Sersic(sersic_index=n, **kwargs),
            id=f"sersic_n{n}",
        )
        for n in [0.5, 0.6, 0.8, 0.9]
    ]
    + [
        pytest.param(
            lambda n=n, g=g, **kwargs: ag.mp.SersicGradient(
                sersic_index=n, mass_to_light_gradient=g, **kwargs
            ),
            id=f"gradient_{g}_n{n}",
        )
        for n, g in [
            (0.5, 0.2),
            (0.5, 0.6),
            (4.0, 0.6),
            (0.6, 1.0),
            (4.0, 1.0),
            (0.6, 1.5),
            (1.0, 1.5),
            (4.0, 1.5),
        ]
    ]
    + [
        pytest.param(
            lambda **kwargs: ag.mp.SersicCore(sersic_index=0.6, **kwargs),
            id="core_n0.6",
        )
    ],
)
def test__deflections_and_potential__match_direct_integral__low_index_or_steep_gradient(
    profile_fn, effective_radius
):
    """
    These profiles were wrong by up to 0.4 (a Sersic index of 0.5) and 3e-2 (a gradient of
    1.5). The low index was worst at large radii and the steep gradient at small radii.
    """
    mp = profile_fn(ell_comps=ell_comps, effective_radius=effective_radius)

    all_radii = np.repeat([0.01, 0.05, 0.3, 1.0, 3.0, 7.0, 15.0, 40.0], 3)
    all_angles = np.tile([0.1, 0.8, 1.4], 8)
    all_points = np.stack(
        [all_radii * np.sin(all_angles), all_radii * np.cos(all_angles)], axis=-1
    )

    reference = _deflections_via_integral_from(mp=mp, points=all_points)

    assert _max_relative_error(_deflections_from(mp, all_points), reference) < 1.0e-3
    assert (
        _max_relative_error(_potential_gradient_from(mp, all_points), reference)
        < 1.0e-3
    )


def _values_and_jacobian_from(func, params):
    """The values and Jacobian of a JAX function from one jitted program."""
    import jax
    import jax.numpy as jnp

    def func_twice(params):
        values = func(params)
        return values, values

    jacobian, values = jax.jit(jax.jacfwd(func_twice, has_aux=True))(
        jnp.asarray(params)
    )
    return np.asarray(values), np.asarray(jacobian)


@pytest.mark.usefixtures("fast_jax_compiles")
@pytest.mark.parametrize("n, gradient", [(0.5, 0.0), (0.6, 0.6), (1.0, 1.5)])
def test__jax__matches_numpy__low_index_or_steep_gradient(n, gradient):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    grid = ag.Grid2DIrregular(points)

    def deflections(params, xp=np):
        mp = ag.mp.SersicGradient(
            ell_comps=ell_comps,
            effective_radius=params[0],
            sersic_index=params[1],
            mass_to_light_gradient=params[2],
        )
        return mp.deflections_yx_2d_from(grid=grid, xp=xp).array

    params = np.array([1.0, n, gradient])

    with jax.enable_x64(True):
        values, jacobian = _values_and_jacobian_from(
            lambda p: deflections(p, xp=jnp), params
        )

    assert _max_relative_error(values, np.asarray(deflections(params))) < 1.0e-5
    assert np.isfinite(jacobian).all()


@pytest.mark.parametrize("mp", [_sersic(4.0), _core()], ids=["sersic", "core"])
def test__potential_2d_from__is_zero_at_the_centre(mp):
    potential = mp.potential_2d_from(grid=ag.Grid2DIrregular([(0.0, 0.0)]))

    assert potential[0] == pytest.approx(0.0, abs=1.0e-12)


def test__sersic_core__zero_mass_to_light_ratio_gives_zero():
    mp = _core(mass_to_light_ratio=0.0)

    assert (_deflections_from(mp, points) == 0.0).all()
    assert (
        np.asarray(mp.potential_2d_from(grid=ag.Grid2DIrregular(points))) == 0.0
    ).all()


@pytest.mark.usefixtures("fast_jax_compiles")
@pytest.mark.parametrize("e", [(0.0, 0.0), (0.1, -0.05)], ids=["circular", "elliptical"])
@pytest.mark.parametrize(
    "profile_fn, method",
    [
        (lambda e: _sersic(4.0, ell_comps=e), "potential_2d_from"),
        (lambda e: _core(ell_comps=e), "potential_2d_from"),
        (lambda e: _core(ell_comps=e), "deflections_yx_2d_from"),
    ],
    ids=["sersic_potential", "core_potential", "core_deflections"],
)
def test__jax__matches_numpy_with_correct_ell_comps_gradient(profile_fn, method, e):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    grid = ag.Grid2DIrregular(points)

    def values(e, xp=np):
        return getattr(profile_fn((e[0], e[1])), method)(grid=grid, xp=xp).array

    e = np.array(e)

    with jax.enable_x64(True):
        values_jax, jacobian = _values_and_jacobian_from(
            lambda e: values(e, xp=jnp), e
        )

    values_np = np.asarray(values(e))
    assert values_jax == pytest.approx(values_np, abs=1.0e-6 * np.abs(values_np).max())

    h = 2.0e-3
    jacobian_fd = np.stack(
        [
            (
                8.0 * (values(e + h * d) - values(e - h * d))
                - (values(e + 2.0 * h * d) - values(e - 2.0 * h * d))
            )
            / (12.0 * h)
            for d in np.eye(2)
        ],
        axis=-1,
    )

    assert jacobian == pytest.approx(
        jacobian_fd, abs=1.0e-4 * np.abs(jacobian_fd).max()
    )


def test__jax__potential_has_a_finite_gradient_at_the_centre():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    with jax.enable_x64(True):
        gradient = jax.grad(
            lambda p: jnp.sum(
                _sersic(4.0)
                .potential_2d_from(grid=ag.Grid2DIrregular(p), xp=jnp)
                .array
            )
        )(jnp.zeros((1, 2)))

    assert np.isfinite(np.asarray(gradient)).all()
