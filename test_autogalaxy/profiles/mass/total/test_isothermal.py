import inspect

import numpy as np
import pytest

import autogalaxy as ag

from autogalaxy.operate.lens_calc import LensCalc

grid = ag.Grid2DIrregular([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [2.0, 4.0]])


# fmt: off
# profile_cls, kwargs, point, deflection_y, deflection_x, rel
@pytest.mark.parametrize(
    "profile_cls, kwargs, point, deflection_y, deflection_x, rel",
    [
        (ag.mp.IsothermalSph, dict(centre=(-0.7, 0.5), einstein_radius=1.3), [0.1875, 0.1625], 1.21510, -0.46208, 1e-4),
        (ag.mp.IsothermalSph, dict(centre=(-0.1, 0.1), einstein_radius=5.0), [0.1875, 0.1625], 4.88588, 1.06214, 1e-4),
        (ag.mp.Isothermal, dict(centre=(0, 0), ell_comps=(0.0, 0.333333), einstein_radius=1.0), [0.1625, 0.1625], 0.79421, 0.50734, 1e-3),
    ],
    ids=["isothermal_sph_config_1", "isothermal_sph_config_2", "isothermal_ell_config_1"],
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
    ["deflections_yx_2d_from", "convergence_2d_from", "potential_2d_from"],
    ids=["deflections", "convergence", "potential"],
)
def test__elliptical_vs_spherical(func):
    elliptical = ag.mp.Isothermal(
        centre=(1.1, 1.1), ell_comps=(0.0, 0.0), einstein_radius=3.0
    )
    spherical = ag.mp.IsothermalSph(centre=(1.1, 1.1), einstein_radius=3.0)

    assert getattr(elliptical, func)(grid=grid).array == pytest.approx(
        getattr(spherical, func)(grid=grid).array, 1e-4
    )


# fmt: off
# profile_cls, kwargs, point, expected, rel
@pytest.mark.parametrize(
    "profile_cls, kwargs, point, expected, rel",
    [
        (ag.mp.IsothermalSph, dict(centre=(0.0, 0.0), einstein_radius=2.0), [0.0, 1.0], 0.5 * 2.0, 1e-3),
        (ag.mp.Isothermal, dict(centre=(0.0, 0.0), ell_comps=(0.0, 0.0), einstein_radius=1.0), [0.0, 1.0], 0.5, 1e-3),
        (ag.mp.Isothermal, dict(centre=(0.0, 0.0), ell_comps=(0.0, 0.0), einstein_radius=2.0), [0.0, 1.0], 0.5 * 2.0, 1e-3),
        (ag.mp.Isothermal, dict(centre=(0.0, 0.0), ell_comps=(0.0, 0.333333), einstein_radius=1.0), [0.0, 1.0], 0.66666, 1e-3),
    ],
    ids=["isothermal_sph", "isothermal_no_ell", "isothermal_einstein_radius_2", "isothermal_with_ell_comps"],
)
# fmt: on
def test__convergence_2d_from(profile_cls, kwargs, point, expected, rel):
    mp = profile_cls(**kwargs)

    convergence = mp.convergence_2d_from(grid=ag.Grid2DIrregular([point]))

    assert convergence == pytest.approx(expected, rel)


def test__convergence_2d_from__forwards_xp_to_convergence_func(monkeypatch):
    """
    ``convergence_2d_from`` must pass its ``xp`` through to ``convergence_func``; dropping it makes
    ``axis_ratio`` fall back to NumPy, which breaks ``jax.jit`` when ``ell_comps`` are tracers.

    The array decorators swap any non-NumPy ``xp`` for ``jax.numpy``, so the undecorated method is called
    with a NumPy-delegating spy module (keeping this test jax-free) and the decorated elliptical radii are
    stubbed.
    """

    class SpyXp:
        def __getattr__(self, name):
            return getattr(np, name)

    spy_xp = SpyXp()

    mp = ag.mp.Isothermal(
        centre=(0.0, 0.0), ell_comps=(0.0, 0.333333), einstein_radius=1.0
    )

    received_xp = []
    convergence_func = mp.convergence_func

    def spy_convergence_func(grid_radius, xp=np):
        received_xp.append(xp)
        return convergence_func(grid_radius=grid_radius, xp=xp)

    monkeypatch.setattr(mp, "convergence_func", spy_convergence_func)
    grid_eta = ag.ArrayIrregular(values=[1.0])

    monkeypatch.setattr(
        mp, "elliptical_radii_grid_from", lambda grid, xp=np, **kwargs: grid_eta
    )

    convergence_2d_from = inspect.unwrap(ag.mp.Isothermal.convergence_2d_from)

    convergence = convergence_2d_from(mp, grid=ag.Grid2DIrregular([[0.0, 1.0]]), xp=spy_xp)

    assert received_xp == [spy_xp]
    assert convergence == pytest.approx(0.66666, 1e-3)


# fmt: off
# profile_cls, kwargs, point, expected, rel
@pytest.mark.parametrize(
    "profile_cls, kwargs, point, expected, rel",
    [
        (ag.mp.IsothermalSph, dict(centre=(-0.7, 0.5), einstein_radius=1.3), [0.1875, 0.1625], 1.23435, 1e-3),
        (ag.mp.Isothermal, dict(centre=(-0.7, 0.5), ell_comps=(0.152828, -0.088235), einstein_radius=1.3), [0.1625, 0.1625], 1.19268, 1e-3),
    ],
    ids=["isothermal_sph", "isothermal_elliptical"],
)
# fmt: on
def test__potential_2d_from(profile_cls, kwargs, point, expected, rel):
    mp = profile_cls(**kwargs)

    potential = mp.potential_2d_from(grid=ag.Grid2DIrregular([point]))

    assert potential == pytest.approx(expected, rel)


# The shear is checked as a multiple of the convergence at the same point.
# fmt: off
# profile_cls, kwargs, point, shear_y_per_convergence, shear_x_per_convergence
@pytest.mark.parametrize(
    "profile_cls, kwargs, point, shear_y_per_convergence, shear_x_per_convergence",
    [
        (ag.mp.IsothermalSph, dict(centre=(0.0, 0.0), einstein_radius=2.0), [0.0, 1.0], 0.0, -1.0),
        (ag.mp.IsothermalSph, dict(centre=(0.0, 0.0), einstein_radius=2.0), [2.0, 1.0], -(4.0 / 5.0), (3.0 / 5.0)),
        (ag.mp.IsothermalSph, dict(centre=(0.0, 0.0), einstein_radius=2.0), [3.0, 5.0], -(30.0 / 34.0), -(16.0 / 34.0)),
        (ag.mp.Isothermal, dict(centre=(0.0, 0.0), ell_comps=(0.0, 0.0), einstein_radius=2.0), [0.0, 1.0], 0.0, -1.0),
    ],
    ids=["isothermal_sph_grid_1", "isothermal_sph_grid_2", "isothermal_sph_grid_3", "isothermal_no_ell"],
)
# fmt: on
def test__shear_yx_2d_from__multiple_of_convergence(
    profile_cls, kwargs, point, shear_y_per_convergence, shear_x_per_convergence
):
    mp = profile_cls(**kwargs)

    convergence = mp.convergence_2d_from(grid=ag.Grid2DIrregular([point]))
    shear = mp.shear_yx_2d_from(grid=ag.Grid2DIrregular([point]))

    assert shear[0, 0] == pytest.approx(
        shear_y_per_convergence * convergence.array[0], 1e-4
    )
    assert shear[0, 1] == pytest.approx(
        shear_x_per_convergence * convergence.array[0], 1e-4
    )


def test__shear_yx_2d_from__isothermal_with_ell_comps():
    mp = ag.mp.Isothermal(centre=(0.0, 0.0), ell_comps=(0.3, 0.4), einstein_radius=2.0)

    shear = mp.shear_yx_2d_from(grid=ag.Grid2DIrregular([[0.0, 1.0]]))

    assert shear[0, 0] == pytest.approx(0.0, abs=1e-4)
    assert shear[0, 1] == pytest.approx(-1.11803398874, 1e-4)


def test__shear_yx_2d_from__matches_via_hessian():
    """
    The analytic ``Isothermal.shear_yx_2d_from`` and the numerical
    ``LensCalc.shear_yx_2d_via_hessian_from`` must agree to within finite-difference accuracy at every grid
    point: both compute the same physical shear in the same ``[gamma_2, gamma_1]`` convention, the former
    via a closed-form formula and the latter via Richardson-extrapolated derivatives of
    ``deflections_yx_2d_from``.

    This cross-check guards against either path silently drifting (e.g. a sign flip, a column swap, or a
    rotation-frame mistake) and pins the convention that downstream weak-lensing code relies on.
    """
    grid = ag.Grid2DIrregular(values=[(0.7, 0.5), (1.0, 1.0), (-0.3, 0.6), (1.5, -0.4)])

    mp = ag.mp.Isothermal(
        centre=(0.0, 0.0), ell_comps=(0.1, -0.1), einstein_radius=2.0
    )

    shear_analytic = mp.shear_yx_2d_from(grid=grid)
    shear_via_hessian = LensCalc.from_mass_obj(mp).shear_yx_2d_via_hessian_from(grid=grid)

    np.testing.assert_allclose(
        np.asarray(shear_analytic), np.asarray(shear_via_hessian), rtol=1e-3, atol=1e-6
    )


def _deflections_old_closed_form(mass, grid):
    """
    The pre-series closed-form SIE deflections (Kormann et al. 1994), evaluated with the profile's own axis ratio
    for an unrotated profile centred on the origin. Well conditioned for every q < 1 used below.
    """
    q = mass.axis_ratio()
    s = np.sqrt(1.0 - q**2)
    factor = 2.0 * mass.einstein_radius_rescaled() * q / s
    y, x = grid.array[:, 0], grid.array[:, 1]
    psi = np.sqrt(q**2 * x**2 + y**2 + 1e-16)
    return np.vstack((factor * np.arctanh(s * y / psi), factor * np.arctan(s * x / psi))).T


@pytest.mark.parametrize("axis_ratio", [0.5, 0.9, 0.9999, 1.0 - 1.0e-7])
def test__deflections_yx_2d_from__matches_closed_form_up_to_circular_limit(axis_ratio):
    mass = ag.mp.Isothermal(
        centre=(0.0, 0.0),
        ell_comps=ag.convert.ell_comps_from(axis_ratio=axis_ratio, angle=0.0),
        einstein_radius=1.3,
    )

    assert mass.axis_ratio() == pytest.approx(axis_ratio, rel=1.0e-12)

    deflections = mass.deflections_yx_2d_from(grid=grid)

    assert deflections.array == pytest.approx(
        _deflections_old_closed_form(mass, grid), rel=1.0e-12
    )


def test__deflections_yx_2d_from__circular_limit_equals_isothermal_sph():
    ell = ag.mp.Isothermal(centre=(0.1, -0.2), ell_comps=(0.0, 0.0), einstein_radius=1.3)
    sph = ag.mp.IsothermalSph(centre=(0.1, -0.2), einstein_radius=1.3)

    assert ell.deflections_yx_2d_from(grid=grid).array == pytest.approx(
        sph.deflections_yx_2d_from(grid=grid).array, rel=1.0e-12
    )


@pytest.mark.parametrize("ell_comps", [(0.0, 0.0), (3.0e-6, -2.0e-6)])
def test__deflections_yx_2d_from__jax_grad_ell_comps_near_circular_matches_finite_difference(
    ell_comps,
):
    """
    At and near ell_comps = (0, 0) the gradient of the deflections with respect to the ellipticity components must
    be the true one, not zero (an axis-ratio clamp) or NaN (the polar conversion at the origin).
    """
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    with jax.enable_x64(True):
        small_grid = ag.Grid2D.uniform(shape_native=(3, 3), pixel_scales=0.3)
        weights = jnp.asarray(np.random.default_rng(1).normal(size=(9, 2)))

        def f(e):
            mass = ag.mp.Isothermal(
                centre=(0.01, 0.02), ell_comps=(e[0], e[1]), einstein_radius=1.0
            )
            return jnp.sum(
                mass.deflections_yx_2d_from(grid=small_grid, xp=jnp).array * weights
            )

        e = jnp.array(ell_comps)
        grad = np.asarray(jax.grad(f)(e))

        h = 1.0e-4
        fd = np.array(
            [
                (f(e + jnp.array([h, 0.0])) - f(e - jnp.array([h, 0.0]))) / (2 * h),
                (f(e + jnp.array([0.0, h])) - f(e - jnp.array([0.0, h]))) / (2 * h),
            ]
        )

        assert np.all(np.isfinite(grad))
        assert grad == pytest.approx(fd, abs=1.0e-6)


@pytest.mark.parametrize("ell_comps", [(0.0, 0.0), (1.0e-6, 0.0), (0.0, 1.0e-6)])
def test__deflections_yx_2d_from__near_circular_on_the_y_axis_raises_no_warning(ell_comps):
    """
    On the y-axis |y / Psi| = 1, so near the circular limit, where the closed form is evaluated but not used, a safe
    s of 1 made it arctanh(1): a divide-by-zero warning, and in JAX a NaN reverse-mode gradient.
    """
    mass = ag.mp.Isothermal(centre=(0.0, 0.0), ell_comps=ell_comps, einstein_radius=1.3)
    y_axis_grid = ag.Grid2DIrregular([(1.0, 0.0), (-2.0, 0.0)])

    with np.errstate(all="raise"):
        deflections = mass.deflections_yx_2d_from(grid=y_axis_grid)

    assert deflections.array == pytest.approx(
        np.array([[1.3, 0.0], [-1.3, 0.0]]), abs=1.0e-5
    )


def test__deflections_yx_2d_from__jax_reverse_gradient_near_circular_on_the_y_axis_is_finite():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    with jax.enable_x64(True):
        y_axis_grid = ag.Grid2DIrregular([(1.0, 0.0), (-2.0, 0.0)])

        def f(e):
            mass = ag.mp.Isothermal(
                centre=(0.0, 0.0), ell_comps=(e[0], e[1]), einstein_radius=1.3
            )
            return mass.deflections_yx_2d_from(grid=y_axis_grid, xp=jnp).array[0, 0]

        e = jnp.array([0.0, 1.0e-6])
        reverse = np.asarray(jax.grad(f)(e))

        assert np.all(np.isfinite(reverse))
        assert reverse == pytest.approx(np.asarray(jax.jacfwd(f)(e)), abs=1.0e-10)
