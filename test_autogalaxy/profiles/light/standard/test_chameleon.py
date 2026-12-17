from __future__ import division, print_function
import numpy as np
import pytest

import autogalaxy as ag

grid = ag.Grid2DIrregular([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [2.0, 4.0]])


# fmt: off
# kwargs, point, expected, rel
@pytest.mark.parametrize(
    "kwargs, point, expected, rel",
    [
        (dict(ell_comps=(0.0, 0.0), intensity=1.0, core_radius_0=0.1, core_radius_1=0.3), [0.0, 1.0], 0.018605, 1e-3),
        (dict(ell_comps=(0.5, 0.0), intensity=3.0, core_radius_0=0.2, core_radius_1=0.4), [0.0, 1.5], 0.0078149, 1e-3),
        (dict(ell_comps=(0.0, 0.333333), intensity=3.0, core_radius_0=0.2, core_radius_1=0.4), [1.0, 0.0], 0.024993, 1e-3),
    ],
    ids=["circular", "ell_comps_0p5_0__intensity_3", "ell_comps_0_333__intensity_3"],
)
# fmt: on
def test__image_2d_from(kwargs, point, expected, rel):
    lp = ag.lp.Chameleon(**kwargs)

    image = lp.image_2d_from(grid=ag.Grid2DIrregular([point]))

    assert image == pytest.approx(expected, rel)


def test__image_2d_from__spherical_profile__matches_elliptical_with_zero_ellipticity():
    elliptical = ag.lp.Chameleon(
        ell_comps=(0.0, 0.0),
        intensity=3.0,
        core_radius_0=0.2,
        core_radius_1=0.4,
    )

    spherical = ag.lp.ChameleonSph(intensity=3.0, core_radius_0=0.2, core_radius_1=0.4)

    image_elliptical = elliptical.image_2d_from(grid=grid)
    image_spherical = spherical.image_2d_from(grid=grid)

    assert image_elliptical.array == pytest.approx(image_spherical.array, 1.0e-4)


def test__image_2d_from__jit_over_ell_comps_matches_numpy():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    with jax.enable_x64(True):
        grid = ag.Grid2DIrregular([[0.7, 0.3], [-0.5, 0.9], [1.2, -1.0]])

        @jax.jit
        def f(e):
            lp = ag.lp.Chameleon(ell_comps=(e[0], e[1]), intensity=1.0)
            return lp.image_2d_from(grid=grid, xp=jnp).array

        image = f(jnp.asarray([0.2, -0.1]))

        lp = ag.lp.Chameleon(ell_comps=(0.2, -0.1), intensity=1.0)

        assert np.asarray(image) == pytest.approx(
            np.asarray(lp.image_2d_from(grid=grid)), abs=1.0e-12
        )


def test__image_2d_from__circular__is_exact():
    # No axis-ratio clamp: the circular image is the circular formula to round-off.
    lp = ag.lp.ChameleonSph(intensity=3.0, core_radius_0=0.2, core_radius_1=0.4)

    radii = np.sqrt(np.sum(np.square(grid.array), axis=1))
    expected = 1.5 * (
        1.0 / np.sqrt(radii**2 + 0.2**2) - 1.0 / np.sqrt(radii**2 + 0.4**2)
    )

    assert lp.image_2d_from(grid=grid).array == pytest.approx(expected, rel=1.0e-14)


@pytest.mark.parametrize("ell_comps", [(0.0, 0.0), (1.0e-7, 0.0), (0.0, 3.0e-6)])
@pytest.mark.parametrize(
    "profile_cls, method",
    [
        (ag.lp.Chameleon, "image_2d_from"),
        (ag.lmp.Chameleon, "image_2d_from"),
        (ag.lmp.Chameleon, "convergence_2d_from"),
        (ag.lmp.Chameleon, "deflections_yx_2d_from"),
        (ag.lmp.Chameleon, "potential_2d_from"),
    ],
)
def test__gradient_wrt_ell_comps__near_circular(profile_cls, method, ell_comps):
    # A clamp of the axis ratio makes these gradients 210 to 500 times too large at zero
    # ellipticity (PyAutoGalaxy#869).
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    with jax.enable_x64(True):
        points = ag.Grid2DIrregular([[0.3, 0.4], [-1.0, 1.5], [2.0, -0.5]])

        def func(e):
            profile = profile_cls(
                ell_comps=(e[0], e[1]),
                intensity=2.8,
                core_radius_0=0.1,
                core_radius_1=0.5,
            )
            return getattr(profile, method)(grid=points, xp=jnp).array

        e = np.array(ell_comps)
        jacobian = np.asarray(jax.jacrev(func)(jnp.asarray(e)))

        # Fourth-order central differences, with a step far outside the old clamp.
        h = 1.0e-3
        jacobian_fd = np.stack(
            [
                (
                    8.0 * (func(e + h * d) - func(e - h * d))
                    - (func(e + 2.0 * h * d) - func(e - 2.0 * h * d))
                )
                / (12.0 * h)
                for d in np.eye(2)
            ],
            axis=-1,
        )

    assert jacobian == pytest.approx(
        jacobian_fd, abs=1.0e-6 * np.abs(jacobian_fd).max()
    )
