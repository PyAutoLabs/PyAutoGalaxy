"""
The gradient of a light profile whose centre is exactly on a pixel centre.

The radius of a light profile is a square root, whose derivative is infinite at zero, so a coordinate exactly on the
centre used to make the JAX gradient of the whole image NaN while the image itself was finite. The usual prior median
of a centre is (0.0, 0.0), which is a pixel centre of every grid with an odd number of pixels per side.

Not covered here, because the radius is not what makes their gradient NaN:

- `SersicCore` and `ExponentialCore`, whose image is infinite at the centre.
- `ShapeletPolar` and `ShapeletExponential`, which do not use the radius of the other profiles.
"""

import importlib.util

import numpy as np
import pytest

import autogalaxy as ag

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("jax") is None,
    reason="requires jax",
)

CENTRE = (0.1, -0.2)
ELL = {"ell_comps": (0.15, 0.05)}
MULTIPOLE = {"multipole_3_comps": (0.05, 0.02), "multipole_4_comps": (0.03, -0.01)}

PROFILES = {
    "lp.Gaussian": (ag.lp.Gaussian, {**ELL, "sigma": 0.3}),
    "lp.GaussianSph": (ag.lp.GaussianSph, {"sigma": 0.3}),
    "lp.GaussianMultipole": (
        ag.lp.GaussianMultipole,
        {**ELL, **MULTIPOLE, "sigma": 0.3},
    ),
    "lp.Moffat": (ag.lp.Moffat, {**ELL, "alpha": 0.5, "beta": 2.0}),
    "lp.MoffatSph": (ag.lp.MoffatSph, {"alpha": 0.5, "beta": 2.0}),
    "lp.ElsonFreeFall": (ag.lp.ElsonFreeFall, {**ELL, "effective_radius": 0.4}),
    "lp.Chameleon": (
        ag.lp.Chameleon,
        {**ELL, "core_radius_0": 0.05, "core_radius_1": 0.5},
    ),
    "lp.Exponential": (ag.lp.Exponential, {**ELL, "effective_radius": 0.6}),
    "lp.Sersic": (
        ag.lp.Sersic,
        {**ELL, "effective_radius": 0.6, "sersic_index": 2.5},
    ),
    # The image of this index is smooth at the centre, so its second derivative there is a finite number.
    "lp.Sersic_index_0.5": (
        ag.lp.Sersic,
        {**ELL, "effective_radius": 0.6, "sersic_index": 0.5},
    ),
    "lp.SersicSph": (ag.lp.SersicSph, {"effective_radius": 0.6, "sersic_index": 2.5}),
    "lp.DevVaucouleurs": (ag.lp.DevVaucouleurs, {**ELL, "effective_radius": 0.6}),
    "lp_linear.Gaussian": (ag.lp_linear.Gaussian, {**ELL, "sigma": 0.3}),
    "lp_linear.Sersic": (
        ag.lp_linear.Sersic,
        {**ELL, "effective_radius": 0.6, "sersic_index": 2.5},
    ),
    "lp_operated.Gaussian": (ag.lp_operated.Gaussian, {**ELL, "sigma": 0.3}),
}


def grid_with_pixel_on_centre():
    mask = ag.Mask2D.circular(shape_native=(25, 25), pixel_scales=0.1, radius=1.0)
    grid = ag.Grid2D.from_mask(mask, over_sample_size=1)

    centre = grid.array[np.argmin(np.sum((grid.array - np.array(CENTRE)) ** 2, axis=1))]

    # The exact floating point values of the pixel centre, which can differ from `CENTRE` by rounding error.
    return grid, (float(centre[0]), float(centre[1]))


def finite_difference_from(func, parameters, step=1.0e-6):
    gradient = np.zeros(len(parameters))

    for i in range(len(parameters)):
        offset = np.zeros(len(parameters))
        offset[i] = step
        gradient[i] = (func(parameters + offset) - func(parameters - offset)) / (
            2.0 * step
        )

    return gradient


def flat_parameters_from(kwargs):
    return np.concatenate([np.atleast_1d(value) for value in kwargs.values()])


def kwargs_from(vector, kwargs):
    unflattened, i = {}, 0

    for name, value in kwargs.items():
        if isinstance(value, tuple):
            unflattened[name] = (vector[i], vector[i + 1])
            i += 2
        else:
            unflattened[name] = vector[i]
            i += 1

    return unflattened


@pytest.mark.parametrize("name", PROFILES)
def test__jax_grad_of_image__centre_on_pixel_centre__matches_finite_difference(name):
    import jax
    import jax.numpy as jnp

    cls, kwargs = PROFILES[name]
    grid, centre = grid_with_pixel_on_centre()
    kwargs = {"centre": centre, **kwargs}

    def total(vector, xp=jnp):
        image = cls(**kwargs_from(vector, kwargs)).image_2d_from(grid=grid, xp=xp)
        return xp.sum(image.array**2)

    parameters = flat_parameters_from(kwargs)

    with jax.enable_x64(True):
        gradient = np.asarray(jax.jit(jax.grad(total))(jnp.array(parameters)))

    assert np.all(np.isfinite(gradient))

    # The image at the centre is a peak, which is the same on both sides of the pixel, so the central difference is
    # defined even for the profiles which have a cusp there.
    assert gradient == pytest.approx(
        finite_difference_from(lambda vector: total(vector, xp=np), parameters),
        rel=1.0e-4,
        abs=1.0e-6,
    )


def test__jax_grad_of_image__sersic_multipole__centre_on_pixel_centre__is_finite():
    """
    The odd multipole makes the cusp different on both sides of the centre, so there is no finite difference to match.
    """
    import jax
    import jax.numpy as jnp

    grid, centre = grid_with_pixel_on_centre()
    kwargs = {
        "centre": centre,
        **ELL,
        **MULTIPOLE,
        "effective_radius": 0.6,
        "sersic_index": 2.5,
    }

    def total(vector):
        profile = ag.lp.SersicMultipole(**kwargs_from(vector, kwargs))
        return jnp.sum(profile.image_2d_from(grid=grid, xp=jnp).array ** 2)

    with jax.enable_x64(True):
        gradient = np.asarray(
            jax.jit(jax.grad(total))(jnp.array(flat_parameters_from(kwargs)))
        )

    assert np.all(np.isfinite(gradient))
    assert np.all(gradient[:2] != 0.0)


@pytest.mark.parametrize("name", PROFILES)
def test__jax_hessian_of_image__centre_on_pixel_centre__is_not_a_finite_wrong_number(
    name,
):
    """
    The second derivative cannot be computed through the radius at the centre. It must be NaN there, because a finite
    value would miss the curvature of the central pixel without a sign of it. One pixel away from the centre it is
    right.
    """
    import jax
    import jax.numpy as jnp

    cls, kwargs = PROFILES[name]
    grid, centre = grid_with_pixel_on_centre()

    def total(vector):
        profile = cls(**{**kwargs, "centre": (vector[0], vector[1])})
        return jnp.sum(profile.image_2d_from(grid=grid, xp=jnp).array ** 2)

    with jax.enable_x64(True):
        # Compiled whole: outside `jax.jit`, JAX compiles each operation of a derivative on its own.
        hessian_from = jax.jit(jax.hessian(total))
        gradient_from = jax.jit(jax.grad(total))

        # A constant which hides the centre can still be differentiated by some orders of the two derivatives.
        for hessian in (
            hessian_from,
            jax.jit(jax.jacrev(jax.jacfwd(total))),
            jax.jit(jax.jacrev(jax.jacrev(total))),
            jax.jit(jax.jacfwd(jax.jacfwd(total))),
        ):
            assert np.all(np.isnan(np.diag(hessian(jnp.array(centre)))))

        off_centre = np.array(centre) + np.array([0.03, 0.02])
        hessian = np.asarray(hessian_from(jnp.array(off_centre)))

        finite_difference = np.array(
            [
                finite_difference_from(
                    lambda vector: float(gradient_from(jnp.array(vector))[i]),
                    off_centre,
                )
                for i in range(2)
            ]
        )

    assert hessian == pytest.approx(finite_difference, rel=1.0e-4, abs=1.0e-6)


@pytest.mark.parametrize("over_sample_size", [1, 3])
def test__jax_grad_of_operated_mapping_matrix__centre_on_pixel_centre__matches_finite_difference(
    over_sample_size, psf_3x3
):
    import jax
    import jax.numpy as jnp

    grid, centre = grid_with_pixel_on_centre()
    grid = ag.Grid2D.from_mask(grid.mask, over_sample_size=over_sample_size)
    blurring_grid = grid.blurring_grid_via_kernel_shape_from(
        kernel_shape_native=psf_3x3.kernel.shape_native
    )

    def total(vector, xp=jnp):
        geometry = {"centre": (vector[0], vector[1]), "ell_comps": (vector[2], vector[3])}

        func_list = ag.LightProfileLinearObjFuncList(
            grid=grid,
            blurring_grid=blurring_grid,
            psf=psf_3x3,
            light_profile_list=[
                ag.lp_linear.Gaussian(**geometry, sigma=0.1),
                ag.lp_linear.Gaussian(**geometry, sigma=0.3),
                ag.lp_linear.Sersic(**geometry, sersic_index=2.5),
            ],
            xp=xp,
        )
        return xp.sum(func_list.operated_mapping_matrix_override**2)

    parameters = np.array([*centre, 0.15, 0.05])

    with jax.enable_x64(True):
        gradient = np.asarray(jax.jit(jax.grad(total))(jnp.array(parameters)))

    assert np.all(np.isfinite(gradient))
    assert gradient == pytest.approx(
        finite_difference_from(lambda vector: total(vector, xp=np), parameters),
        rel=1.0e-4,
    )
