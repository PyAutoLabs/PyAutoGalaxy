import numpy as np
import pytest

import autofit as af
import autoarray as aa
import autogalaxy as ag

from autogalaxy.profiles.light.linear import LightProfileLinear
from autogalaxy.profiles.light.linear import abstract as linear_abstract
from autogalaxy.profiles.light.linear import (
    LightProfileLinearObjFuncList,
)


def test__params__two_light_profiles__equals_two(
    grid_2d_7x7, blurring_grid_2d_7x7, psf_3x3
):
    lp_0 = ag.lp_linear.Sersic(effective_radius=1.0)
    lp_1 = ag.lp_linear.Sersic(effective_radius=2.0)

    lp_linear_obj_func_list = LightProfileLinearObjFuncList(
        grid=grid_2d_7x7,
        blurring_grid=blurring_grid_2d_7x7,
        psf=psf_3x3,
        light_profile_list=[lp_0, lp_1],
    )

    assert lp_linear_obj_func_list.params == 2


def test__regularization__defaults_to_none(grid_2d_7x7, blurring_grid_2d_7x7, psf_3x3):
    lp_linear_obj_func_list = LightProfileLinearObjFuncList(
        grid=grid_2d_7x7,
        blurring_grid=blurring_grid_2d_7x7,
        psf=psf_3x3,
        light_profile_list=[ag.lp_linear.Sersic(effective_radius=1.0)],
    )

    assert lp_linear_obj_func_list.regularization is None


def test__mapping_matrix__columns_match_individual_profile_images(
    grid_2d_7x7, blurring_grid_2d_7x7, psf_3x3
):
    lp_0 = ag.lp_linear.Sersic(effective_radius=1.0)
    lp_1 = ag.lp_linear.Sersic(effective_radius=2.0)

    lp_linear_obj_func_list = LightProfileLinearObjFuncList(
        grid=grid_2d_7x7,
        blurring_grid=blurring_grid_2d_7x7,
        psf=psf_3x3,
        light_profile_list=[lp_0, lp_1],
    )

    lp_0_image = lp_0.image_2d_from(grid=grid_2d_7x7)
    lp_1_image = lp_1.image_2d_from(grid=grid_2d_7x7)

    assert lp_linear_obj_func_list.mapping_matrix[:, 0] == pytest.approx(
        lp_0_image.array, 1.0e-4
    )
    assert lp_linear_obj_func_list.mapping_matrix[:, 1] == pytest.approx(
        lp_1_image.array, 1.0e-4
    )


def test__operated_mapping_matrix__columns_match_individual_blurred_images(
    grid_2d_7x7, blurring_grid_2d_7x7, psf_3x3
):
    lp_0 = ag.lp_linear.Sersic(effective_radius=1.0)
    lp_1 = ag.lp_linear.Sersic(effective_radius=2.0)

    lp_linear_obj_func_list = LightProfileLinearObjFuncList(
        grid=grid_2d_7x7,
        blurring_grid=blurring_grid_2d_7x7,
        psf=psf_3x3,
        light_profile_list=[lp_0, lp_1],
    )

    lp_0_blurred_image = lp_0.blurred_image_2d_from(
        grid=grid_2d_7x7, blurring_grid=blurring_grid_2d_7x7, psf=psf_3x3
    )

    lp_1_blurred_image = lp_1.blurred_image_2d_from(
        grid=grid_2d_7x7, blurring_grid=blurring_grid_2d_7x7, psf=psf_3x3
    )

    assert lp_linear_obj_func_list.operated_mapping_matrix_override[
        :, 0
    ] == pytest.approx(lp_0_blurred_image.array, 1.0e-4)
    assert lp_linear_obj_func_list.operated_mapping_matrix_override[
        :, 1
    ] == pytest.approx(lp_1_blurred_image.array, 1.0e-4)


def test__operated_mapping_matrix_override__psf_none_returns_none(
    grid_2d_7x7, blurring_grid_2d_7x7
):
    lp_linear_obj_func_list = LightProfileLinearObjFuncList(
        grid=grid_2d_7x7,
        blurring_grid=blurring_grid_2d_7x7,
        psf=None,
        light_profile_list=[ag.lp_linear.Sersic(effective_radius=1.0)],
    )

    assert lp_linear_obj_func_list.operated_mapping_matrix_override is None

    lp_linear_obj_func_list_operated = LightProfileLinearObjFuncList(
        grid=grid_2d_7x7,
        blurring_grid=blurring_grid_2d_7x7,
        psf=None,
        light_profile_list=[ag.lp_linear_operated.Gaussian()],
    )

    assert lp_linear_obj_func_list_operated.operated_mapping_matrix_override is None


@pytest.mark.parametrize("operated_first", [True, False])
@pytest.mark.parametrize("use_jax", [True, False])
def test__operated_mapping_matrix_override__mixed_list__only_profiles_not_operated_are_convolved(
    operated_first, use_jax, grid_2d_7x7, blurring_grid_2d_7x7, psf_3x3
):
    """
    The list held by a `Basis` can mix the two types of profile. Whether a profile is convolved depends only on the
    profile itself, not on the first one of the list.
    """
    if use_jax:
        pytest.importorskip("jax")
        import jax.numpy as xp
    else:
        xp = np

    lp = ag.lp_linear.Gaussian(sigma=1.0)
    lp_operated = ag.lp_linear_operated.Gaussian(sigma=0.5)
    lp_1 = ag.lp_linear.Sersic(effective_radius=1.0)

    light_profile_list = (
        [lp_operated, lp, lp_1] if operated_first else [lp, lp_operated, lp_1]
    )

    lp_linear_obj_func_list = LightProfileLinearObjFuncList(
        grid=grid_2d_7x7,
        blurring_grid=blurring_grid_2d_7x7,
        psf=psf_3x3,
        light_profile_list=light_profile_list,
        xp=xp,
    )

    matrix = np.array(lp_linear_obj_func_list.operated_mapping_matrix_override)

    assert matrix.shape == (9, 3)

    for column, light_profile in enumerate(light_profile_list):
        if light_profile is lp_operated:
            image = light_profile.image_2d_from(grid=grid_2d_7x7)
        else:
            image = light_profile.blurred_image_2d_from(
                grid=grid_2d_7x7, blurring_grid=blurring_grid_2d_7x7, psf=psf_3x3
            )

        assert matrix[:, column] == pytest.approx(image.array, rel=1.0e-5)


def test__lp_instance_from__returns_non_linear_instance_with_correct_type_and_centre():
    lp_linear = ag.lp_linear.Sersic(centre=(1.0, 2.0))

    lp_non_linear = lp_linear.lp_instance_from(
        linear_light_profile_intensity_dict={lp_linear: 3.0}
    )

    assert not isinstance(lp_non_linear, LightProfileLinear)
    assert type(lp_non_linear) is ag.lp.Sersic
    assert lp_non_linear.centre == (1.0, 2.0)


def test__lp_instance_from__returns_instance_with_correct_intensity():
    lp_linear = ag.lp_linear.Sersic(centre=(1.0, 2.0))

    lp_non_linear = lp_linear.lp_instance_from(
        linear_light_profile_intensity_dict={lp_linear: 3.0}
    )

    assert lp_non_linear.intensity == 3.0


LINEAR_OPERATED_NAMES = [
    name
    for name, cls in vars(ag.lp_linear_operated).items()
    if isinstance(cls, type) and issubclass(cls, LightProfileLinear)
]


@pytest.mark.parametrize("name", LINEAR_OPERATED_NAMES)
def test__lp_instance_from__linear_operated_profile__returns_operated_profile(name):
    """
    A solved profile which stopped being a `LightProfileOperated` would be convolved with the PSF a second time.
    """
    lp_linear = getattr(ag.lp_linear_operated, name)(
        centre=(0.1, 0.2), ell_comps=(0.1, 0.05)
    )

    lp_solved = lp_linear.lp_instance_from(
        linear_light_profile_intensity_dict={lp_linear: 3.0}
    )

    assert type(lp_solved) is getattr(ag.lp_operated, name)
    assert not isinstance(lp_solved, LightProfileLinear)
    assert lp_solved.intensity == 3.0

    for parameter in lp_linear.parameters_dict_from(intensity=3.0):
        if parameter != "intensity":
            assert getattr(lp_solved, parameter) == getattr(lp_linear, parameter)


class ExponentialOperated(ag.lp_linear.Exponential, ag.lp_operated.LightProfileOperated):
    """
    An operated linear light profile of a user, which has no counterpart in `lp_operated`.
    """


@pytest.fixture(name="blurred_twice_messages")
def make_blurred_twice_messages(monkeypatch, caplog):
    """
    The logged messages that a solved light profile is convolved twice, which are otherwise logged once per process.
    """
    monkeypatch.setattr(linear_abstract, "_NO_OPERATED_COUNTERPART_WARNED", set())
    caplog.set_level("WARNING", logger=linear_abstract.__name__)

    return lambda: [
        record.getMessage()
        for record in caplog.records
        if "convolved with the PSF twice" in record.getMessage()
    ]


def test__standard_lp_parent__operated_profile_without_counterpart__standard_profile_and_warning(
    blurred_twice_messages,
):
    for _ in range(2):
        assert ExponentialOperated().standard_lp_parent is ag.lp.Exponential

    (message,) = blurred_twice_messages()

    assert "set `standard_lp_parent` on ExponentialOperated" in message


def test__standard_lp_parent__counterpart_has_same_name_but_is_another_profile__not_used(
    blurred_twice_messages,
):
    """
    `lp_operated.Gaussian` does not derive from this `Gaussian`, so it does not describe the same light.
    """
    standard = type("Gaussian", (ag.lp.Exponential,), {})
    linear = type("Gaussian", (standard, LightProfileLinear), {})
    linear_operated = type(
        "Gaussian", (linear, ag.lp_operated.LightProfileOperated), {}
    )

    assert linear_operated().standard_lp_parent is standard
    assert len(blurred_twice_messages()) == 1


def test__standard_lp_parent__operated_profile_which_defines_it__used_without_warning(
    blurred_twice_messages,
):
    """
    The remedy which the warning names.
    """

    class SolvedOperated(ag.lp.Exponential, ag.lp_operated.LightProfileOperated):
        pass

    class LinearOperated(ExponentialOperated):
        standard_lp_parent = SolvedOperated

    lp_linear = LinearOperated(effective_radius=0.8)

    lp_solved = lp_linear.lp_instance_from(
        linear_light_profile_intensity_dict={lp_linear: 3.0}
    )

    assert not blurred_twice_messages()
    assert type(lp_solved) is SolvedOperated
    assert lp_solved.intensity == 3.0
    assert lp_solved.effective_radius == 0.8


def test__standard_lp_parent__subclass_of_linear_operated_profile__returns_operated_profile():
    class CustomGaussian(ag.lp_linear_operated.Gaussian):
        pass

    assert CustomGaussian().standard_lp_parent is ag.lp_operated.Gaussian


def test__visualize__operated_profile_without_counterpart__does_not_stop_the_fit(
    masked_imaging_7x7, tmp_path, blurred_twice_messages
):
    """
    A search visualizes the solved galaxies while it runs, so an exception there would stop it.
    """
    analysis = ag.AnalysisImaging(dataset=masked_imaging_7x7, use_jax=False)
    instance = af.ModelInstance(
        {
            "galaxies": af.ModelInstance(
                {"galaxy": ag.Galaxy(redshift=0.5, light=ExponentialOperated())}
            )
        }
    )
    paths = af.DirectoryPaths(name="custom_operated", path_prefix=str(tmp_path))

    analysis.visualize(paths=paths, instance=instance, during_analysis=True)

    # It is logged although the fit switches off `warnings.warn`.
    assert len(blurred_twice_messages()) == 1


def test__point_source_lp_instance_from__returns_standard_point_source():
    lp_linear = ag.lp_linear.PointSource(centre=(1.0, 2.0))

    lp_non_linear = lp_linear.lp_instance_from(
        linear_light_profile_intensity_dict={lp_linear: 3.0}
    )

    assert type(lp_non_linear) is ag.lp.PointSource
    assert lp_non_linear.centre == (1.0, 2.0)
    assert lp_non_linear.intensity == 3.0


def test__point_source_operated_mapping_matrix__oversampled_psf_conserves_flux():
    mask = ag.Mask2D.all_false(shape_native=(11, 11), pixel_scales=1.0)

    over_sample_size = 2
    kernel = aa.Array2D.no_mask(
        values=np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0],
            ]
        ),
        pixel_scales=1.0 / over_sample_size,
    )
    psf = aa.Convolver(kernel=kernel, convolve_over_sample_size=over_sample_size)

    grid = ag.Grid2D.from_mask(mask=mask, over_sample_size=over_sample_size)
    blurring_mask = mask.derive_mask.blurring_from(
        kernel_shape_native=psf.kernel_shape_image_resolution,
        allow_padding=True,
    )
    blurring_grid = ag.Grid2D.from_mask(
        mask=blurring_mask, over_sample_size=over_sample_size
    )

    lp = ag.lp_linear.PointSource(centre=(0.3, 0.3))
    func_list = LightProfileLinearObjFuncList(
        grid=grid,
        blurring_grid=blurring_grid,
        psf=psf,
        light_profile_list=[lp],
        regularization=None,
    )

    operated_mapping_matrix = func_list.operated_mapping_matrix_override

    assert operated_mapping_matrix.shape == (mask.pixels_in_mask, 1)
    assert np.sum(operated_mapping_matrix[:, 0]) == pytest.approx(1.0)


def test__pytree_token_is_int_and_unique():
    lp_0 = ag.lp_linear.Sersic()
    lp_1 = ag.lp_linear.Sersic()

    assert isinstance(lp_0.pytree_token, int)
    assert isinstance(lp_1.pytree_token, int)
    assert lp_0.pytree_token != lp_1.pytree_token

    assert isinstance(hash(lp_0), int)
    assert hash(lp_0) == hash(lp_0)
    assert hash(lp_0) != hash(lp_1)


def test__getstate__omits_pytree_token():
    lp = ag.lp_linear.Sersic()
    state = lp.__getstate__()

    assert "pytree_token" not in state
    assert "effective_radius" in state


def test__setstate__assigns_fresh_pytree_token_when_missing():
    lp = ag.lp_linear.Sersic()
    state = lp.__getstate__()

    restored = ag.lp_linear.Sersic.__new__(ag.lp_linear.Sersic)
    restored.__setstate__(state)

    assert isinstance(restored.pytree_token, int)
    assert isinstance(hash(restored), int)


def test__pickle_roundtrip_preserves_int_hash():
    import pickle

    lp = ag.lp_linear.Sersic()
    restored = pickle.loads(pickle.dumps(lp))

    assert isinstance(hash(restored), int)
    assert isinstance(restored.pytree_token, int)
    assert restored.effective_radius == lp.effective_radius


def test__setstate__preserves_pytree_token_when_present():
    lp = ag.lp_linear.Sersic()
    state_with_token = dict(lp.__dict__)

    restored = ag.lp_linear.Sersic.__new__(ag.lp_linear.Sersic)
    restored.__setstate__(state_with_token)

    assert restored.pytree_token == lp.pytree_token


def test__operated_mapping_matrix_override__oversampled_psf__matches_direct_convolver():
    # With an oversampled PSF each linear light profile is evaluated on the
    # over-sampled coordinates and convolved at the fine resolution — the column
    # must equal calling the (phase-2a tested) oversampled Convolver directly.
    import numpy as np
    import autoarray as aa
    from autogalaxy.profiles.light.linear.abstract import (
        LightProfileLinearObjFuncList,
    )

    mask = aa.Mask2D.circular(shape_native=(11, 11), pixel_scales=1.0, radius=3.5)

    s = 2
    n = 9
    c = (np.arange(n) - (n - 1) / 2.0) * (1.0 / s)
    yy, xx = np.meshgrid(-c, c, indexing="ij")
    kernel = np.exp(-0.5 * (yy**2 + xx**2) / 0.8**2)
    kernel = aa.Array2D.no_mask(values=kernel / kernel.sum(), pixel_scales=1.0 / s)
    psf = aa.Convolver(kernel=kernel, convolve_over_sample_size=s)

    grid = aa.Grid2D.from_mask(mask=mask, over_sample_size=s)
    blurring_mask = mask.derive_mask.blurring_from(
        kernel_shape_native=psf.kernel_shape_image_resolution, allow_padding=True
    )
    blurring_grid = aa.Grid2D.from_mask(mask=blurring_mask, over_sample_size=s)

    lp_0 = ag.lp_linear.Sersic(
        centre=(0.3, -0.4), effective_radius=1.0, sersic_index=2.0
    )
    lp_1 = ag.lp_linear.Gaussian(centre=(-0.5, 0.2), sigma=0.7)

    func_list = LightProfileLinearObjFuncList(
        grid=grid,
        blurring_grid=blurring_grid,
        psf=psf,
        light_profile_list=[lp_0, lp_1],
        regularization=None,
    )

    override = np.array(func_list.operated_mapping_matrix_override)

    assert override.shape == (mask.pixels_in_mask, 2)

    for i, lp in enumerate([lp_0, lp_1]):
        image_sub = lp.image_2d_from(grid=grid.over_sampled)
        blurring_sub = lp.image_2d_from(grid=blurring_grid.over_sampled)
        direct = psf.convolved_image_from(
            image=image_sub, blurring_image=blurring_sub, mask=mask
        )
        assert override[:, i] == pytest.approx(np.array(direct), abs=1.0e-14)


def test__operated_mapping_matrix_override__batched_numpy_path__matches_per_profile_convolution():
    # The numpy fast path convolves every linear light profile in one batched call
    # instead of looping `psf.convolved_image_from` once per profile. Each column
    # must still equal the per-profile convolution exactly, including the flux
    # blurred in from outside the mask (a bright Gaussian sits at the mask edge)
    # and for a non-symmetric kernel.
    mask = aa.Mask2D.circular(shape_native=(25, 25), pixel_scales=0.1, radius=0.9)

    kernel_native = np.random.default_rng(7).random((5, 7)) + 0.05
    kernel = aa.Array2D.no_mask(
        values=kernel_native / kernel_native.sum(), pixel_scales=0.1
    )
    psf = aa.Convolver(kernel=kernel)

    assert psf.convolve_over_sample_size == 1

    grid = aa.Grid2D.from_mask(mask=mask)
    blurring_mask = mask.derive_mask.blurring_from(
        kernel_shape_native=psf.kernel_shape_image_resolution, allow_padding=True
    )
    blurring_grid = aa.Grid2D.from_mask(mask=blurring_mask)

    light_profile_list = [
        # Bright and narrow, sat on the mask edge so its flux is dominated by the
        # blurring region -- this is what breaks if the blurring mapping matrix is
        # scattered in the wrong order.
        ag.lp_linear.Gaussian(centre=(0.85, 0.0), sigma=0.05),
        ag.lp_linear.Gaussian(centre=(-0.8, 0.6), sigma=0.08),
        ag.lp_linear.Sersic(centre=(0.1, -0.2), effective_radius=0.4, sersic_index=3.0),
        ag.lp_linear.Gaussian(centre=(0.0, 0.0), sigma=0.3),
    ]

    func_list = LightProfileLinearObjFuncList(
        grid=grid,
        blurring_grid=blurring_grid,
        psf=psf,
        light_profile_list=light_profile_list,
        regularization=None,
    )

    override = np.array(func_list.operated_mapping_matrix_override)

    assert override.shape == (mask.pixels_in_mask, len(light_profile_list))

    for i, light_profile in enumerate(light_profile_list):
        image = light_profile.image_2d_from(grid=grid, xp=np)
        blurring_image = light_profile.image_2d_from(grid=blurring_grid, xp=np)

        direct = psf.convolved_image_from(
            image=image, blurring_image=blurring_image, xp=np
        )

        assert override[:, i] == pytest.approx(np.array(direct), abs=1.0e-13)


def test__operated_mapping_matrix_override__blurring_mask_ordering_matches_convolver_state():
    # The batched call scatters the blurring mapping matrix using the blurring mask
    # derived inside the `ConvolverState` (from the resized FFT-frame mask), whereas
    # the blurring grid is built upstream from the unresized mask. The two masks live
    # on different frames, so this asserts their slim orderings are the same
    # permutation of the same pixels (a pure translation of the native indices).
    mask = aa.Mask2D.circular(shape_native=(21, 21), pixel_scales=0.1, radius=0.7)

    kernel_native = np.random.default_rng(3).random((5, 7)) + 0.05
    kernel = aa.Array2D.no_mask(
        values=kernel_native / kernel_native.sum(), pixel_scales=0.1
    )
    psf = aa.Convolver(kernel=kernel)

    upstream_blurring_mask = mask.derive_mask.blurring_from(
        kernel_shape_native=psf.kernel_shape_image_resolution, allow_padding=True
    )
    state_blurring_mask = psf.state_from(mask=mask).blurring_mask

    y_up, x_up = (np.asarray(a) for a in upstream_blurring_mask.slim_to_native_tuple)
    y_st, x_st = (np.asarray(a) for a in state_blurring_mask.slim_to_native_tuple)

    assert y_up.shape == y_st.shape

    assert (y_st - (y_st[0] - y_up[0]) == y_up).all()
    assert (x_st - (x_st[0] - x_up[0]) == x_up).all()


def _shared_geometry_grids():
    """
    A masked `Grid2D` with a non-uniform over-sample size (so the binning takes the `bincount` branch) and its
    blurring grid, used by the shared-geometry tests below.
    """
    mask = aa.Mask2D.circular(shape_native=(25, 25), pixel_scales=0.1, radius=0.9)

    over_sample_size = aa.util.over_sample.over_sample_size_via_radial_bins_from(
        grid=aa.Grid2D.from_mask(mask=mask),
        sub_size_list=[4, 2, 1],
        radial_list=[0.3, 0.6],
        centre_list=[(0.0, 0.0)],
    )

    grid = aa.Grid2D.from_mask(mask=mask, over_sample_size=over_sample_size)

    assert not grid.over_sampler.sub_is_uniform

    kernel_native = np.random.default_rng(7).random((5, 7)) + 0.05
    kernel = aa.Array2D.no_mask(
        values=kernel_native / kernel_native.sum(), pixel_scales=0.1
    )
    psf = aa.Convolver(kernel=kernel)

    blurring_mask = mask.derive_mask.blurring_from(
        kernel_shape_native=psf.kernel_shape_image_resolution, allow_padding=True
    )
    blurring_grid = aa.Grid2D.from_mask(mask=blurring_mask)

    return grid, blurring_grid, psf


def _per_profile_image_slim_list(light_profile_list, grid):
    """
    The per-profile loop the shared-geometry fast path replaces: every profile evaluates the whole of
    `image_2d_from`, including its own reference-frame transform and eccentric-radius grid.
    """
    return [
        light_profile.image_2d_from(grid=grid, xp=np).slim.array
        for light_profile in light_profile_list
    ]


def test__mapping_matrix__shared_geometry_matches_per_profile_loop():
    # An MGE basis: every Gaussian shares a centre and ell_comps and differs only in sigma, so the
    # reference-frame transform and the eccentric-radius grid are computed once and reused. The images
    # must be bit-identical to evaluating every profile independently.
    grid, blurring_grid, psf = _shared_geometry_grids()

    light_profile_list = [
        ag.lp_linear.Gaussian(centre=(0.1, -0.2), ell_comps=(0.2, 0.3), sigma=sigma)
        for sigma in [0.05, 0.1, 0.2, 0.4, 0.8]
    ]

    func_list = LightProfileLinearObjFuncList(
        grid=grid,
        blurring_grid=blurring_grid,
        psf=psf,
        light_profile_list=light_profile_list,
        regularization=None,
    )

    assert func_list._shared_eccentric_radii_index_groups == [[0, 1, 2, 3, 4]]

    for grid_input in [grid, blurring_grid]:
        assert np.array_equal(
            np.stack(func_list._image_slim_list_from(grid=grid_input, xp=np), axis=1),
            np.stack(
                _per_profile_image_slim_list(light_profile_list, grid_input), axis=1
            ),
        )

    assert np.array_equal(
        np.array(func_list.mapping_matrix),
        np.stack(_per_profile_image_slim_list(light_profile_list, grid), axis=1),
    )

    # The override the imaging inversion actually consumes must equal the per-profile convolution.

    override = np.array(func_list.operated_mapping_matrix_override)

    for i, light_profile in enumerate(light_profile_list):
        direct = psf.convolved_image_from(
            image=light_profile.image_2d_from(grid=grid, xp=np),
            blurring_image=light_profile.image_2d_from(grid=blurring_grid, xp=np),
            xp=np,
        )

        assert override[:, i] == pytest.approx(np.array(direct), abs=1.0e-13)


def test__mapping_matrix__spherical_gaussians_share_radii_and_match_the_loop():
    # `GaussianSph` inherits `Gaussian.image_2d_from`, so it shares radii too -- via the spherical branch of
    # `transformed_to_reference_frame_grid_from`, which translates without rotating.
    grid, blurring_grid, psf = _shared_geometry_grids()

    light_profile_list = [
        ag.lp_linear.GaussianSph(centre=(0.1, -0.2), sigma=sigma)
        for sigma in [0.05, 0.2, 0.8]
    ]

    func_list = LightProfileLinearObjFuncList(
        grid=grid,
        blurring_grid=blurring_grid,
        psf=psf,
        light_profile_list=light_profile_list,
        regularization=None,
    )

    assert func_list._shared_eccentric_radii_index_groups == [[0, 1, 2]]

    assert np.array_equal(
        np.stack(func_list._image_slim_list_from(grid=grid, xp=np), axis=1),
        np.stack(_per_profile_image_slim_list(light_profile_list, grid), axis=1),
    )


def test__mapping_matrix__mixed_geometry_falls_back():
    # Any mismatch -- a different centre, a different ell_comps, or a different profile class -- must take the
    # per-profile loop, and match it exactly.
    grid, blurring_grid, psf = _shared_geometry_grids()

    shared = ag.lp_linear.Gaussian(centre=(0.1, -0.2), ell_comps=(0.2, 0.3), sigma=0.1)

    mismatch_list = [
        [
            shared,
            ag.lp_linear.Gaussian(centre=(0.3, -0.2), ell_comps=(0.2, 0.3), sigma=0.2),
        ],
        [
            shared,
            ag.lp_linear.Gaussian(centre=(0.1, -0.2), ell_comps=(0.1, 0.3), sigma=0.2),
        ],
        [
            shared,
            ag.lp_linear.GaussianSph(centre=(0.1, -0.2), sigma=0.2),
        ],
    ]

    for light_profile_list in mismatch_list:
        func_list = LightProfileLinearObjFuncList(
            grid=grid,
            blurring_grid=blurring_grid,
            psf=psf,
            light_profile_list=light_profile_list,
            regularization=None,
        )

        assert func_list._shared_eccentric_radii_index_groups == []

        assert np.array_equal(
            np.stack(func_list._image_slim_list_from(grid=grid, xp=np), axis=1),
            np.stack(_per_profile_image_slim_list(light_profile_list, grid), axis=1),
        )


def test__mapping_matrix__non_gaussian_and_single_profile_take_the_loop():
    # Classes whose `image_2d_from` is not the Gaussian one must take the loop even when they share a geometry:
    # `Sersic` reaches its eccentric radii from Cartesian coordinates when the grid is *not* pre-transformed,
    # and `GaussianMultipole` perturbs the radius, so neither can be handed a shared radius grid. A one-profile
    # list has nothing to share.
    grid, blurring_grid, psf = _shared_geometry_grids()

    def func_list_from(light_profile_list):
        return LightProfileLinearObjFuncList(
            grid=grid,
            blurring_grid=blurring_grid,
            psf=psf,
            light_profile_list=light_profile_list,
            regularization=None,
        )

    single = func_list_from([ag.lp_linear.Gaussian(sigma=0.1)])

    assert single._shared_eccentric_radii_index_groups == []

    loop_list = [
        [
            ag.lp_linear.Sersic(
                centre=(0.1, -0.2),
                ell_comps=(0.2, 0.3),
                effective_radius=effective_radius,
                sersic_index=2.0,
            )
            for effective_radius in [0.2, 0.5, 1.0]
        ],
        [
            ag.lp_linear.GaussianMultipole(
                centre=(0.1, -0.2),
                ell_comps=(0.2, 0.3),
                sigma=sigma,
                multipole_3_comps=(0.05, 0.02),
                multipole_4_comps=(0.03, 0.01),
            )
            for sigma in [0.1, 0.3]
        ],
    ]

    for light_profile_list in loop_list:
        func_list = func_list_from(light_profile_list)

        assert func_list._shared_eccentric_radii_index_groups == []

        assert np.array_equal(
            np.stack(func_list._image_slim_list_from(grid=grid, xp=np), axis=1),
            np.stack(_per_profile_image_slim_list(light_profile_list, grid), axis=1),
        )


def test__mapping_matrix__two_basis_mge_is_grouped_by_ell_comps():
    # The workspace's canonical MGE recipe stacks two sets of Gaussians which share a centre but carry their
    # own ell_comps, and lands both sets in one func list. They must be served as two shared-geometry groups
    # rather than falling back to 60 independent evaluations, and the Sersic mixed in with them must still take
    # the per-profile loop.
    grid, blurring_grid, psf = _shared_geometry_grids()

    light_profile_list = [
        ag.lp_linear.Gaussian(centre=(0.1, -0.2), ell_comps=(0.2, 0.3), sigma=0.05),
        ag.lp_linear.Gaussian(centre=(0.1, -0.2), ell_comps=(-0.1, 0.0), sigma=0.05),
        ag.lp_linear.Gaussian(centre=(0.1, -0.2), ell_comps=(0.2, 0.3), sigma=0.2),
        ag.lp_linear.Sersic(
            centre=(0.1, -0.2), ell_comps=(0.2, 0.3), effective_radius=0.5
        ),
        ag.lp_linear.Gaussian(centre=(0.1, -0.2), ell_comps=(-0.1, 0.0), sigma=0.2),
        ag.lp_linear.Gaussian(centre=(0.1, -0.2), ell_comps=(0.2, 0.3), sigma=0.8),
    ]

    func_list = LightProfileLinearObjFuncList(
        grid=grid,
        blurring_grid=blurring_grid,
        psf=psf,
        light_profile_list=light_profile_list,
        regularization=None,
    )

    assert func_list._shared_eccentric_radii_index_groups == [[0, 2, 5], [1, 4]]

    for grid_input in [grid, blurring_grid]:
        assert np.array_equal(
            np.stack(func_list._image_slim_list_from(grid=grid_input, xp=np), axis=1),
            np.stack(
                _per_profile_image_slim_list(light_profile_list, grid_input), axis=1
            ),
        )


def _parameter_from(value, parameter_type):
    if parameter_type == "jax":
        return pytest.importorskip("jax.numpy").asarray(value)

    return parameter_type(value)


@pytest.mark.parametrize(
    "parameter_type", [float, np.float64, np.float32, np.array, "jax"]
)
def test__mapping_matrix__numpy_path_groups_every_type_of_parameter(parameter_type):
    """
    Every profile holds its own objects, so the groups can only come from their values. An array of one value
    (e.g. a JAX array) cannot be hashed.
    """
    grid, blurring_grid, psf = _shared_geometry_grids()

    def func_list_from(parameter_type):
        return LightProfileLinearObjFuncList(
            grid=grid,
            blurring_grid=blurring_grid,
            psf=psf,
            light_profile_list=[
                ag.lp_linear.Gaussian(
                    centre=tuple(
                        _parameter_from(value, parameter_type) for value in (0.1, -0.2)
                    ),
                    ell_comps=tuple(
                        _parameter_from(value, parameter_type) for value in ell_comps
                    ),
                    sigma=sigma,
                )
                for ell_comps, sigma in [
                    ((0.2, 0.3), 0.1),
                    ((-0.1, 0.0), 0.1),
                    ((0.2, 0.3), 0.4),
                    ((-0.1, 0.0), 0.4),
                ]
            ],
        )

    func_list = func_list_from(parameter_type=parameter_type)
    func_list_float = func_list_from(parameter_type=float)

    assert func_list._shared_eccentric_radii_index_groups == [[0, 2], [1, 3]]

    # The precision of a 32 bit parameter.
    rel = 1.0e-5 if parameter_type is np.float32 else 1.0e-12

    for name in ("mapping_matrix", "operated_mapping_matrix_override"):
        assert np.array(getattr(func_list, name)) == pytest.approx(
            np.array(getattr(func_list_float, name)), rel=rel
        )


def test__fit__numpy_fit_of_a_basis_with_jax_parameters__same_as_with_floats(
    masked_imaging_7x7,
):
    """
    The case which was reported: a NumPy fit of a multi-Gaussian expansion whose parameters are JAX arrays.
    """
    jnp = pytest.importorskip("jax.numpy")

    def figure_of_merit_from(asarray):
        basis = ag.lp_basis.Basis(
            profile_list=[
                ag.lp_linear.Gaussian(
                    centre=(asarray(0.05), asarray(0.02)),
                    ell_comps=(asarray(0.1), asarray(0.05)),
                    sigma=asarray(sigma),
                )
                for sigma in (0.5, 1.0, 2.0)
            ]
        )

        return ag.FitImaging(
            dataset=masked_imaging_7x7,
            galaxies=[ag.Galaxy(redshift=0.5, bulge=basis)],
        ).figure_of_merit

    assert figure_of_merit_from(jnp.asarray) == pytest.approx(
        figure_of_merit_from(float), rel=1.0e-8
    )


def test__operated_mapping_matrix_override__jax_shared_geometry__value_and_gradient_match_the_loop(
    grid_2d_7x7, blurring_grid_2d_7x7, psf_3x3
):
    """
    Under JAX, Gaussians built from the same traced `centre` and `ell_comps` are grouped, which only changes
    how often the shared transform is differentiated: the matrix and its gradient match an ungrouped list.
    """
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    index_groups = {}

    def matrix_from(x, shared):
        # Indexing `x` for every profile gives each its own tracers, so an unshared list has no groups.
        light_profile_list = [
            ag.lp_linear.Gaussian(
                centre=(x[0], x[1]) if not shared else (y0, x0),
                ell_comps=(x[2], x[3]) if not shared else (e0, e1),
                sigma=sigma,
            )
            for y0, x0, e0, e1 in [(x[0], x[1], x[2], x[3])]
            for sigma in (0.5, 1.0, 2.0)
        ]

        func_list = ag.LightProfileLinearObjFuncList(
            grid=grid_2d_7x7,
            blurring_grid=blurring_grid_2d_7x7,
            psf=psf_3x3,
            light_profile_list=light_profile_list,
            regularization=None,
            xp=jnp,
        )
        index_groups[shared] = func_list._shared_eccentric_radii_index_groups

        return func_list.operated_mapping_matrix_override

    x = jnp.array([0.1, -0.2, 0.15, 0.05])
    weights = jnp.asarray(np.random.default_rng(1).normal(size=(9, 3)))

    results = {
        shared: (
            jax.jit(lambda x, shared=shared: matrix_from(x, shared))(x),
            jax.jit(
                jax.grad(
                    lambda x, shared=shared: jnp.sum(weights * matrix_from(x, shared))
                )
            )(x),
        )
        for shared in (True, False)
    }

    assert index_groups == {True: [[0, 1, 2]], False: []}

    for grouped, looped in zip(results[True], results[False]):
        assert np.any(np.asarray(looped) != 0.0)
        assert np.asarray(grouped) == pytest.approx(np.asarray(looped), rel=1.0e-10)


@pytest.mark.parametrize("sub_size_list", [[4, 2, 1], [4, 2, 2], [2, 2, 2], [8, 4, 1]])
def test__image_slim_list__jax_sub_pixel_layers__match_numpy(sub_size_list):
    """
    Under JAX the sub-pixels of a group are averaged a layer at a time and never stored, for sub sizes which are
    written out as a sum (2 or below) and which are not. The images and the gradient match the NumPy binning.
    """
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    mask = aa.Mask2D.circular(shape_native=(25, 25), pixel_scales=0.1, radius=0.9)

    grid = aa.Grid2D.from_mask(
        mask=mask,
        over_sample_size=aa.util.over_sample.over_sample_size_via_radial_bins_from(
            grid=aa.Grid2D.from_mask(mask=mask),
            sub_size_list=sub_size_list,
            radial_list=[0.3, 0.6],
            centre_list=[(0.05, 0.1)],
        ),
    )

    def images_from(x, xp):
        centre, ell_comps = (x[0], x[1]), (x[2], x[3])

        light_profile_list = [
            ag.lp_linear.Gaussian(centre=centre, ell_comps=ell_comps, sigma=sigma)
            for sigma in (0.03, 0.2, 1.0)
        ]

        func_list = LightProfileLinearObjFuncList(
            grid=grid,
            blurring_grid=None,
            psf=None,
            light_profile_list=light_profile_list,
            regularization=None,
            xp=xp,
        )
        assert func_list._shared_eccentric_radii_index_groups == [[0, 1, 2]]

        return xp.stack(func_list._image_slim_list_from(grid=grid, xp=xp), axis=1)

    x = np.array([0.1, -0.2, 0.15, 0.05])

    images = images_from(x=[float(value) for value in x], xp=np)

    assert np.asarray(
        jax.jit(lambda x: images_from(x, jnp))(jnp.asarray(x))
    ) == pytest.approx(images, rel=1.0e-12, abs=1.0e-15)

    weights = np.random.default_rng(1).normal(size=images.shape)

    gradient = np.asarray(
        jax.jit(jax.grad(lambda x: jnp.sum(weights * images_from(x, jnp))))(
            jnp.asarray(x)
        )
    )

    for i in range(4):
        step = 1.0e-5 * np.eye(4)[i]
        difference = np.sum(
            weights
            * (
                images_from([float(value) for value in x + step], np)
                - images_from([float(value) for value in x - step], np)
            )
        )
        assert gradient[i] == pytest.approx(difference / 2.0e-5, rel=1.0e-5)
