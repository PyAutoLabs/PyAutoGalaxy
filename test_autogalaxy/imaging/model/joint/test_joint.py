"""
Joint fits of several imaging datasets (`FitImagingJoint`, `AnalysisImagingJoint`).

The witnesses:

- one dataset: the joint analysis returns the figure of merit of `AnalysisImaging` (numpy and JAX);
- three exposures: the joint fit equals one inversion of the stacked mapping matrices of the same mappers, for a
  Delaunay and every rectangular mesh;
- two bands: the joint fit equals the sum of separate fits on the shared, once-relocated mesh;
- R5.1 / R5.2 violations, mismatched meshes, and a per-dataset `log_evidence` raise;
- the solve plan holds no arrays and a jitted likelihood does not retrace;
- the visualizer writes its figures.
"""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest

import autofit as af
import autoarray as aa
import autogalaxy as ag

from autoarray.fit import fit_util
from autoarray.inversion.inversion.imaging.mapping import InversionImagingMapping

PIXEL_SCALE = 0.2
SHAPE = (13, 13)

# The mapping formalism (no lazily built sparse operator), so children can be compared with a stacked mapping matrix,
# and border relocation on, so the mesh is relocated once against the reference border.
SETTINGS = aa.Settings(lazy_sparse_operator="off", use_border_relocator=True)

OFFSETS = [(0.0, 0.0), (0.03, -0.05), (-0.07, 0.02)]

SOURCE_PATH = "galaxies.source"

RECTANGULAR_FAMILY = [
    "RectangularUniform",
    "RectangularBilinearAdaptDensity",
    "RectangularBilinearAdaptImage",
    "RectangularRTUAdaptDensity",
    "RectangularRTUAdaptImage",
]


# ===================================================================
# Datasets and models
# ===================================================================


def _imaging(seed=0, sigma=0.15, radius=1.0, noise=0.1, size=0.4):
    """
    A small imaging dataset whose data, noise map, PSF and mask differ from one `seed` / input to the next.
    """
    rng = np.random.default_rng(seed)

    grid = aa.Grid2D.uniform(shape_native=SHAPE, pixel_scales=PIXEL_SCALE)
    y, x = np.asarray(grid.array).T

    image = 3.0 * np.exp(-0.5 * ((y - 0.1) ** 2 + (x + 0.1) ** 2) / size**2)
    noise_map = noise * rng.uniform(0.8, 1.2, size=image.size)

    dataset = aa.Imaging(
        data=aa.Array2D.no_mask(
            values=image + rng.normal(0.0, noise_map),
            shape_native=SHAPE,
            pixel_scales=PIXEL_SCALE,
        ),
        noise_map=aa.Array2D.no_mask(
            values=noise_map, shape_native=SHAPE, pixel_scales=PIXEL_SCALE
        ),
        psf=aa.Convolver.from_gaussian(
            shape_native=(3, 3), pixel_scales=PIXEL_SCALE, sigma=sigma, normalize=True
        ),
        over_sample_size_lp=1,
        over_sample_size_pixelization=1,
    )

    return dataset.apply_mask(
        mask=aa.Mask2D.circular(
            shape_native=SHAPE, pixel_scales=PIXEL_SCALE, radius=radius
        )
    )


def _dataset_list(**kwargs):
    return [
        _imaging(seed=0, sigma=0.15, radius=1.0, noise=0.1, **kwargs),
        _imaging(seed=1, sigma=0.2, radius=1.0, noise=0.15, **kwargs),
        _imaging(seed=2, sigma=0.25, radius=1.0, noise=0.12, **kwargs),
    ]


def _mesh_grid(dataset):
    return ag.image_mesh.Overlay(shape=(5, 5)).image_plane_mesh_grid_from(
        mask=dataset.mask
    )


def _adapt_images(dataset):
    return ag.AdaptImages(
        galaxy_name_image_plane_mesh_grid_dict={SOURCE_PATH: _mesh_grid(dataset)}
    )


def _base_model(kind="pixelized", mesh=None, regularization=ag.reg.Constant):
    """
    The model of one dataset: a linear light profile and, for `kind="pixelized"`, a Delaunay source.
    """
    galaxies = {}

    if kind in ("pixelized", "linear"):
        galaxies["lens"] = af.Model(
            ag.Galaxy, redshift=0.5, bulge=af.Model(ag.lp_linear.Sersic)
        )
    elif kind == "parametric":
        galaxies["lens"] = af.Model(
            ag.Galaxy, redshift=0.5, bulge=af.Model(ag.lp.Sersic)
        )

    if kind == "pixelized":
        galaxies["source"] = af.Model(
            ag.Galaxy,
            redshift=0.5,
            pixelization=af.Model(
                ag.Pixelization,
                mesh=mesh if mesh is not None else ag.mesh.Delaunay(pixels=21),
                regularization=regularization,
            ),
        )

    return af.Collection(
        galaxies=af.Collection(**galaxies), dataset_model=af.Model(aa.DatasetModel)
    )


def _joint_model(base, total, offsets=True):
    per_dataset = [base.copy() for _ in range(total)]

    if offsets:
        for index in range(1, total):
            per_dataset[index].dataset_model.grid_offset.grid_offset_0 = (
                af.UniformPrior(lower_limit=-0.1, upper_limit=0.1)
            )

    return af.Collection(datasets=af.Collection(*per_dataset))


def _galaxies(regularization_coefficient=1.0, with_light=True, mesh=None):
    pixelization = ag.Pixelization(
        mesh=mesh if mesh is not None else ag.mesh.Delaunay(pixels=21),
        regularization=ag.reg.Constant(coefficient=regularization_coefficient),
    )

    source = ag.Galaxy(redshift=0.5, pixelization=pixelization)

    if not with_light:
        return [source], source

    lens = ag.Galaxy(
        redshift=0.5,
        bulge=ag.lp_linear.Sersic(centre=(0.1, -0.1), effective_radius=0.5),
    )

    return [lens, source], source


def _fit_joint(dataset_list, galaxies, source, solve_plan=None, **kwargs):
    adapt_images = ag.AdaptImages(
        galaxy_image_dict={source: dataset_list[0].data},
        galaxy_image_plane_mesh_grid_dict={source: _mesh_grid(dataset_list[0])},
    )

    return ag.FitImagingJoint(
        dataset_list=dataset_list,
        galaxies_list=[galaxies] * len(dataset_list),
        dataset_model_list=[aa.DatasetModel(grid_offset=offset) for offset in OFFSETS][
            : len(dataset_list)
        ],
        adapt_images_list=[adapt_images] + [None] * (len(dataset_list) - 1),
        solve_plan=solve_plan,
        settings=SETTINGS,
        **kwargs,
    )


def _rel(value, expected):
    value, expected = np.asarray(value), np.asarray(expected)
    return float(np.max(np.abs(value - expected)) / np.max(np.abs(expected)))


# ===================================================================
# 1. One dataset equals `AnalysisImaging`
# ===================================================================


@pytest.mark.parametrize("kind", ["pixelized", "linear", "parametric"])
def test__one_dataset__equals_analysis_imaging(kind):
    dataset = _imaging()
    adapt_images = _adapt_images(dataset) if kind == "pixelized" else None

    base = _base_model(kind=kind)
    model = _joint_model(base, total=1)

    single = ag.AnalysisImaging(
        dataset=dataset, adapt_images=adapt_images, settings=SETTINGS, use_jax=False
    )
    joint = ag.AnalysisImagingJoint(
        dataset_list=[dataset],
        adapt_images_list=[adapt_images],
        settings=SETTINGS,
        use_jax=False,
    )
    joint.modify_before_fit(paths=None, model=model)

    instance = model.instance_from_prior_medians()

    expected = single.log_likelihood_function(instance=instance.datasets[0])
    value = joint.log_likelihood_function(instance=instance)

    assert _rel(value, expected) <= 1.0e-10


@pytest.mark.usefixtures("fast_jax_compiles")
def test__one_dataset__jax__equals_analysis_imaging():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    dataset = _imaging()
    adapt_images = _adapt_images(dataset)

    # `Constant` builds Delaunay neighbours with scipy, which JAX cannot trace; the split scheme can.
    base = _base_model(regularization=ag.reg.ConstantSplit)
    model = _joint_model(base, total=1)
    single_model = model.datasets[0]

    single = ag.AnalysisImaging(
        dataset=dataset, adapt_images=adapt_images, settings=SETTINGS, use_jax=True
    )
    joint = ag.AnalysisImagingJoint(
        dataset_list=[dataset],
        adapt_images_list=[adapt_images],
        settings=SETTINGS,
        use_jax=True,
    )
    joint.modify_before_fit(paths=None, model=model)

    vector = jnp.asarray(model.physical_values_from_prior_medians)

    # In one program XLA compiles what the two likelihoods share only once.
    expected, value = jax.jit(
        lambda v: (
            single.log_likelihood_function(
                single_model.instance_from_vector(vector=v, xp=jnp)
            ),
            joint.log_likelihood_function(model.instance_from_vector(vector=v, xp=jnp)),
        )
    )(vector)

    assert _rel(value, expected) <= 1.0e-8


# ===================================================================
# 2. Three exposures equal the stacked mapping matrix
# ===================================================================


class _Stacked(InversionImagingMapping):
    """
    One mapping inversion of the data of many: their operated mapping matrices stacked row-wise.
    """

    def __init__(self, inversion_list, settings):
        def stacked(name):
            values = np.concatenate(
                [np.asarray(getattr(inv, name).array) for inv in inversion_list]
            )
            return aa.Array2D.no_mask(
                values=values, shape_native=(len(values), 1), pixel_scales=1.0
            )

        super().__init__(
            dataset=aa.DatasetInterface(
                data=stacked("data"), noise_map=stacked("noise_map")
            ),
            linear_obj_list=inversion_list[0].linear_obj_list,
            settings=settings,
        )

        self._operated_mapping_matrix_list = [
            np.vstack(matrices)
            for matrices in zip(
                *[inv.operated_mapping_matrix_list for inv in inversion_list]
            )
        ]

    @property
    def operated_mapping_matrix_list(self):
        return self._operated_mapping_matrix_list


@pytest.mark.parametrize("name", ["Delaunay", *RECTANGULAR_FAMILY])
def test__three_exposures__equal_stacked_mapping_matrix(name):
    dataset_list = _dataset_list()

    mesh = None if name == "Delaunay" else getattr(ag.mesh, name)(shape=(5, 5))
    galaxies, source = _galaxies(mesh=mesh)

    fit = _fit_joint(dataset_list, galaxies, source)

    assert [route.name for route in fit.solve_plan.route_list] == ["summed"]

    inversion_list = fit.inversion.inversion_list

    for inversion in inversion_list:
        assert type(inversion) is InversionImagingMapping

    # Every dataset maps onto the one relocated mesh.
    mesh_list = [
        inversion.cls_list_from(cls=aa.Mapper)[0].source_plane_mesh_grid
        for inversion in inversion_list
    ]
    assert all(mesh is mesh_list[0] for mesh in mesh_list)

    # It is the mesh of a fit to the reference dataset alone.
    single = ag.FitImaging(
        dataset=dataset_list[0],
        galaxies=galaxies,
        adapt_images=fit.adapt_images_list[0],
        settings=SETTINGS,
    )
    assert np.array_equal(
        mesh_list[0].array,
        single.inversion.cls_list_from(cls=aa.Mapper)[0].source_plane_mesh_grid.array,
    )

    stacked = _Stacked(inversion_list=inversion_list, settings=SETTINGS)

    model = stacked.operated_mapping_matrix @ stacked.reconstruction
    chi_squared = np.sum(
        ((np.asarray(stacked.data.array) - model) / np.asarray(stacked.noise_map.array))
        ** 2
    )
    noise_normalization = np.sum(
        np.log(2.0 * np.pi * np.asarray(stacked.noise_map.array) ** 2)
    )

    expected = fit_util.log_evidence_from(
        chi_squared=chi_squared,
        regularization_term=stacked.regularization_term,
        log_curvature_regularization_term=stacked.log_det_curvature_reg_matrix_term,
        log_regularization_term=stacked.log_det_regularization_matrix_term,
        noise_normalization=noise_normalization,
    )

    assert _rel(fit.inversion.reconstruction, stacked.reconstruction) <= 1.0e-10
    assert _rel(fit.log_evidence, expected) <= 1.0e-10
    assert fit.figure_of_merit == fit.log_evidence

    # Each dataset's fit uses the joint solution.
    for single_fit, view in zip(fit.fit_list, fit.inversion.inversion_view_list):
        assert single_fit.inversion is view

    assert fit.chi_squared == pytest.approx(chi_squared, rel=1.0e-10)

    assert set(fit.source_reconstruction_dict) == {0}
    assert fit.source_reconstruction_dict[0].shape == (
        (21,) if name == "Delaunay" else (25,)
    )


@pytest.mark.parametrize("name", RECTANGULAR_FAMILY)
def test__three_exposures__rectangular__sparse_operator_equals_mapping(name):
    pytest.importorskip("numba")

    dataset_list = _dataset_list()
    galaxies, source = _galaxies(mesh=getattr(ag.mesh, name)(shape=(5, 5)))

    mapping = _fit_joint(dataset_list, galaxies, source)
    sparse = _fit_joint(
        [dataset.apply_sparse_operator_cpu() for dataset in dataset_list],
        galaxies,
        source,
    )

    for inversion in mapping.inversion.inversion_list:
        assert type(inversion) is InversionImagingMapping

    for inversion in sparse.inversion.inversion_list:
        assert type(inversion) is not InversionImagingMapping

    assert _rel(sparse.log_evidence, mapping.log_evidence) <= 1.0e-8


def test__three_exposures__keys_follow_each_inversion():
    """
    The keys of the plan built from the model follow the order of every dataset's `linear_obj_list`, for galaxies
    with linear light profiles, a `Basis` and a pixelization.
    """
    dataset_list = _dataset_list()

    lens = af.Model(
        ag.Galaxy,
        redshift=0.5,
        bulge=af.Model(ag.lp_linear.Sersic),
        disk=af.Model(ag.lp_linear.Exponential),
    )
    satellite = af.Model(
        ag.Galaxy,
        redshift=0.5,
        bulge=af.Model(
            ag.lp_basis.Basis,
            profile_list=[
                ag.lp_linear.Gaussian(sigma=0.3),
                ag.lp_linear.Gaussian(sigma=0.6),
            ],
        ),
    )
    source = af.Model(
        ag.Galaxy,
        redshift=0.5,
        pixelization=af.Model(
            ag.Pixelization,
            mesh=ag.mesh.Delaunay(pixels=21),
            regularization=ag.reg.Constant,
        ),
    )

    base = af.Collection(
        galaxies=af.Collection(lens=lens, source=source, satellite=satellite),
        dataset_model=af.Model(aa.DatasetModel),
    )
    model = _joint_model(base, total=3)

    adapt_images = _adapt_images(dataset_list[0])

    analysis = ag.AnalysisImagingJoint(
        dataset_list=dataset_list,
        adapt_images_list=[adapt_images, None, None],
        settings=SETTINGS,
        use_jax=False,
    )
    analysis.modify_before_fit(paths=None, model=model)

    instance = model.instance_from_prior_medians()
    fit = analysis.fit_from(instance=instance)

    for key_list, single_fit, dataset_instance in zip(
        analysis.solve_plan.key_list_list, fit.fit_list, instance.datasets
    ):
        path_by_id = {
            id(galaxy): tuple(path)
            for path, galaxy in dataset_instance.path_instance_tuples_for_class(
                ag.Galaxy
            )
        }

        view = single_fit.inversion

        assert len(key_list) == len(view.linear_obj_list) == 4

        for key, linear_obj in zip(key_list, view.linear_obj_list):
            galaxy = view.linear_obj_galaxy_dict[linear_obj]

            assert key[1] == path_by_id[id(galaxy)]
            assert isinstance(linear_obj, aa.Mapper) == (
                key[1] == ("galaxies", "source")
            )

        assert [key[1:] for key in key_list] == [
            (("galaxies", "lens"), 0),
            (("galaxies", "lens"), 1),
            (("galaxies", "satellite"), 0),
            (("galaxies", "source"), 0),
        ]

    assert np.isfinite(fit.figure_of_merit)


# ===================================================================
# 3. Two bands equal separate fits on the shared mesh
# ===================================================================


def test__two_bands__equal_sum_of_separate_fits_on_shared_mesh():
    dataset_list = _dataset_list()

    galaxies_a, source_a = _galaxies(regularization_coefficient=1.0)
    galaxies_b, source_b = _galaxies(regularization_coefficient=3.0)

    galaxies_list = [galaxies_a, galaxies_a, galaxies_b]
    dataset_model_list = [aa.DatasetModel(grid_offset=offset) for offset in OFFSETS]
    adapt_images_list = [
        ag.AdaptImages(
            galaxy_image_plane_mesh_grid_dict={source_a: _mesh_grid(dataset_list[0])}
        ),
        None,
        None,
    ]

    solve_plan = (
        ag.imaging.model.joint.model_check.joint_solve_plan_via_key_list_list_from(
            key_list_list=[
                [("a", 0, 0), ("a", 1, 0)],
                [("a", 0, 0), ("a", 1, 0)],
                [("b", 0, 0), ("b", 1, 0)],
            ],
            band_list=["a", "a", "b"],
        )
    )

    fit = ag.FitImagingJoint(
        dataset_list=dataset_list,
        galaxies_list=galaxies_list,
        dataset_model_list=dataset_model_list,
        adapt_images_list=adapt_images_list,
        solve_plan=solve_plan,
        settings=SETTINGS,
    )

    assert [route.name for route in solve_plan.route_list] == [
        "independent",
        "independent",
    ]

    preloads = fit.reference_preloads

    band_a = ag.FitImagingJoint(
        dataset_list=dataset_list[:2],
        galaxies_list=galaxies_list[:2],
        dataset_model_list=dataset_model_list[:2],
        adapt_images_list=adapt_images_list[:2],
        settings=SETTINGS,
        preloads=preloads,
    )
    band_b = ag.FitImaging(
        dataset=dataset_list[2],
        galaxies=galaxies_b,
        dataset_model=dataset_model_list[2],
        settings=SETTINGS,
        preloads=preloads,
    )

    assert band_a.reference_preloads is preloads

    expected = band_a.log_evidence + band_b.log_evidence

    assert _rel(fit.log_evidence, expected) <= 1.0e-10
    assert set(fit.source_reconstruction_dict) == {"a", "b"}


# ===================================================================
# 4. Errors
# ===================================================================


def test__r5_1__free_reference_offset_raises():
    base = _base_model()
    model = _joint_model(base, total=2, offsets=False)
    model.datasets[0].dataset_model.grid_offset.grid_offset_1 = af.UniformPrior(
        lower_limit=-0.1, upper_limit=0.1
    )

    with pytest.raises(ag.exc.AnalysisException) as error:
        ag.imaging.model.joint.joint_model_check(model=model)

    assert "datasets.0.dataset_model.grid_offset.grid_offset_1" in str(error.value)
    assert "R5.1" in str(error.value)

    # A free offset of another dataset is allowed.
    ag.imaging.model.joint.joint_model_check(model=_joint_model(_base_model(), total=2))


def test__r5_1__fixed_reference_transform_not_identity_raises():
    model = _joint_model(_base_model(), total=2, offsets=False)
    model.datasets[0].dataset_model.grid_offset = (0.05, 0.0)

    with pytest.raises(ag.exc.AnalysisException) as error:
        ag.imaging.model.joint.joint_model_check(model=model)

    assert "identity" in str(error.value)
    assert "R5.1" in str(error.value)


def test__r5_2__unshared_prior_within_a_band_raises():
    base = _base_model()
    model = _joint_model(base, total=3)
    model.datasets[2].galaxies.source.pixelization.regularization.coefficient = (
        af.LogUniformPrior(lower_limit=1.0e-3, upper_limit=1.0e3)
    )

    with pytest.raises(ag.exc.AnalysisException) as error:
        ag.imaging.model.joint.joint_model_check(model=model)

    message = str(error.value)

    assert "galaxies.source.pixelization.regularization.coefficient" in message
    assert "datasets 0 (band 0) and 2" in message
    assert "R5.2" in message

    # Different bands may have different regularization and light priors.
    ag.imaging.model.joint.joint_model_check(model=model, band_list=[0, 0, 1])


def test__r5_2__fixed_values_which_differ_within_a_band_raise():
    """
    Only priors were compared, so a fixed regularization or light profile parameter could differ within a band. The
    regularization of every dataset but the band's reference was then ignored.
    """
    check = ag.imaging.model.joint.joint_model_check
    path = "galaxies.source.pixelization.regularization.coefficient"

    model = _joint_model(
        _base_model(regularization=af.Model(ag.reg.Constant, coefficient=1.0)), total=3
    )
    check(model=model)

    model.datasets[2].galaxies.source.pixelization.regularization.coefficient = 100.0

    with pytest.raises(ag.exc.AnalysisException) as error:
        check(model=model)

    message = str(error.value)

    assert f"datasets.0.{path} is 1.0 and datasets.2.{path} is 100.0" in message
    assert "datasets 0 (band 0) and 2" in message
    assert "R5.2" in message

    # Different bands may have different regularization.
    check(model=model, band_list=[0, 0, 1])

    # A regularization of another class with the same coefficient is a different regularization.
    model.datasets[2].galaxies.source.pixelization.regularization = af.Model(
        ag.reg.ConstantSplit, coefficient=1.0
    )

    with pytest.raises(ag.exc.AnalysisException, match="ConstantSplit"):
        check(model=model)

    base = _base_model()
    base.galaxies.lens.bulge.sersic_index = 2.0
    model = _joint_model(base, total=2)
    check(model=model)

    model.datasets[1].galaxies.lens.bulge.sersic_index = 3.0

    with pytest.raises(ag.exc.AnalysisException, match="bulge.sersic_index is 2.0"):
        check(model=model)

    check(model=model, band_list=["g", "r"])


def test__r5_2__fixed_mesh_which_differs_between_bands_raises():
    model = _joint_model(_base_model(), total=2)
    model.datasets[1].galaxies.source.pixelization.mesh = ag.mesh.Delaunay(pixels=30)

    with pytest.raises(ag.exc.AnalysisException) as error:
        ag.imaging.model.joint.joint_model_check(model=model, band_list=["g", "r"])

    path = "galaxies.source.pixelization.mesh.pixels"

    assert f"datasets.0.{path} is 21 and datasets.1.{path} is 30" in str(error.value)


def test__r5_2__basis_and_fixed_galaxy_of_one_dataset_pass():
    """
    Copies of one model pass whatever it holds, and so does a fixed galaxy only one dataset has.
    """
    base = _base_model()
    base.galaxies.lens.disk = af.Model(
        ag.lp_basis.Basis,
        profile_list=[af.Model(ag.lp_linear.Gaussian) for _ in range(3)],
    )
    base.galaxies.lens.mass = ag.mp.NFWMCRLudlowSph
    model = _joint_model(base, total=3)
    model.datasets[1].galaxies.star = ag.Galaxy(redshift=0.0, light=ag.lp.Gaussian())

    ag.imaging.model.joint.joint_model_check(model=model)


def test__r5_2__fixed_standard_profiles_may_differ_within_a_band():
    """
    Each dataset evaluates its own standard (not linear) profiles, so fixed ones may differ, e.g. a different
    neighbour in each exposure's footprint, which have the same path because both are the first `extra_galaxies`.
    """
    model = _joint_model(_base_model(), total=2)

    for dataset_model, centre, intensity in zip(
        model.datasets, [(1.0, 1.0), (-1.0, 1.0)], [1.0, 2.0]
    ):
        dataset_model.extra_galaxies = af.Collection(
            ag.Galaxy(
                redshift=0.5, light=ag.lp.Sersic(centre=centre, intensity=intensity)
            )
        )

    ag.imaging.model.joint.joint_model_check(model=model)

    # Linear profiles share one intensity in a band, so they must be the same profile.
    for dataset_model, centre in zip(model.datasets, [(1.0, 1.0), (-1.0, 1.0)]):
        dataset_model.extra_galaxies = af.Collection(
            ag.Galaxy(redshift=0.5, light=ag.lp_linear.Sersic(centre=centre))
        )

    with pytest.raises(ag.exc.AnalysisException, match="extra_galaxies.0.light.centre"):
        ag.imaging.model.joint.joint_model_check(model=model)


def test__r5_2__unshared_light_prior_raises_naming_the_path():
    base = _base_model()
    model = _joint_model(base, total=2)
    model.datasets[1].galaxies.lens.bulge.sersic_index = af.UniformPrior(
        lower_limit=1.0, upper_limit=4.0
    )

    with pytest.raises(ag.exc.AnalysisException) as error:
        analysis = ag.AnalysisImagingJoint(
            dataset_list=_dataset_list()[:2], settings=SETTINGS, use_jax=False
        )
        analysis.modify_before_fit(paths=None, model=model)

    assert "galaxies.lens.bulge.sersic_index" in str(error.value)


def test__mismatched_meshes_raise():
    """
    Two datasets which build their own (separately relocated) mesh cannot be combined.
    """
    dataset_list = _dataset_list()[:2]
    galaxies, source = _galaxies()

    # Each dataset builds and relocates its own mesh, as separate `FitImaging` objects do.
    inversion_list = [
        ag.FitImaging(
            dataset=dataset,
            galaxies=galaxies,
            adapt_images=ag.AdaptImages(
                galaxy_image_plane_mesh_grid_dict={source: _mesh_grid(dataset)}
            ),
            dataset_model=aa.DatasetModel(grid_offset=offset),
            settings=SETTINGS,
        ).inversion
        for dataset, offset in zip(dataset_list, OFFSETS)
    ]

    fit = _fit_joint(dataset_list, galaxies, source)

    with pytest.raises(aa.exc.InversionException) as error:
        aa.JointInversion(inversion_list=inversion_list, plan=fit.solve_plan)

    assert "same source-plane mesh" in str(error.value)


def test__per_dataset_log_evidence_raises_pointing_to_the_joint_fit():
    dataset_list = _dataset_list()
    galaxies, source = _galaxies()

    fit = _fit_joint(dataset_list, galaxies, source)

    with pytest.raises(aa.exc.InversionException) as error:
        fit.fit_list[1].log_evidence

    assert "FitImagingJoint.log_evidence" in str(error.value)

    # The quantities a single dataset does have use the joint solution.
    assert np.isfinite(fit.fit_list[1].chi_squared)


def test__mask_beyond_reference_warns():
    dataset_list = [_imaging(radius=0.6), _imaging(seed=1, radius=1.2)]
    galaxies, source = _galaxies()

    with pytest.warns(UserWarning, match="beyond the mask of the reference"):
        _fit_joint(dataset_list, galaxies, source)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        _fit_joint(
            [_imaging(radius=1.0), _imaging(seed=1, radius=1.0)], galaxies, source
        )


# ===================================================================
# 5. Static plan and JAX tracing
# ===================================================================


def _assert_no_arrays(value, seen=None):
    seen = seen if seen is not None else set()

    if id(value) in seen:
        return
    seen.add(id(value))

    from autoarray.abstract_ndarray import AbstractNDArray

    assert not isinstance(value, (np.ndarray, AbstractNDArray))
    assert "jax" not in type(value).__module__

    if isinstance(value, dict):
        for key, item in value.items():
            _assert_no_arrays(key, seen)
            _assert_no_arrays(item, seen)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            _assert_no_arrays(item, seen)
    elif hasattr(value, "__dict__"):
        for item in vars(value).values():
            _assert_no_arrays(item, seen)


def test__modify_before_fit__sets_a_plan_with_no_arrays():
    model = _joint_model(_base_model(), total=3)

    analysis = ag.AnalysisImagingJoint(
        dataset_list=_dataset_list(),
        band_list=["r", "r", "r"],
        adapt_images_list=[_adapt_images(_imaging()), None, None],
        settings=SETTINGS,
        use_jax=False,
    )

    assert analysis.solve_plan is None

    analysis.modify_before_fit(paths=None, model=model)

    plan = analysis.solve_plan

    assert isinstance(plan, aa.JointSolvePlan)
    assert (
        plan.key_list_list
        == ((("r", ("galaxies", "lens"), 0), ("r", ("galaxies", "source"), 0)),) * 3
    )
    _assert_no_arrays(plan)


@pytest.mark.usefixtures("fast_jax_compiles")
def test__jax__likelihood_does_not_retrace_as_parameters_vary():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    model = _joint_model(_base_model(regularization=ag.reg.ConstantSplit), total=3)

    analysis = ag.AnalysisImagingJoint(
        dataset_list=_dataset_list(),
        adapt_images_list=[_adapt_images(_imaging()), None, None],
        settings=SETTINGS,
        use_jax=True,
    )
    analysis.modify_before_fit(paths=None, model=model)

    traces = []

    def log_likelihood(vector):
        traces.append(1)
        return analysis.log_likelihood_function(
            model.instance_from_vector(vector=vector, xp=jnp)
        )

    jitted = jax.jit(log_likelihood)

    vector = np.asarray(model.physical_values_from_prior_medians)

    value_0 = jitted(jnp.asarray(vector))
    value_1 = jitted(jnp.asarray(vector * 1.01))

    assert len(traces) == 1
    assert np.isfinite(value_0) and np.isfinite(value_1)
    assert value_0 != value_1


# ===================================================================
# Colour regularization between bands
# ===================================================================

BANDS = ["g", "r", "g"]


def _colour_model(colour=None, regularization=None):
    """
    Three datasets in two bands, whose sources are coupled by `colour`.
    """
    model = _joint_model(
        _base_model(regularization=regularization or ag.reg.ConstantZeroth(1.0, 0.5)),
        total=3,
    )

    if colour is not None:
        model.cross_regularization = af.Collection(source=colour)

    return model


def _colour_analysis(model, **kwargs):
    analysis = ag.AnalysisImagingJoint(
        dataset_list=_dataset_list(),
        band_list=BANDS,
        adapt_images_list=[
            kwargs.pop("adapt_images", None) or _adapt_images(_imaging()),
            None,
            None,
        ],
        settings=kwargs.pop("settings", SETTINGS),
        use_jax=kwargs.pop("use_jax", False),
        **kwargs,
    )
    analysis.modify_before_fit(paths=None, model=model)

    return analysis


def _colour_fit(colour=None, **kwargs):
    model = _colour_model(colour, regularization=kwargs.pop("regularization", None))

    return _colour_analysis(model, **kwargs).fit_from(
        model.instance_from_prior_medians()
    )


def test__colour__zero_coefficient_equals_independent_bands():
    coupled = _colour_fit(ag.reg.ColourDifference(0.0, [1.0, 1.5]))
    independent = _colour_fit()

    assert [route.name for route in coupled.solve_plan.route_list] == ["coupled_dense"]
    assert [route.name for route in independent.solve_plan.route_list] == [
        "independent",
        "independent",
    ]
    assert _rel(coupled.log_evidence, independent.log_evidence) <= 1.0e-8

    # The coupling changes the fit, so the comparison above can fail.
    changed = _colour_fit(ag.reg.ColourDifference(10.0, [1.0, 1.5]))

    assert _rel(changed.log_evidence, independent.log_evidence) > 1.0e-4


def test__colour__large_coefficient_gives_sources_in_the_ratio_of_the_flux_scales():
    fit = _colour_fit(ag.reg.ColourDifference(1.0e10, [1.0, 1.5]))

    source_dict = fit.source_reconstruction_dict

    assert list(source_dict) == ["g", "r"]
    assert np.max(source_dict["g"]) > 1.0
    assert _rel(source_dict["r"], 1.5 * source_dict["g"]) <= 1.0e-6


def _free_colour_model():
    return af.Model(
        ag.reg.ColourDifference,
        flux_scale_list=[1.0, af.UniformPrior(lower_limit=0.5, upper_limit=2.0)],
    )


def test__colour__coefficient_and_flux_scale_are_free_parameters():
    fixed = _colour_model(ag.reg.ColourDifference())
    model = _colour_model(_free_colour_model())

    assert model.prior_count == fixed.prior_count + 2

    instance = model.instance_from_prior_medians()

    assert instance.cross_regularization.source.coefficient == pytest.approx(1.0)
    assert list(instance.cross_regularization.source.flux_scale_list) == [1.0, 1.25]


@pytest.mark.parametrize("name", ["source", "colour"])
def test__colour__one_pixelized_galaxy_needs_no_name(name):
    model = _colour_model()
    model.cross_regularization = af.Collection(**{name: ag.reg.ColourDifference()})

    (coupling,) = _colour_analysis(model).solve_plan.coupling_list

    assert [key[0] for key in coupling.key_list] == ["g", "r"]
    assert [key[1][-1] for key in coupling.key_list] == ["source", "source"]


def test__colour__raises():
    def analysis_from(cross_regularization, **kwargs):
        model = _joint_model(_base_model(kwargs.pop("kind", "pixelized")), total=3)
        model.cross_regularization = cross_regularization

        analysis = ag.AnalysisImagingJoint(
            dataset_list=_dataset_list(),
            band_list=kwargs.pop("band_list", BANDS),
            adapt_images_list=[_adapt_images(_imaging()), None, None],
            settings=SETTINGS,
            use_jax=False,
        )
        analysis.modify_before_fit(paths=None, model=model)

    colour = ag.reg.ColourDifference()

    with pytest.raises(ag.exc.AnalysisException, match="all in one band"):
        analysis_from(af.Collection(source=colour), band_list=None)

    with pytest.raises(ag.exc.AnalysisException, match="3 flux scales"):
        analysis_from(af.Collection(source=ag.reg.ColourDifference(1.0, [1.0] * 3)))

    with pytest.raises(ag.exc.AnalysisException, match="ConstantSplit"):
        analysis_from(af.Collection(source=ag.reg.ConstantSplit()))

    with pytest.raises(ag.exc.AnalysisException, match="must have the name"):
        analysis_from(af.Collection(source=colour), kind="linear")


def test__colour__two_pixelized_galaxies_are_told_apart_by_name():
    key_list_list = [
        [(band, ("galaxies", name), 0) for name in ("lens", "source")]
        for band in ("g", "r")
    ]
    galaxies = {name: _galaxies(with_light=False)[1] for name in ("lens", "source")}

    def coupling_list_from(name):
        model = af.Collection(
            datasets=af.Collection(
                *[af.Collection(galaxies=af.Collection(**galaxies)) for _ in range(2)]
            ),
            cross_regularization=af.Collection(**{name: ag.reg.ColourDifference()}),
        )
        return ag.imaging.model.joint.model_check.coupling_list_from(
            instance=model.instance_from_prior_medians(),
            band_list=["g", "r"],
            key_list_list=key_list_list,
        )

    (coupling,) = coupling_list_from("source")

    assert coupling.key_list == (
        ("g", ("galaxies", "source"), 0),
        ("r", ("galaxies", "source"), 0),
    )

    with pytest.raises(ag.exc.AnalysisException, match="galaxies.lens"):
        coupling_list_from("colour")


@pytest.mark.usefixtures("fast_jax_compiles")
def test__colour__jax__equals_numpy_and_does_not_retrace():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    model = _colour_model(
        _free_colour_model(), regularization=af.Model(ag.reg.ConstantSplit)
    )

    # The vertices of an overlaid mesh are a square lattice, on whose triangle edges the image pixels lie. Which triangle
    # such a pixel is in is arbitrary and differs between the backends, so the vertices are moved off the lattice.
    mesh_grid = np.asarray(_mesh_grid(_imaging()).array)
    mesh_grid = mesh_grid + np.random.default_rng(0).normal(0.0, 0.02, mesh_grid.shape)

    adapt_images = ag.AdaptImages(
        galaxy_name_image_plane_mesh_grid_dict={
            SOURCE_PATH: aa.Grid2DIrregular(mesh_grid)
        }
    )

    analysis = _colour_analysis(model, use_jax=True, adapt_images=adapt_images)
    analysis_np = _colour_analysis(model, adapt_images=adapt_images)

    traces = []

    @jax.jit
    def log_likelihood(vector):
        traces.append(1)
        return analysis.log_likelihood_function(
            model.instance_from_vector(vector=vector, xp=jnp)
        )

    vector = np.asarray(model.physical_values_from_prior_medians)

    for factor in (1.0, 1.05):
        expected = analysis_np.log_likelihood_function(
            model.instance_from_vector(vector=vector * factor)
        )
        assert _rel(log_likelihood(jnp.asarray(vector * factor)), expected) <= 1.0e-6

    assert len(traces) == 1


def test__colour__source_colour_figure(monkeypatch, tmp_path):
    from autogalaxy.imaging.model.joint import visualizer

    fit = _colour_fit(ag.reg.ColourDifference(1.0, [1.0, 1.5]))

    axes = _panels_of(
        monkeypatch,
        lambda: visualizer.subplot_source_colour(fit=fit, output_path=tmp_path),
    )

    g, r, _, ratio = axes["source_colour"]

    assert [ax.get_title() for ax in (g, r, ratio)] == [
        "Source Reconstruction",
        "Source Reconstruction",
        "Ratio to Reference Band",
    ]
    assert g.get_xlim() == r.get_xlim() == ratio.get_xlim()
    assert [ax.get_legend().get_texts()[0].get_text() for ax in (g, r, ratio)] == [
        "band g (reference)",
        "band r",
        "flux scale 1.5",
    ]

    # A fit of one band has no colour.
    single = _fit_joint(_dataset_list()[:2], *_galaxies())

    monkeypatch.setattr(
        visualizer, "_save_subplot", lambda *args, **kwargs: pytest.fail("written")
    )
    visualizer.subplot_source_colour(fit=single, output_path=tmp_path)


def test__colour__ratio_is_of_pixels_detected_in_both_bands():
    from autogalaxy.imaging.model.joint.visualizer import _colour_ratio_from

    values = np.array([3.0, 3.0, 0.2, 0.0])
    reference = np.array([2.0, 0.1, 2.0, 0.0])
    noise = np.array([0.1, 0.1, 0.1, np.nan])

    ratio = _colour_ratio_from(values, noise, reference, noise)

    assert ratio[0] == pytest.approx(1.5)
    assert np.all(np.isnan(ratio[1:]))
    assert np.all(np.isnan(_colour_ratio_from(values, None, reference, noise)))


# ===================================================================
# 6. Visualization and output
# ===================================================================


@pytest.mark.usefixtures("one_draw_per_figure")
def test__visualizer__writes_the_joint_figures(tmp_path, monkeypatch):
    import autoarray.plot.utils

    monkeypatch.setattr(autoarray.plot.utils, "_FAST_PLOTS", False)
    monkeypatch.delenv("PYAUTO_OUTPUT_MODE", raising=False)

    model = _joint_model(_base_model(), total=2)

    analysis = ag.AnalysisImagingJoint(
        dataset_list=_dataset_list()[:2],
        adapt_images_list=[_adapt_images(_imaging()), None],
        settings=SETTINGS,
        use_jax=False,
    )
    analysis.modify_before_fit(paths=None, model=model)

    paths = SimpleNamespace(image_path=tmp_path)

    ag.VisualizerImagingJoint.visualize(
        analysis=analysis,
        paths=paths,
        instance=model.instance_from_prior_medians(),
        during_analysis=False,
    )

    written = {
        str(path.relative_to(tmp_path).with_suffix(""))
        for path in tmp_path.rglob("*")
        if path.is_file()
    }

    assert {
        "dataset_0/fit",
        "dataset_1/fit",
        "fit_combined",
        "fit_stack",
        "footprints",
        "inversion_joint",
    } <= written

    # The source is drawn once, in `fit_combined`.
    assert "joint_source" not in written


def _panels_of(monkeypatch, plot):
    """
    The panels of the figures `plot()` saves with the joint visualizer: `{filename: axes}`, without colour bars.
    """
    from autogalaxy.imaging.model.joint import visualizer

    axes_dict = {}

    def save(fig, output_path, filename, output_format=None):
        axes_dict[filename] = [ax for ax in fig.axes if ax.get_label() != "<colorbar>"]

    monkeypatch.setattr(visualizer, "_save_subplot", save)
    plot()

    return axes_dict


def _assert_combined(axes, columns, source_title):
    """
    One row per dataset, named in its legend; one colour scale for every residual map; one source, at the top right.
    """
    rows = len(axes) // len(columns)
    titles = np.array([ax.get_title() for ax in axes]).reshape(rows, len(columns))
    axes = np.array(axes, dtype=object).reshape(titles.shape)

    assert titles[0].tolist() == columns
    for row in range(1, rows):
        assert titles[row].tolist() == columns[:-1] + [""]
        assert not axes[row, -1].axison

    assert [ax.get_legend().get_texts()[0].get_text() for ax in axes[:, 0]] == [
        "dataset 0 (reference)",
        *[f"dataset {row}" for row in range(1, rows)],
    ]

    def limits(title):
        return [ax.images[0].get_clim() for ax in axes[:, columns.index(title)]]

    vmin, vmax = limits("Normalized Residual Map")[0]

    assert vmin == -vmax < 0.0
    assert set(limits("Normalized Residual Map")) == {(vmin, vmax)}
    assert set(limits("Chi-Squared Map")) == {(0.0, vmax**2)}

    if source_title:
        assert axes[0, -1].get_legend().get_texts()[0].get_text() == (
            f"joint, {rows} datasets"
        )
        assert axes[0, -1].collections or axes[0, -1].images


def _assert_stack(axes, columns, source_title):
    """
    One row, named as the stack in its legend, with the panels and the source of `fit_combined`.
    """
    assert [ax.get_title() for ax in axes] == columns + [source_title]
    assert axes[0].get_legend().get_texts()[0].get_text() == "stack of 3 datasets"

    vmin, vmax = axes[-3].images[0].get_clim()

    assert vmin == -vmax < 0.0
    assert axes[-2].images[0].get_clim() == (0.0, vmax**2)

    # Without a pixelization there is no source to draw.
    if source_title:
        assert axes[-1].get_legend().get_texts()[0].get_text() == "joint, 3 datasets"
        assert axes[-1].collections or axes[-1].images
    else:
        assert not axes[-1].axison


@pytest.mark.parametrize("kind", ["pixelized", "parametric"])
def test__fit_combined_and_stack__rows_and_one_source(kind, monkeypatch):
    from autogalaxy.imaging.model.joint import visualizer

    model = _joint_model(_base_model(kind=kind), total=3)
    pixelized = kind == "pixelized"

    analysis = ag.AnalysisImagingJoint(
        dataset_list=_dataset_list(),
        adapt_images_list=(
            [_adapt_images(_imaging()), None, None] if pixelized else None
        ),
        settings=SETTINGS,
        use_jax=False,
    )
    analysis.modify_before_fit(paths=None, model=model)
    fit = analysis.fit_for_visualization(instance=model.instance_from_prior_medians())

    axes_dict = _panels_of(
        monkeypatch,
        lambda: [
            visualizer.subplot_fit_combined_joint(fit=fit, output_path=None),
            visualizer.subplot_fit_stack_joint(fit=fit, output_path=None),
        ],
    )

    # Without a pixelization there is no source to draw.
    source_title = "Source Reconstruction" if pixelized else ""

    columns = [
        "Data",
        "Signal-To-Noise Map",
        "Model Image",
        "Normalized Residual Map",
        "Chi-Squared Map",
    ]

    _assert_combined(
        axes_dict["fit_combined"],
        columns=columns + [source_title],
        source_title=source_title,
    )
    _assert_stack(axes_dict["fit_stack"], columns=columns, source_title=source_title)


def _stub_fit(data_list, noise_list, offset_list, flux_scale_list=None, masked=None):
    """
    A joint fit reduced to what the stack reads, with a model image of zeros. Its values are native 2D arrays.
    """
    masked = np.full(data_list[0].shape, False) if masked is None else masked
    mask = aa.Mask2D(mask=masked, pixel_scales=0.5)

    def array(values):
        return aa.Array2D(values=np.asarray(values)[~masked], mask=mask)

    return SimpleNamespace(
        total_datasets=len(data_list),
        reference_index=0,
        dataset_list=[SimpleNamespace(mask=mask) for _ in data_list],
        dataset_model_list=[aa.DatasetModel(grid_offset=o) for o in offset_list],
        flux_scale_list=flux_scale_list,
        fit_list=[
            SimpleNamespace(
                data=array(data),
                noise_map=array(np.full(masked.shape, noise)),
                model_data=array(np.zeros(masked.shape)),
                normalized_residual_map=array(data / noise),
                chi_squared_map=array((data / noise) ** 2),
            )
            for data, noise in zip(data_list, noise_list)
        ],
    )


def test__stack__offsets_are_undone_and_pixels_weighted_by_inverse_variance():
    from autogalaxy.imaging.model.joint.visualizer import _Stack

    # One source of flux 6, in the second dataset one pixel up (0.5") and two pixels right (1.0").
    data_0, data_1 = np.zeros((7, 7)), np.zeros((7, 7))
    data_0[3, 3] = 6.0
    data_1[2, 5] = 6.0

    fit = _stub_fit([data_0, data_1], [1.0, 0.5], [(0.0, 0.0), (0.5, 1.0)])
    stack = _Stack(fit=fit, dataset_index_list=[0, 1])

    data = stack.stacked_from([single_fit.data for single_fit in fit.fit_list])

    assert np.asarray(data.native.array) == pytest.approx(data_0)
    assert stack.noise_map.native[3, 3] == pytest.approx(1.0 / np.sqrt(1.0 + 4.0))
    assert stack.normalized_residual_map.native[3, 3] == pytest.approx(6.0 * 5.0**0.5)
    assert stack.chi_squared_map.native[3, 3] == pytest.approx(36.0 * 5.0)

    # The second dataset moves one row down and two columns left, so only the reference covers row 0 and columns 5-6.
    assert stack.noise_map.native[6, 0] == pytest.approx(1.0 / np.sqrt(5.0))
    assert stack.noise_map.native[0, 0] == pytest.approx(1.0)
    assert stack.noise_map.native[6, 5] == pytest.approx(1.0)

    # A flux scale is divided out of the data and noise.
    fit = _stub_fit([data_0, 2.0 * data_0], [1.0, 2.0], [(0.0, 0.0)] * 2, [1.0, 2.0])
    stack = _Stack(fit=fit, dataset_index_list=[0, 1])
    data = stack.stacked_from([single_fit.data for single_fit in fit.fit_list])

    assert data.native[3, 3] == pytest.approx(6.0)
    assert stack.noise_map.native[3, 3] == pytest.approx(1.0 / np.sqrt(2.0))


def test__stack__pure_noise_has_unit_normalized_residuals_and_bands_are_separate():
    from autogalaxy.imaging.model.joint.visualizer import _stack_dict_from

    rng = np.random.default_rng(1)
    noise_list = [1.0, 2.0, 0.7]
    grid = aa.Mask2D.circular(shape_native=(61, 61), pixel_scales=0.5, radius=14.0)

    # Sub-pixel dithers and rolls, for which interpolation would correlate and smooth the noise.
    fit = _stub_fit(
        [rng.normal(0.0, noise, (61, 61)) for noise in noise_list],
        noise_list,
        [(0.0, 0.0), (0.21, -0.13), (-0.17, 0.24)],
        masked=np.asarray(grid.array, dtype=bool),
    )
    fit.dataset_model_list[1].grid_rotation_angle = 3.0
    fit.dataset_model_list[2].grid_rotation_angle = -5.0

    ((label, stack),) = _stack_dict_from(fit).items()

    assert label == "stack of 3 datasets"
    assert np.mean(stack.chi_squared_map.array) == pytest.approx(1.0, abs=0.08)

    assert list(_stack_dict_from(fit, band_list=["g", "r", "g"])) == [
        "g: stack of 2 datasets"
    ]
    assert _stack_dict_from(fit, band_list=["g", "r", "i"]) == {}


def test__fit_combined_and_stack__one_source_per_band(monkeypatch):
    from autogalaxy.imaging.model.joint import visualizer

    fit = _stub_fit([np.ones((7, 7))] * 4, [1.0] * 4, [(0.0, 0.0)] * 4)
    fit.reference_index = 1

    source_index_list = []

    def plot_source(fit, index, ax, title_func):
        source_index_list.append(index)
        ax.set_xlim(-1.0 - index, 1.0 + index)
        return True

    def plot():
        for subplot in (
            visualizer.subplot_fit_stack_joint,
            visualizer.subplot_fit_combined_joint,
        ):
            subplot(
                fit,
                output_path=None,
                panels_from=lambda single_fit: [("Data", single_fit.data)],
                plot_source=plot_source,
                band_list=["g", "r", "g", "r"],
            )

    axes_dict = _panels_of(monkeypatch, plot)

    def legends(axes):
        return [ax.get_legend().get_texts()[0].get_text() for ax in axes]

    axes = np.array(axes_dict["fit_stack"]).reshape(2, 4)

    assert [ax.get_legend().get_texts()[0].get_text() for ax in axes[:, 0]] == [
        "g: stack of 2 datasets",
        "r: stack of 2 datasets",
    ]
    assert legends(axes[:, -1]) == ["g, 2 datasets", "r, 2 datasets"]

    axes = np.array(axes_dict["fit_combined"]).reshape(4, 4)

    assert legends(axes[:, 0]) == [
        "dataset 0, g",
        "dataset 1, r (reference)",
        "dataset 2, g",
        "dataset 3, r",
    ]
    assert legends(axes[:2, -1]) == ["g, 2 datasets", "r, 2 datasets"]
    assert [ax.axison for ax in axes[:, -1]] == [True, True, False, False]

    # The sources have one view, so they can be compared.
    assert axes[1, -1].get_xlim() == axes[0, -1].get_xlim() == (-1.0, 1.0)

    # The source of a band is that of the dataset representing it, in both figures.
    assert source_index_list == [0, 1, 0, 1]


def test__stack__band_with_larger_pixels_than_the_reference_has_no_gaps():
    from autogalaxy.imaging.model.joint.visualizer import _stack_dict_from

    fine = _stub_fit([np.ones((15, 15))] * 2, [1.0] * 2, [(0.0, 0.0)] * 2)
    fit = _stub_fit([np.ones((7, 7))] * 4, [1.0] * 4, [(0.0, 0.0)] * 4)

    # The reference band has the smaller pixels.
    mask = aa.Mask2D.all_false(shape_native=(15, 15), pixel_scales=0.4)
    for index in range(2):
        fit.dataset_list[index] = SimpleNamespace(mask=mask)
        fit.fit_list[index] = fine.fit_list[index]

    stack_g, stack_r = _stack_dict_from(fit, band_list=["g", "g", "r", "r"]).values()

    assert stack_g.mask.shape_native == (15, 15)
    assert stack_r.mask.shape_native == (7, 7)
    assert not np.any(stack_r.mask.array)
    assert stack_r.noise_map.array == pytest.approx(1.0 / np.sqrt(2.0))


def test__fit_stack__is_not_written_when_no_band_has_two_datasets(monkeypatch):
    from autogalaxy.imaging.model.joint import visualizer

    fit = _stub_fit([np.ones((7, 7))] * 2, [1.0, 1.0], [(0.0, 0.0)] * 2)

    def plot():
        visualizer.subplot_fit_stack_joint(fit, output_path=None, band_list=["g", "r"])

    assert _panels_of(monkeypatch, plot) == {}


def test__mask_outlines__follow_the_edges_of_the_unmasked_pixels():
    from autogalaxy.imaging.model.joint.visualizer import _mask_outline_list_from

    # A block of 2 x 3 unmasked pixels, off-centre so that a swap or flip of the axes shows.
    masked = np.full((6, 8), True)
    masked[1:3, 4:7] = False

    mask = aa.Mask2D(mask=masked, pixel_scales=0.5)
    (outline,) = _mask_outline_list_from(mask)

    grid = np.asarray(mask.derive_grid.unmasked.array)

    # The edges of the block, half a pixel beyond the centres of its outermost pixels.
    assert outline.min(axis=0) == pytest.approx(grid.min(axis=0) - 0.25)
    assert outline.max(axis=0) == pytest.approx(grid.max(axis=0) + 0.25)

    # An unmasked region with a hole has two outlines, and one which fills the array is closed.
    masked = np.full((5, 5), False)
    masked[2, 2] = True

    outline_list = _mask_outline_list_from(aa.Mask2D(mask=masked, pixel_scales=0.5))

    assert len(outline_list) == 2
    for outline in outline_list:
        assert outline[0] == pytest.approx(outline[-1])


def test__footprints__outlines_are_mapped_into_the_reference_frame(monkeypatch):
    from autogalaxy.imaging.model.joint import visualizer

    # Three datasets with the same mask: every outline is the first, moved by its dataset's offset.
    model = _joint_model(_base_model(kind="parametric"), total=3)
    analysis = ag.AnalysisImagingJoint(
        dataset_list=_dataset_list(), settings=SETTINGS, use_jax=False
    )
    instance = model.instance_from_prior_medians()
    for index, offset in enumerate(OFFSETS):
        instance.datasets[index].dataset_model.grid_offset = offset
    fit = analysis.fit_for_visualization(instance=instance)

    (ax,) = _panels_of(
        monkeypatch,
        lambda: visualizer.subplot_footprints(fit=fit, output_path=None),
    )["footprints"]

    line_list = [line.get_xydata()[:, ::-1] for line in ax.lines]

    assert len(line_list) == 3
    for line, offset in zip(line_list, OFFSETS):
        assert line == pytest.approx(line_list[0] - np.array(offset))


def test__save_attributes__writes_every_dataset_and_the_band_list(tmp_path):
    import json

    analysis = ag.AnalysisImagingJoint(
        dataset_list=_dataset_list()[:2],
        band_list=["g", "r"],
        settings=SETTINGS,
        use_jax=False,
    )

    paths = af.DirectoryPaths(name="joint_save_attributes", path_prefix=str(tmp_path))

    analysis.save_attributes(paths=paths)

    for index in range(2):
        assert (paths.image_path / f"dataset_{index}.fits").exists()

    with open(paths._files_path / "band_list.json") as f:
        assert json.load(f) == {"band_list": ["g", "r"], "reference_index": 0}


def test__save_attributes__dataset_without_psf(tmp_path):
    from astropy.io import fits

    dataset = _imaging()
    without_psf = aa.Imaging(data=dataset.data, noise_map=dataset.noise_map)

    analysis = ag.AnalysisImagingJoint(
        dataset_list=[dataset, without_psf], settings=SETTINGS, use_jax=False
    )

    paths = af.DirectoryPaths(name="joint_without_psf", path_prefix=str(tmp_path))

    analysis.save_attributes(paths=paths)

    for index, shape in enumerate([(3, 3), None]):
        with fits.open(paths.image_path / f"dataset_{index}.fits") as hdu_list:
            assert len(hdu_list) == 6
            assert getattr(hdu_list["PSF"].data, "shape", None) == shape
            assert hdu_list[3].name == "PSF"


@pytest.mark.parametrize("kind", ["pixelized", "linear", "parametric"])
def test__modify_before_fit__dataset_without_psf__linear_model_raises(kind):
    dataset = _imaging()
    without_psf = aa.Imaging(data=dataset.data, noise_map=dataset.noise_map)
    model = _joint_model(_base_model(kind=kind), total=2)

    def analysis_from(dataset_list):
        return ag.AnalysisImagingJoint(
            dataset_list=dataset_list, settings=SETTINGS, use_jax=False
        )

    analysis_from([dataset, dataset]).modify_before_fit(paths=None, model=model)

    analysis = analysis_from([dataset, without_psf])

    if kind == "parametric":
        analysis.modify_before_fit(paths=None, model=model)
        return

    with pytest.raises(ag.exc.AnalysisException, match="dataset 1.*without a PSF"):
        analysis.modify_before_fit(paths=None, model=model)


def test__result__lists_and_reconstruction_by_band():
    model = _joint_model(_base_model(), total=2)

    analysis = ag.AnalysisImagingJoint(
        dataset_list=_dataset_list()[:2],
        adapt_images_list=[_adapt_images(_imaging()), None],
        settings=SETTINGS,
        use_jax=False,
    )
    analysis.modify_before_fit(paths=None, model=model)

    instance = model.instance_from_prior_medians()

    result = ag.ResultImagingJoint(
        samples_summary=SimpleNamespace(instance=instance),
        paths=None,
        analysis=analysis,
    )

    fit = analysis.fit_from(instance=instance)

    assert len(result.fit_list) == 2
    assert len(result.max_log_likelihood_galaxies_list) == 2
    assert set(result.source_reconstruction_dict) == {0}
    assert result.source_reconstruction_dict[0] == pytest.approx(
        np.asarray(fit.source_reconstruction_dict[0]), 1.0e-10
    )

    adapt_images_list = result.adapt_images_list

    assert len(adapt_images_list) == 2
    assert "('galaxies', 'source')" in adapt_images_list[1].galaxy_name_image_dict


# ===================================================================
# Adapt images of the next fit
# ===================================================================


# Outside the compact source of these datasets, whose S/N is below 1 here.
CLUMP = (0.55, -0.55)

IMAGE_MESH = ag.image_mesh.HilbertSNR(pixels=60, edge_pixels=10)


def _with_clump(dataset, dataset_model, intensity=3.0):
    """
    The dataset with a compact clump at `CLUMP` in the reference frame, for a dataset with this `dataset_model`.
    """
    grid = dataset_model.transformed_grid_from(aa.Grid2D.from_mask(dataset.mask))
    y, x = np.asarray(grid.array).T

    clump = intensity * np.exp(
        -0.5 * ((y - CLUMP[0]) ** 2 + (x - CLUMP[1]) ** 2) / 0.15**2
    )

    return aa.Imaging(
        data=aa.Array2D(
            values=np.asarray(dataset.data.array) + clump, mask=dataset.mask
        ),
        noise_map=dataset.noise_map,
        psf=dataset.psf,
        over_sample_size_lp=1,
        over_sample_size_pixelization=1,
    )


def _result(band_list, clump_index_list=(), kind="pixelized", reference_index=0):
    """
    The result of a joint fit of three offset exposures, some of which have a clump the others do not.
    """
    dataset_list = _dataset_list(size=0.2)
    model = _joint_model(_base_model(kind), total=3, offsets=False)

    for index in range(3):
        if index != reference_index:
            model.datasets[index].dataset_model.grid_offset = OFFSETS[index or 1]

    instance = model.instance_from_prior_medians()

    for index in clump_index_list:
        dataset_list[index] = _with_clump(
            dataset_list[index], instance.datasets[index].dataset_model
        )

    analysis = ag.AnalysisImagingJoint(
        dataset_list=dataset_list,
        band_list=band_list,
        reference_index=reference_index,
        adapt_images_list=[
            _adapt_images(dataset) if index == reference_index else None
            for index, dataset in enumerate(dataset_list)
        ],
        settings=SETTINGS,
        use_jax=False,
    )
    analysis.modify_before_fit(paths=None, model=model)

    return ag.ResultImagingJoint(
        samples_summary=SimpleNamespace(instance=instance),
        paths=None,
        analysis=analysis,
    )


def _mesh_grid_of(adapt_images):
    (mesh_grid,) = adapt_images.galaxy_name_image_plane_mesh_grid_dict.values()
    return np.asarray(mesh_grid.array)


def _points_near_clump(adapt_images, radius=0.25):
    mesh_grid = _mesh_grid_of(adapt_images)[: IMAGE_MESH.pixels]
    return int(np.sum(np.sum((mesh_grid - CLUMP) ** 2, axis=1) < radius**2))


def test__fit_on_dataset_from__same_dataset_equals_its_fit():
    fit = _result(["g", "r", "r"]).max_log_likelihood_fit

    for index in range(3):
        own = fit.fit_list[index].galaxy_model_image_dict
        images = fit.fit_on_dataset_from(index, index).galaxy_model_image_dict

        assert len(images) == 2
        for image, expected in zip(images.values(), own.values()):
            assert _rel(image.array, expected.array) <= 1.0e-10


def test__fit_on_dataset_from__maps_the_band_through_the_other_dataset():
    fit = _result(["g", "r", "r"], clump_index_list=[1, 2]).max_log_likelihood_fit

    lens, source = fit.galaxies_list[1]
    images = fit.fit_on_dataset_from(index=1, dataset_index=0).galaxy_model_image_dict

    # The reference dataset's own operated mapping matrices, multiplied by the other band's solution.
    inversion = fit.reference_fit.inversion
    start = 0
    expected = []
    for matrix in inversion.operated_mapping_matrix_list:
        stop = start + matrix.shape[1]
        reconstruction = fit.fit_list[1].inversion.reconstruction[start:stop]
        expected.append(np.asarray(matrix) @ np.asarray(reconstruction))
        start = stop

    assert len(expected) == 2
    assert _rel(images[lens].array, expected[0]) <= 1.0e-10
    assert _rel(images[source].array, expected[1]) <= 1.0e-10


def test__fit_on_dataset_from__light_profiles_are_evaluated_on_the_grid():
    fit = _result(["g", "r", "r"], kind="parametric").max_log_likelihood_fit

    assert fit.inversion is None

    ((galaxy, image),) = fit.fit_on_dataset_from(
        index=1, dataset_index=0
    ).galaxy_model_image_dict.items()

    dataset = fit.dataset_list[0]
    expected = galaxy.blurred_image_2d_from(
        grid=dataset.grids.lp,
        psf=dataset.psf,
        blurring_grid=dataset.grids.blurring,
    )

    assert _rel(image.array, expected.array) <= 1.0e-10


@pytest.mark.parametrize("reference_index", [0, 1])
def test__adapt_images_list_from__reference_band_by_default(reference_index):
    result = _result(["g", "r", "r"], reference_index=reference_index)

    adapt_images_list = result.adapt_images_list_from(image_mesh={"source": IMAGE_MESH})

    key = "('galaxies', 'source')"

    for index, (fit, adapt_images) in enumerate(
        zip(result.fit_list, adapt_images_list)
    ):
        source = result.instance.datasets[index].galaxies.source
        snr_map = fit.subtracted_images_of_galaxies_dict[source] / fit.noise_map

        assert np.array_equal(
            adapt_images.galaxy_name_image_dict[key].array,
            ag.soft_snr_maps_from({key: snr_map})[key].array,
        )

        if index != reference_index:
            assert adapt_images.galaxy_name_image_plane_mesh_grid_dict is None
            continue

        assert np.array_equal(
            _mesh_grid_of(adapt_images),
            IMAGE_MESH.image_plane_mesh_grid_from(
                mask=fit.dataset.mask, adapt_data=snr_map
            ).array,
        )


def test__adapt_images_list_from__combine_bands__one_band_changes_nothing():
    result = _result(None, clump_index_list=[1, 2])

    default, combined = [
        result.adapt_images_list_from({"source": IMAGE_MESH}, combine_bands=combine)
        for combine in (False, True)
    ]

    assert np.array_equal(_mesh_grid_of(default[0]), _mesh_grid_of(combined[0]))


def test__adapt_images_list_from__combine_bands__mesh_covers_light_of_another_band():
    result = _result(["g", "r", "r"], clump_index_list=[1, 2])

    default, combined = [
        result.adapt_images_list_from({"source": IMAGE_MESH}, combine_bands=combine)
        for combine in (False, True)
    ]

    assert _points_near_clump(combined[0]) >= 2 * _points_near_clump(default[0])

    # Only the mesh changes: each dataset's regularization adapts to its own image.
    for images, expected in zip(combined, default):
        for path, image in images.galaxy_name_image_dict.items():
            assert np.array_equal(
                image.array, expected.galaxy_name_image_dict[path].array
            )

    # The combined map has the peak S/N of the other band, and is never below the reference band's.
    fit = result.max_log_likelihood_fit
    galaxy_dict_list = [
        {"source": instance.galaxies.source} for instance in result.instance.datasets
    ]
    snr_maps = result._snr_maps_from(fit.fit_list[0], galaxy_dict_list[0])
    combined_map = result._combined_snr_maps_from(fit, snr_maps, galaxy_dict_list)

    own_image = fit.fit_list[1].galaxy_model_image_dict[galaxy_dict_list[1]["source"]]
    peak_snr = np.max((own_image / fit.fit_list[1].noise_map).array)

    assert np.all(combined_map["source"].array >= snr_maps["source"].array)
    assert np.max(combined_map["source"].array) == pytest.approx(
        max(peak_snr, np.max(snr_maps["source"].array)), rel=1.0e-10
    )


def test__adapt_images_list_from__without_image_mesh():
    result = _result(["g", "r", "r"])

    for adapt_images in result.adapt_images_list_from():
        assert adapt_images.galaxy_name_image_plane_mesh_grid_dict is None

    with pytest.raises(ag.exc.AnalysisException):
        result.adapt_images_list_from(combine_bands=True)
