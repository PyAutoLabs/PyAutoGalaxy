from pathlib import Path

import autofit as af
import autogalaxy as ag

from autogalaxy.imaging.model.result import ResultImaging

directory = Path(__file__).resolve().parent


def test__make_result__result_imaging_is_returned(masked_imaging_7x7):
    model = af.Collection(galaxies=af.Collection(galaxy_0=ag.Galaxy(redshift=0.5)))

    analysis = ag.AnalysisImaging(dataset=masked_imaging_7x7, use_jax=False)

    search = ag.m.MockSearch(name="test_search")

    result = search.fit(model=model, analysis=analysis)

    assert isinstance(result, ResultImaging)


def test__figure_of_merit__matches_correct_fit_given_galaxy_profiles(
    masked_imaging_7x7,
):
    galaxy = ag.Galaxy(redshift=0.5, light=ag.lp.Sersic(intensity=0.1))

    model = af.Collection(galaxies=af.Collection(galaxy=galaxy))

    analysis = ag.AnalysisImaging(dataset=masked_imaging_7x7, use_jax=False)

    instance = model.instance_from_unit_vector([])
    fit_figure_of_merit = analysis.log_likelihood_function(instance=instance)

    galaxies = analysis.galaxies_via_instance_from(instance=instance)

    fit = ag.FitImaging(dataset=masked_imaging_7x7, galaxies=galaxies)

    assert fit.log_likelihood == fit_figure_of_merit


def test__register_fit_imaging_pytrees__registers_fit_galaxies_and_dataset_model():
    from autoarray.abstract_ndarray import _pytree_registered_classes
    from autoarray.dataset.dataset_model import DatasetModel
    from autogalaxy.galaxy.galaxies import Galaxies
    from autogalaxy.imaging.fit_imaging import FitImaging

    ag.AnalysisImaging._register_fit_imaging_pytrees()

    assert FitImaging in _pytree_registered_classes
    assert DatasetModel in _pytree_registered_classes
    assert Galaxies in _pytree_registered_classes


def _adapt_images_from(dataset, value):
    name = str(("galaxies", "source"))

    return ag.AdaptImages(
        galaxy_name_image_dict={
            name: ag.Array2D.full(
                fill_value=value,
                shape_native=dataset.mask.shape_native,
                pixel_scales=dataset.mask.pixel_scales,
            ).apply_mask(mask=dataset.mask)
        },
        galaxy_name_image_plane_mesh_grid_dict={
            name: ag.Grid2DIrregular(values=[(0.0, value), (1.0, 2.0), (-1.0, 0.5)])
        },
    )


def _database_paths_from(session, tmp_path):
    return af.DatabasePaths(
        session=session,
        name="database",
        path_prefix=str(tmp_path),
        is_identifier_in_paths=False,
    )


def test__save_attributes__stores_adapt_images_in_database(
    masked_imaging_7x7, tmp_path
):
    import numpy as np

    from autofit.database import open_database
    from autogalaxy.aggregator import agg_util

    dataset = masked_imaging_7x7
    model = af.Collection(
        galaxies=af.Collection(source=af.Model(ag.Galaxy, redshift=0.5))
    )

    def analysis_from(value):
        return ag.AnalysisImaging(
            dataset=dataset,
            adapt_images=_adapt_images_from(dataset=dataset, value=value),
            use_jax=False,
        )

    def stored_from(paths):
        paths.fit.model = model
        (adapt_images,) = agg_util.adapt_images_from(fit=paths.fit)
        ((_, image),) = adapt_images.galaxy_image_dict.items()
        ((_, mesh_grid),) = adapt_images.galaxy_image_plane_mesh_grid_dict.items()
        return np.asarray(image.array), np.asarray(mesh_grid.array)

    with open_database(str(tmp_path / "fits.sqlite")) as session:
        paths = _database_paths_from(session=session, tmp_path=tmp_path)

        analysis_from(value=3.0).save_attributes(paths=paths)
        session.commit()
        session.expire_all()

        image, mesh_grid = stored_from(paths=paths)

        assert image == pytest.approx(3.0 * np.ones(9))
        assert mesh_grid == pytest.approx(np.array([(0.0, 3.0), (1.0, 2.0), (-1.0, 0.5)]))

        # Before the fit has any samples they are replaced, afterwards kept.
        analysis_from(value=4.0).save_attributes(paths=paths)
        assert stored_from(paths=paths)[0] == pytest.approx(4.0 * np.ones(9))

        paths.fit.is_complete = True
        analysis_from(value=5.0).save_attributes(paths=paths)
        assert stored_from(paths=paths)[0] == pytest.approx(4.0 * np.ones(9))


def test__save_attributes__joint__stores_adapt_images_of_every_dataset_in_database(
    masked_imaging_7x7, tmp_path
):
    from autofit.database import open_database

    dataset = masked_imaging_7x7

    analysis = ag.AnalysisImagingJoint(
        dataset_list=[dataset, dataset, dataset],
        adapt_images_list=[
            _adapt_images_from(dataset=dataset, value=1.0),
            None,
            _adapt_images_from(dataset=dataset, value=3.0),
        ],
        use_jax=False,
    )

    with open_database(str(tmp_path / "fits.sqlite")) as session:
        paths = _database_paths_from(session=session, tmp_path=tmp_path)
        analysis.save_attributes(paths=paths)

        assert paths.fit.value(name="adapt_images") is None
        assert paths.fit.value(name="dataset_1.adapt_images") is None

        for index, value in ((0, 1.0), (2, 3.0)):
            adapt_hdu = paths.fit.value(name=f"dataset_{index}.adapt_images")[1]
            assert adapt_hdu.data.max() == pytest.approx(value)
            assert (
                paths.fit.value(name=f"dataset_{index}.adapt_image_plane_mesh_grids")
                is not None
            )


def test__save_attributes__registers_dataset_fits_in_database(masked_imaging_7x7, tmp_path):
    import numpy as np

    from autofit.aggregator.search_output import SearchOutput
    from autofit.database import Fit, Fits, open_database
    from autogalaxy.aggregator import agg_util
    from autogalaxy.aggregator.imaging.imaging import _imaging_from

    analysis = ag.AnalysisImaging(dataset=masked_imaging_7x7, use_jax=False)
    directory_paths = af.DirectoryPaths(
        name="directory", path_prefix=str(tmp_path), is_identifier_in_paths=False
    )
    analysis.save_attributes(paths=directory_paths)
    directory_fit = SearchOutput(directory_paths.output_path)
    (directory_dataset,) = _imaging_from(fit=directory_fit)

    with open_database(str(tmp_path / "fits.sqlite")) as session:
        database_paths = af.DatabasePaths(
            session=session,
            name="database",
            path_prefix=str(tmp_path),
            is_identifier_in_paths=False,
        )
        analysis.save_attributes(paths=database_paths)
        fit_id = database_paths.fit.id
        session.commit()
        session.expunge_all()
        resumed_paths = af.DatabasePaths(
            session=session,
            name="database",
            path_prefix=str(tmp_path),
            is_identifier_in_paths=False,
        )
        analysis.save_attributes(paths=resumed_paths)
        session.commit()
        assert session.query(Fits).count() == 1
        database_fit = session.get(Fit, fit_id)

        with database_fit.value("dataset") as database_hdus, directory_fit.value(
            "dataset"
        ) as directory_hdus:
            assert [hdu.name for hdu in database_hdus] == [
                hdu.name for hdu in directory_hdus
            ]
            for database_hdu, directory_hdu in zip(database_hdus, directory_hdus):
                np.testing.assert_array_equal(database_hdu.data, directory_hdu.data)

        mask, _ = agg_util.mask_header_from(fit=database_fit)
        directory_mask, _ = agg_util.mask_header_from(fit=directory_fit)
        np.testing.assert_array_equal(mask.array, directory_mask.array)
        assert mask.pixel_scales == directory_mask.pixel_scales
        assert mask.origin == directory_mask.origin

        (database_dataset,) = _imaging_from(fit=database_fit)

    np.testing.assert_array_equal(
        database_dataset.data.array, directory_dataset.data.array
    )
    np.testing.assert_array_equal(
        database_dataset.noise_map.array, directory_dataset.noise_map.array
    )
    np.testing.assert_array_equal(
        database_dataset.psf.kernel.array, directory_dataset.psf.kernel.array
    )


def _masked_imaging_without_psf(imaging):
    dataset = ag.Imaging(
        data=imaging.data, noise_map=imaging.noise_map, over_sample_size_lp=2
    )

    assert dataset.psf is None

    return dataset.apply_mask(
        mask=ag.Mask2D.circular(shape_native=(7, 7), pixel_scales=1.0, radius=2.5)
    )


def test__save_attributes__dataset_without_psf__aggregator_loads_psf_as_none(
    imaging_7x7, tmp_path
):
    import numpy as np

    from autofit.aggregator.search_output import SearchOutput
    from autofit.database import Fit, open_database
    from autogalaxy.aggregator.imaging.imaging import _imaging_from

    masked_imaging = _masked_imaging_without_psf(imaging_7x7)

    analysis = ag.AnalysisImaging(dataset=masked_imaging, use_jax=False)

    directory_paths = af.DirectoryPaths(
        name="directory", path_prefix=str(tmp_path), is_identifier_in_paths=False
    )
    analysis.save_attributes(paths=directory_paths)

    fit = SearchOutput(directory_paths.output_path)

    # Every HDU keeps the index it has for a dataset with a PSF.
    with fit.value("dataset") as hdu_list:
        assert [hdu.name for hdu in hdu_list] == [
            "MASK",
            "DATA",
            "NOISE_MAP",
            "PSF",
            "OVER_SAMPLE_SIZE_LP",
            "OVER_SAMPLE_SIZE_PIXELIZATION",
        ]
        assert [hdu.data is None for hdu in hdu_list] == [False] * 3 + [True] + [
            False
        ] * 2

    dataset_list = _imaging_from(fit=fit)

    with open_database(str(tmp_path / "fits.sqlite")) as session:
        database_paths = af.DatabasePaths(
            session=session,
            name="database",
            path_prefix=str(tmp_path),
            is_identifier_in_paths=False,
        )
        analysis.save_attributes(paths=database_paths)
        fit_id = database_paths.fit.id
        session.commit()
        session.expunge_all()

        dataset_list += _imaging_from(fit=session.get(Fit, fit_id))

    assert len(dataset_list) == 2

    for dataset in dataset_list:
        assert dataset.psf is None
        assert np.array_equal(dataset.mask.array, masked_imaging.mask.array)
        assert np.array_equal(dataset.data.array, masked_imaging.data.array)
        assert np.array_equal(dataset.noise_map.array, masked_imaging.noise_map.array)
        assert np.array_equal(
            dataset.grids.lp.over_sample_size.array,
            masked_imaging.grids.lp.over_sample_size.array,
        )


def test__visualize__dataset_without_psf(imaging_7x7, tmp_path, plot_patch):
    model = af.Collection(
        galaxies=af.Collection(
            galaxy=ag.Galaxy(redshift=0.5, light=ag.lp.Sersic(intensity=0.1)),
            operated=ag.Galaxy(
                redshift=0.5, light=ag.lp_operated.Sersic(intensity=0.1)
            ),
        )
    )

    analysis = ag.AnalysisImaging(
        dataset=_masked_imaging_without_psf(imaging_7x7), use_jax=False
    )

    paths = af.DirectoryPaths(name="visualize", path_prefix=str(tmp_path))

    analysis.visualize_before_fit(paths=paths, model=model)
    analysis.visualize(
        paths=paths,
        instance=model.instance_from_prior_medians(),
        during_analysis=False,
    )

    assert str(paths.image_path / "dataset.png") in plot_patch.paths
    assert str(paths.image_path / "fit.png") in plot_patch.paths


# --- setup="auto" (likelihood lifecycle 5C) ---------------------------------------------

import json
import logging

import numpy as np
import pytest

import autoarray as aa

from autonerves.environment import Environment


def _environment(gpu=False, gpu_name=None, cores=64):
    return Environment(
        gpu=gpu,
        gpu_name=gpu_name,
        gpu_memory_gb=None,
        cores=cores,
        ram_gb=None,
        numba=True,
        nufftax=True,
        site="local",
    )


MANY_CORE = _environment(cores=64)
A100 = _environment(gpu=True, gpu_name="NVIDIA A100-SXM4-80GB")


@pytest.fixture(autouse=True)
def unset_setup_env(monkeypatch):
    monkeypatch.delenv("PYAUTO_SETUP", raising=False)
    monkeypatch.delenv("PYAUTO_DISABLE_JAX", raising=False)


def _detect(monkeypatch, environment):
    monkeypatch.setattr(Environment, "detect", classmethod(lambda cls: environment))


def _rectangular_model():
    pixelization = af.Model(
        ag.Pixelization,
        mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
        regularization=ag.reg.Constant,
    )
    return af.Collection(
        galaxies=af.Collection(
            source=af.Model(ag.Galaxy, redshift=1.0, pixelization=pixelization)
        )
    )


def _mge_model():
    basis = af.Model(
        ag.lp_basis.Basis,
        profile_list=[af.Model(ag.lp_linear.Gaussian) for _ in range(3)],
    )
    return af.Collection(
        galaxies=af.Collection(galaxy=af.Model(ag.Galaxy, redshift=0.5, bulge=basis))
    )


def test__setup_auto__cpu_many_core_rectangular__numba_sparse_operator(
    masked_imaging_7x7, monkeypatch, caplog
):
    pytest.importorskip("numba")
    from autoarray.inversion.inversion.imaging_numba.inversion_imaging_numba_util import (
        SparseLinAlgImagingNumba,
    )

    _detect(monkeypatch, MANY_CORE)

    analysis = ag.AnalysisImaging(
        dataset=masked_imaging_7x7, setup="auto", use_jax=True
    )

    with caplog.at_level(logging.INFO):
        result = analysis.modify_before_fit(
            paths=af.DirectoryPaths(), model=_rectangular_model()
        )

    assert result is analysis
    assert analysis.setup.setup_id == "numba_cpu_sparse_fp64"
    assert analysis.setup_chosen_by == "auto"
    assert analysis._use_jax is False
    assert analysis.dataset.setup == analysis.setup
    assert isinstance(analysis.dataset.sparse_operator, SparseLinAlgImagingNumba)

    banners = [r.message for r in caplog.records if r.message.startswith("Setup:")]

    assert banners == [
        "Setup:    numba · CPU · sparse operator · fp64   (rule imaging/rectangular)"
    ]


def test__setup_auto__gpu_rectangular__jax_dense_no_operator(
    masked_imaging_7x7, monkeypatch
):
    pytest.importorskip("jax")

    _detect(monkeypatch, A100)

    analysis = ag.AnalysisImaging(
        dataset=masked_imaging_7x7, setup="auto", use_jax=False
    )
    analysis.modify_before_fit(paths=af.DirectoryPaths(), model=_rectangular_model())

    assert analysis.setup.setup_id == "jax_gpu_dense_fp64"
    assert analysis.setup.extrapolated is False
    assert analysis._use_jax is True
    assert analysis.dataset.sparse_operator is None


def test__setup_auto__cpu_mge__jax_dense(masked_imaging_7x7, monkeypatch):
    pytest.importorskip("jax")

    _detect(monkeypatch, MANY_CORE)

    analysis = ag.AnalysisImaging(
        dataset=masked_imaging_7x7, setup="auto", use_jax=False
    )
    analysis.modify_before_fit(paths=af.DirectoryPaths(), model=_mge_model())

    assert analysis.setup.setup_id == "jax_cpu_dense_fp64"
    assert analysis._use_jax is True
    assert analysis.dataset.sparse_operator is None


def test__setup_auto__disable_jax_falls_back_to_numpy(masked_imaging_7x7, monkeypatch):
    _detect(monkeypatch, A100)
    monkeypatch.setenv("PYAUTO_DISABLE_JAX", "1")

    analysis = ag.AnalysisImaging(dataset=masked_imaging_7x7, setup="auto")
    analysis.modify_before_fit(paths=af.DirectoryPaths(), model=_rectangular_model())

    assert analysis.setup.setup_id == "jax_gpu_dense_fp64"
    assert analysis._use_jax is False


def test__setup_auto__pyauto_setup_env_wins(masked_imaging_7x7, monkeypatch, tmp_path):
    _detect(monkeypatch, A100)
    monkeypatch.setenv("PYAUTO_SETUP", "numba_cpu_dense_fp64")

    analysis = ag.AnalysisImaging(dataset=masked_imaging_7x7, setup="auto")
    analysis.modify_before_fit(paths=af.DirectoryPaths(), model=_rectangular_model())

    assert analysis.setup.setup_id == "numba_cpu_dense_fp64"
    assert analysis.setup_chosen_by == "PYAUTO_SETUP"
    assert analysis._use_jax is False

    paths = af.DirectoryPaths(name="pyauto_setup", path_prefix=str(tmp_path))
    analysis.save_attributes(paths=paths)

    with open(paths._files_path / "setup.json") as f:
        setup_dict = json.load(f)

    assert setup_dict["chosen_by"] == "PYAUTO_SETUP"
    assert setup_dict["rule_id"] == "explicit:PYAUTO_SETUP"
    assert setup_dict["setup_id"] == "numba_cpu_dense_fp64"


def test__explicit_setup__wins_over_pyauto_setup_env(masked_imaging_7x7, monkeypatch):
    _detect(monkeypatch, MANY_CORE)
    monkeypatch.setenv("PYAUTO_SETUP", "jax_cpu_dense_fp64")

    setup = aa.Setup.from_setup_id("numba_cpu_dense_fp64")

    analysis = ag.AnalysisImaging(
        dataset=masked_imaging_7x7, setup=setup, use_jax=True
    )
    analysis.modify_before_fit(paths=af.DirectoryPaths(), model=_mge_model())

    assert analysis.setup is setup
    assert analysis.setup_chosen_by == "explicit"
    assert analysis._use_jax is False


def test__setup_auto__setup_json_written_by_search(masked_imaging_7x7, monkeypatch):
    pytest.importorskip("jax")

    _detect(monkeypatch, MANY_CORE)

    model = af.Collection(galaxies=af.Collection(galaxy_0=ag.Galaxy(redshift=0.5)))

    analysis = ag.AnalysisImaging(
        dataset=masked_imaging_7x7, setup="auto", use_jax=False
    )

    search = ag.m.MockSearch(name="test_search_setup_auto")
    search.fit(model=model, analysis=analysis)

    with open(search.paths._files_path / "setup.json") as f:
        setup_dict = json.load(f)

    assert setup_dict["setup_id"] == "jax_cpu_dense_fp64"
    assert setup_dict["rule_id"] == "imaging-mge-standard-cpu-many-core"
    assert setup_dict["decision_id"] == "imaging-mge-standard-cpu-many-core"
    assert setup_dict["hardware_class"] == "cpu_many_core"
    assert setup_dict["extrapolated"] is False
    assert setup_dict["chosen_by"] == "auto"


def test__check_setup_consistency__numba_operator_under_jax_raises(masked_imaging_7x7):
    pytest.importorskip("jax")
    pytest.importorskip("numba")

    from autogalaxy.analysis import setup_util

    dataset = masked_imaging_7x7.apply_setup("numba_cpu_sparse_fp64")

    setup_util.check_setup_consistency(dataset=dataset, use_jax=False)

    with pytest.raises(aa.exc.InversionException, match="mismatch"):
        setup_util.check_setup_consistency(dataset=dataset, use_jax=True)


# --- a dataset without a PSF ---------------------------------------------------------------


def _linear_basis(profile_cls=ag.lp_linear.Gaussian):
    return af.Model(
        ag.lp_basis.Basis,
        profile_list=[af.Model(profile_cls, sigma=sigma) for sigma in (0.5, 1.0)],
    )


def _pixelization():
    return ag.Pixelization(
        mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
        regularization=ag.reg.Constant(coefficient=1.0),
    )


@pytest.mark.parametrize("use_jax", [False, True])
@pytest.mark.parametrize(
    "galaxy, name",
    [
        (lambda: af.Model(ag.Galaxy, redshift=0.5, a=ag.lp_linear.Sersic), "Sersic"),
        (lambda: ag.Galaxy(redshift=0.5, a=ag.lp_linear.Sersic()), "Sersic"),
        (lambda: af.Model(ag.Galaxy, redshift=0.5, a=_linear_basis()), "Gaussian"),
        (
            lambda: ag.Galaxy(
                redshift=0.5,
                a=ag.lp_basis.Basis(profile_list=[ag.lp_linear.Gaussian()]),
            ),
            "Gaussian",
        ),
        (
            lambda: af.Model(
                ag.Galaxy,
                redshift=0.5,
                a=af.Model(
                    ag.Pixelization,
                    mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
                    regularization=ag.reg.Constant,
                ),
            ),
            "Pixelization",
        ),
        (lambda: ag.Galaxy(redshift=0.5, a=_pixelization()), "Pixelization"),
    ],
)
def test__modify_before_fit__no_psf__linear_model_raises(
    imaging_7x7, galaxy, name, use_jax
):
    if use_jax:
        pytest.importorskip("jax")

    analysis = ag.AnalysisImaging(
        dataset=_masked_imaging_without_psf(imaging_7x7), use_jax=use_jax
    )
    model = af.Collection(galaxies=af.Collection(galaxy=galaxy()))

    with pytest.raises(ag.exc.AnalysisException, match="without a PSF") as error:
        analysis.modify_before_fit(paths=af.DirectoryPaths(), model=model)

    assert name in str(error.value)
    assert "`Convolver.no_blur(pixel_scales=1.0)` as the PSF" in str(error.value)

    # An exception a search does not resample.
    assert not isinstance(error.value, af.exc.FitException)


def _no_blur_model(kind):
    if kind == "pixelization":
        galaxy = ag.Galaxy(redshift=0.5, pixelization=_pixelization())
    else:
        bulge = {
            "linear": ag.lp_linear.Sersic(sersic_index=1.0),
            "basis": ag.lp_basis.Basis(
                profile_list=[ag.lp_linear.Gaussian(sigma=s) for s in (0.5, 1.0)]
            ),
        }[kind]
        galaxy = ag.Galaxy(redshift=0.5, bulge=bulge)

    return af.Collection(galaxies=af.Collection(galaxy=galaxy))


@pytest.mark.parametrize("use_jax", [False, True])
@pytest.mark.parametrize("kind", ["linear", "basis", "pixelization"])
def test__no_blur_kernel__linear_model_is_fitted_without_blurring(
    imaging_7x7, mask_2d_7x7, kind, use_jax
):
    """
    The kernel which the error for a dataset without a PSF names.
    """
    if use_jax:
        pytest.importorskip("jax")

    dataset = ag.Imaging(
        data=imaging_7x7.data + ag.Array2D.no_mask(np.eye(7), pixel_scales=1.0),
        noise_map=imaging_7x7.noise_map,
        psf=ag.Convolver.no_blur(pixel_scales=1.0),
    ).apply_mask(mask=mask_2d_7x7)

    model = _no_blur_model(kind=kind)

    analysis = ag.AnalysisImaging(dataset=dataset, use_jax=use_jax)
    analysis.modify_before_fit(paths=af.DirectoryPaths(), model=model)

    fit = analysis.fit_from(instance=model.instance_from_prior_medians())

    mapping_matrix = np.asarray(fit.inversion.mapping_matrix)

    assert np.asarray(fit.inversion.operated_mapping_matrix) == pytest.approx(
        mapping_matrix, abs=1.0e-10
    )
    assert np.asarray(fit.model_data.array) == pytest.approx(
        mapping_matrix @ np.asarray(fit.inversion.reconstruction), abs=1.0e-8
    )
    assert np.isfinite(float(fit.figure_of_merit))


def test__modify_before_fit__no_psf__standard_and_operated_profiles_are_logged(
    imaging_7x7, masked_imaging_7x7, caplog
):
    model = af.Collection(
        galaxies=af.Collection(
            galaxy=af.Model(
                ag.Galaxy,
                redshift=0.5,
                bulge=ag.lp.Sersic,
                operated=ag.lp_operated.Gaussian,
                basis=_linear_basis(profile_cls=ag.lp.Gaussian),
            )
        )
    )

    messages = {}

    with caplog.at_level(logging.INFO):
        for name, dataset in (
            ("without", _masked_imaging_without_psf(imaging_7x7)),
            ("with", masked_imaging_7x7),
        ):
            caplog.clear()
            ag.AnalysisImaging(dataset=dataset, use_jax=False).modify_before_fit(
                paths=af.DirectoryPaths(), model=model
            )
            messages[name] = [
                message for message in caplog.messages if "not convolved" in message
            ]

    assert len(messages["without"]) == 1
    assert messages["with"] == []


def test__modify_before_fit__linear_model__allowed_with_a_psf_or_visibilities(
    masked_imaging_7x7, interferometer_7
):
    model = af.Collection(
        galaxies=af.Collection(
            galaxy=af.Model(ag.Galaxy, redshift=0.5, bulge=ag.lp_linear.Sersic)
        )
    )

    for analysis in (
        ag.AnalysisImaging(dataset=masked_imaging_7x7, use_jax=False),
        ag.AnalysisInterferometer(dataset=interferometer_7, use_jax=False),
    ):
        analysis.modify_before_fit(paths=af.DirectoryPaths(), model=model)


def test__modify_before_fit__no_psf__factor_graph_with_a_linear_model_raises(
    imaging_7x7, masked_imaging_7x7
):
    model = af.Collection(
        galaxies=af.Collection(
            galaxy=af.Model(ag.Galaxy, redshift=0.5, bulge=ag.lp_linear.Sersic)
        )
    )

    graph = af.FactorGraphModel(
        *[
            af.AnalysisFactor(
                prior_model=model.copy(),
                analysis=ag.AnalysisImaging(dataset=dataset, use_jax=False),
            )
            for dataset in (
                masked_imaging_7x7,
                _masked_imaging_without_psf(imaging_7x7),
            )
        ],
        use_jax=False,
    )

    with pytest.raises(ag.exc.AnalysisException, match="without a PSF"):
        graph.modify_before_fit(
            paths=af.DirectoryPaths(), model=graph.global_prior_model
        )


# --- a dataset with a noise covariance matrix -----------------------------------------------


def test__modify_before_fit__noise_covariance_matrix__linear_model_raises(
    masked_imaging_covariance_7x7,
):
    # The likelihood raises an `InversionException` for every sample of such a model, which without JAX a search
    # resamples, so the error must come before the fit.

    dataset = masked_imaging_covariance_7x7

    analysis = ag.AnalysisImaging(dataset=dataset, use_jax=False)
    joint = ag.AnalysisImagingJoint(dataset_list=[dataset, dataset], use_jax=False)

    def model_from(profile_cls):
        return af.Collection(
            galaxies=af.Collection(
                galaxy=af.Model(ag.Galaxy, redshift=0.5, bulge=profile_cls)
            )
        )

    model = model_from(ag.lp_linear.Sersic)

    with pytest.raises(ag.exc.AnalysisException, match="noise_covariance_matrix"):
        analysis.modify_before_fit(paths=af.DirectoryPaths(), model=model)

    with pytest.raises(ag.exc.AnalysisException, match="dataset 0.*covariance_matrix"):
        joint.modify_before_fit(
            paths=af.DirectoryPaths(),
            model=af.Collection(datasets=af.Collection(model, model.copy())),
        )

    analysis.modify_before_fit(
        paths=af.DirectoryPaths(), model=model_from(ag.lp.Sersic)
    )
