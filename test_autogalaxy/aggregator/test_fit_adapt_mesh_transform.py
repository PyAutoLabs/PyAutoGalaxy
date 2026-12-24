"""
The image-plane mesh of a pixelization is made in the dataset's own frame, so a fit with a `DatasetModel` must move it
with the data. This holds however the fit finds its mesh: keyed by the galaxy (a fit made by an `Analysis`), or by the
galaxy's path when the galaxies are new objects (a fit reloaded by the aggregator).
"""

from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

import autofit as af
import autogalaxy as ag

from autogalaxy.analysis.analysis.dataset import AnalysisDataset
from autogalaxy.galaxy.plot.adapt_plots import fits_adapt_images

from autogalaxy.aggregator.imaging.fit_imaging import _fit_imaging_from
from autogalaxy.aggregator.interferometer.fit_interferometer import (
    _fit_interferometer_from,
)

SOURCE = "('galaxies', 'source')"

DATASET_MODELS = {
    "offset_and_rotation": ag.DatasetModel(
        grid_offset=(0.13, -0.08), grid_rotation_angle=20.0
    ),
    "linear_map": ag.DatasetModel(
        grid_offset=(0.13, -0.08), grid_linear_map=((1.0, 0.1), (-0.05, -0.9))
    ),
}


def _imaging():
    y, x = np.mgrid[-1.6:1.61:0.2, -1.6:1.61:0.2]
    data = np.exp(-((y - 0.3) ** 2 + (x + 0.2) ** 2) / 0.3)

    return ag.Imaging(
        data=ag.Array2D.no_mask(values=data, pixel_scales=0.2),
        noise_map=ag.Array2D.full(
            fill_value=0.05, shape_native=data.shape, pixel_scales=0.2
        ),
        psf=ag.Convolver.from_gaussian(
            shape_native=(3, 3), sigma=0.2, pixel_scales=0.2, normalize=True
        ),
        over_sample_size_lp=1,
        over_sample_size_pixelization=1,
    ).apply_mask(
        mask=ag.Mask2D.circular(shape_native=data.shape, pixel_scales=0.2, radius=1.4)
    )


def _adapt_images(image):
    mesh_grid = ag.image_mesh.append_with_circle_edge_points(
        image_plane_mesh_grid=ag.image_mesh.Overlay(shape=(6, 6)).image_plane_mesh_grid_from(
            mask=image.mask
        ),
        centre=(0.0, 0.0),
        radius=1.45,
        n_points=10,
    )

    return ag.AdaptImages(
        galaxy_name_image_dict={SOURCE: image},
        galaxy_name_image_plane_mesh_grid_dict={SOURCE: mesh_grid},
    )


def _model(adapt_images, dataset_model):
    pixels = len(adapt_images.galaxy_name_image_plane_mesh_grid_dict[SOURCE])

    pixelization = ag.Pixelization(
        mesh=ag.mesh.Delaunay(pixels=pixels - 10, zeroed_pixels=10),
        regularization=ag.reg.ConstantSplit(coefficient=1.0),
    )

    source = af.Model(ag.Galaxy, redshift=1.0, pixelization=pixelization)

    return af.Collection(
        galaxies=af.Collection(source=source), dataset_model=dataset_model
    )


def _mesh_grid(fit):
    grid = fit.galaxies_to_inversion.image_plane_mesh_grid_list[0]

    return np.asarray(grid.array)


def _imaging_fit_from(dataset_model):
    """An imaging fit as a search makes it, with the model and adapt images it was made from."""
    dataset = _imaging()
    adapt_images = _adapt_images(image=dataset.data)
    model = _model(adapt_images=adapt_images, dataset_model=dataset_model)

    fit = ag.AnalysisImaging(
        dataset=dataset, adapt_images=adapt_images, use_jax=False
    ).fit_from(instance=model.instance_from_prior_medians())

    return fit, model, adapt_images


def _saved_fit_from(model, adapt_images, output_path, **values):
    """A `Fit` stand-in which loads the adapt image files a search writes, and the `values` input."""
    fits_adapt_images(adapt_images=adapt_images, output_path=output_path)

    for name in ("adapt_images", "adapt_image_plane_mesh_grids"):
        values[name] = fits.open(output_path / f"{name}.fits")

    return SimpleNamespace(
        children=[],
        model=model,
        instance=model.instance_from_prior_medians(),
        value=lambda name: values.get(name),
    )


@pytest.mark.parametrize("name", DATASET_MODELS)
def test__imaging__mesh_moved_with_the_data__live_and_reloaded(
    name, monkeypatch, tmp_path
):
    dataset_model = DATASET_MODELS[name]

    fit, model, adapt_images = _imaging_fit_from(dataset_model=dataset_model)

    mesh_grid = adapt_images.galaxy_name_image_plane_mesh_grid_dict[SOURCE]
    expected = np.asarray(dataset_model.transformed_grid_from(mesh_grid).array)

    assert np.abs(expected - np.asarray(mesh_grid.array)).max() > 0.1
    assert _mesh_grid(fit) == pytest.approx(expected, abs=1.0e-12)

    hdu_lists = []

    monkeypatch.setattr(
        AnalysisDataset,
        "_save_dataset_fits",
        staticmethod(lambda paths, hdu_list: hdu_lists.append(hdu_list)),
    )
    ag.AnalysisImaging(dataset=_imaging(), use_jax=False).save_attributes(
        paths=SimpleNamespace(save_json=lambda **kwargs: None)
    )

    fit_reloaded = _fit_imaging_from(
        fit=_saved_fit_from(model, adapt_images, tmp_path, dataset=hdu_lists[0])
    )[0]

    assert _mesh_grid(fit_reloaded) == pytest.approx(expected, abs=1.0e-12)
    assert fit_reloaded.log_evidence == pytest.approx(fit.log_evidence, rel=1.0e-8)


@pytest.mark.parametrize("name", DATASET_MODELS)
def test__interferometer__mesh_moved_with_the_data__galaxies_are_new_objects(
    name, interferometer_7
):
    dataset_model = DATASET_MODELS[name]

    image = ag.Array2D.ones(
        shape_native=interferometer_7.real_space_mask.shape_native,
        pixel_scales=interferometer_7.real_space_mask.pixel_scales,
    ).apply_mask(mask=interferometer_7.real_space_mask)

    adapt_images = _adapt_images(image=image)
    model = _model(adapt_images=adapt_images, dataset_model=dataset_model)
    instance = model.instance_from_prior_medians()
    new_instance = model.instance_from_prior_medians()
    galaxies = ag.Galaxies(galaxies=list(instance.galaxies))
    adapt_images = adapt_images.updated_via_instance_from(
        instance=instance, dataset_model=dataset_model, galaxies=galaxies
    )

    fit = ag.FitInterferometer(
        dataset=interferometer_7,
        galaxies=galaxies,
        dataset_model=dataset_model,
        adapt_images=adapt_images,
    )
    fit_new_galaxies = ag.FitInterferometer(
        dataset=interferometer_7,
        galaxies=ag.Galaxies(galaxies=list(new_instance.galaxies)),
        dataset_model=dataset_model,
        adapt_images=adapt_images,
    )

    expected = np.asarray(
        dataset_model.transformed_grid_from(
            adapt_images.galaxy_name_image_plane_mesh_grid_dict[SOURCE]
        ).array
    )

    assert _mesh_grid(fit) == pytest.approx(expected, abs=1.0e-12)
    assert _mesh_grid(fit_new_galaxies) == pytest.approx(expected, abs=1.0e-12)
    assert fit_new_galaxies.log_evidence == pytest.approx(fit.log_evidence, rel=1.0e-8)


@pytest.mark.parametrize("name", DATASET_MODELS)
def test__interferometer__live_fit_equals_direct_and_reloaded(
    name, interferometer_7, monkeypatch, tmp_path
):
    dataset_model = DATASET_MODELS[name]

    image = ag.Array2D.ones(
        shape_native=interferometer_7.real_space_mask.shape_native,
        pixel_scales=interferometer_7.real_space_mask.pixel_scales,
    ).apply_mask(mask=interferometer_7.real_space_mask)

    adapt_images = _adapt_images(image=image)
    model = _model(adapt_images=adapt_images, dataset_model=dataset_model)
    analysis = ag.AnalysisInterferometer(
        dataset=interferometer_7, adapt_images=adapt_images, use_jax=False
    )

    fit = analysis.fit_from(instance=model.instance_from_prior_medians())

    expected = np.asarray(
        dataset_model.transformed_grid_from(
            adapt_images.galaxy_name_image_plane_mesh_grid_dict[SOURCE]
        ).array
    )

    assert _mesh_grid(fit) == pytest.approx(expected, abs=1.0e-12)

    new_instance = model.instance_from_prior_medians()
    galaxies = list(new_instance.galaxies)

    fit_direct = ag.FitInterferometer(
        dataset=interferometer_7,
        galaxies=galaxies,
        dataset_model=dataset_model,
        adapt_images=adapt_images.updated_via_instance_from(
            instance=new_instance, dataset_model=dataset_model, galaxies=galaxies
        ),
    )

    assert fit.log_evidence == pytest.approx(fit_direct.log_evidence, rel=1.0e-8)

    hdu_lists = []

    monkeypatch.setattr(
        AnalysisDataset,
        "_save_dataset_fits",
        staticmethod(lambda paths, hdu_list: hdu_lists.append(hdu_list)),
    )
    ag.AnalysisInterferometer(dataset=interferometer_7, use_jax=False).save_attributes(
        paths=SimpleNamespace(save_json=lambda *args, **kwargs: None)
    )

    fit_reloaded = _fit_interferometer_from(
        fit=_saved_fit_from(
            model,
            adapt_images,
            tmp_path,
            dataset=hdu_lists[0],
            transformer_class=ag.TransformerDFT,
        )
    )[0]

    assert _mesh_grid(fit_reloaded) == pytest.approx(expected, abs=1.0e-12)
    assert fit_reloaded.log_evidence == pytest.approx(fit.log_evidence, rel=1.0e-8)
