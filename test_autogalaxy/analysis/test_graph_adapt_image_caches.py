"""
Each dataset of a multi-dataset (`FactorGraphModel`) fit has its own cache of the adapt images it passes to the next
search. Every dataset's result has the same `paths`, and the cache was one file in the fit's `files/`, so datasets
with equal masks received the images of whichever was computed first. The fits are real, with real output; the cached
images are compared with images computed from the same result without paths (never cached).

`test_autolens/analysis/test_graph_result_caches.py` covers the same with lens models and multiple image positions.
"""
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pytest

from autonerves import conf

import autofit as af
import autogalaxy as ag


@pytest.fixture(autouse=True)
def no_figures(monkeypatch):
    monkeypatch.setenv("PYAUTO_SKIP_VISUALIZATION", "1")


def _dataset(intensity, pixel_scale=0.2, noise=0.05, offset=(0.0, 0.0), angle=0.0, seed=1):
    mask = ag.Mask2D.circular(shape_native=(15, 15), pixel_scales=pixel_scale, radius=6 * pixel_scale)
    grid = ag.DatasetModel(grid_offset=offset, grid_rotation_angle=angle).transformed_grid_from(
        ag.Grid2D.from_mask(mask)
    )
    bulge = ag.lp.Gaussian(centre=(0.1, 0.0), ell_comps=(0.2, 0.0), intensity=intensity, sigma=0.4)
    image = np.asarray(bulge.image_2d_from(grid=grid).array)
    image = image + np.random.default_rng(seed).normal(0.0, noise, image.shape)
    return ag.Imaging(
        data=ag.Array2D(values=image, mask=mask),
        noise_map=ag.Array2D(values=np.full(image.shape, noise), mask=mask),
        psf=ag.Convolver.from_gaussian(shape_native=(3, 3), pixel_scales=pixel_scale, sigma=0.5 * pixel_scale),
        over_sample_size_lp=1,
        over_sample_size_pixelization=1,
    ), dict(intensity=intensity, offset=offset, angle=angle)


# Two exposures of one band, dithered, and two bands beside them: one with their mask, one with its own pixel scale.
def _datasets():
    return [
        _dataset(1.0),
        _dataset(1.0, noise=0.1, offset=(0.07, -0.05), angle=25.0, seed=2),
        _dataset(5.0, seed=3),
        _dataset(3.0, pixel_scale=0.3, seed=4),
    ]


def _fit(name, datasets, remove_files):
    factors = []
    for dataset, info in datasets:
        bulge = af.Model(ag.lp.Gaussian, centre=(0.1, 0.0), ell_comps=(0.2, 0.0), sigma=0.4)
        bulge.intensity = af.UniformPrior(
            lower_limit=0.95 * info["intensity"], upper_limit=1.05 * info["intensity"]
        )
        model = af.Collection(
            galaxies=af.Collection(galaxy=af.Model(ag.Galaxy, redshift=0.5, bulge=bulge)),
            dataset_model=af.Model(
                ag.DatasetModel, grid_offset=info["offset"], grid_rotation_angle=info["angle"]
            ),
        )
        factors.append(
            af.AnalysisFactor(prior_model=model, analysis=ag.AnalysisImaging(dataset=dataset, use_jax=False))
        )
    graph = af.FactorGraphModel(*factors)
    search = af.Drawer(name=name, path_prefix="graph_adapt_images", total_draws=3)
    search.paths.remove_files = remove_files
    return search.fit(model=graph.global_prior_model, analysis=graph)


@pytest.mark.parametrize("remove_files", [False, True])
def test__every_dataset_gets_its_own_adapt_images(remove_files, monkeypatch):
    name = f"remove_files_{remove_files}"
    shutil.rmtree(Path(conf.instance.output_path) / "graph_adapt_images" / name, ignore_errors=True)
    datasets = _datasets()

    def _images(result):
        return ag.galaxy_name_image_dict_via_result_from(result=result, use_model_images=True)

    def _check(result):
        for child, values, (dataset, _) in zip(result, expected, datasets):
            (image,), (value,) = _images(child).values(), values.values()
            assert np.asarray(image.array) == pytest.approx(np.asarray(value.array), rel=1.0e-10, abs=1.0e-12)
            # On the dataset's own grid: the model image of a dithered exposure had its offset grid's origin.
            assert image.mask.origin == dataset.mask.origin
            assert image.mask.pixel_scales == dataset.mask.pixel_scales
            assert np.array_equal(np.asarray(image.mask), np.asarray(dataset.mask))

    result = _fit(name, datasets, remove_files)
    expected = [
        _images(type(child)(samples_summary=child.samples_summary, paths=None, analysis=child.analysis))
        for child in result
    ]

    _check(result)  # computes, and caches
    _check(result)  # reads
    resumed = _fit(name, datasets, remove_files)
    _check(resumed)

    file_name = "galaxy_images_model.fits"
    output_path = Path(resumed.paths.output_path)
    if remove_files:
        assert not output_path.exists()
        with zipfile.ZipFile(f"{output_path}.zip") as f:
            names = f.namelist()
    else:
        names = [path.relative_to(output_path).as_posix() for path in output_path.rglob("*")]

    assert f"files/{file_name}" not in names
    for index in range(len(datasets)):
        assert f"analyses/analysis_{index}/files/{file_name}" in names

    # Read, from the zip under `remove_files`, not computed again.
    def _raise(self):
        raise AssertionError("computed again: the cache was not read")

    monkeypatch.setattr(type(resumed[0]), "path_galaxy_tuples", property(_raise))
    _check(resumed)
    assert output_path.exists() is not remove_files
