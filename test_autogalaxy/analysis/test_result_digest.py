"""
The digest a cache file stores, of everything the images and positions computed from a fit depend on
(`result_digest_from`): the same for the same data however they are stored, and another one for anything else.
"""
import gc
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import autofit as af
import autogalaxy as ag

from autogalaxy.analysis import result_digest
from autogalaxy.analysis.result_digest import dataset_digest_from, result_digest_from


def _mask(pixel_scale=0.1, origin=(0.0, 0.0)):
    return ag.Mask2D.circular(shape_native=(9, 9), pixel_scales=pixel_scale, radius=3.1 * pixel_scale, origin=origin)


def _imaging(mask=None, data=None, dtype=float, psf_sigma=0.1, scale=1.0, noise=0.1, over_sample_size_lp=1):
    mask = mask if mask is not None else _mask()
    data = data if data is not None else np.random.default_rng(1).normal(size=mask.pixels_in_mask)
    return ag.Imaging(
        data=ag.Array2D(values=(scale * data).astype(dtype), mask=mask),
        noise_map=ag.Array2D(values=np.full(mask.pixels_in_mask, scale * noise).astype(dtype), mask=mask),
        psf=ag.Convolver.from_gaussian(shape_native=(3, 3), pixel_scales=0.1, sigma=psf_sigma),
        over_sample_size_lp=over_sample_size_lp,
    )


def _interferometer(uv_scale=1.0, noise=0.1, total=20, dtype=complex):
    rng = np.random.default_rng(1)
    return ag.Interferometer(
        data=ag.Visibilities((rng.normal(size=total) + 1j * rng.normal(size=total)).astype(dtype)),
        noise_map=ag.VisibilitiesNoiseMap(np.full(total, noise + 1j * noise)),
        uv_wavelengths=uv_scale * rng.normal(size=(total, 2)) * 1.0e5,
        real_space_mask=_mask(),
        transformer_class=ag.TransformerDFT,
    )


def test__dataset__same_values_however_stored():
    digest = dataset_digest_from(_imaging())

    for dtype in ("<f8", ">f8", "<f4", ">f4"):
        assert dataset_digest_from(_imaging(dtype=dtype)) == digest

    assert dataset_digest_from(_interferometer(dtype=np.complex64)) == dataset_digest_from(_interferometer())

    # A mask applied again, which normalizes the PSF again.
    dataset = _imaging()
    assert dataset_digest_from(dataset.apply_mask(mask=dataset.mask)) == digest

    # Tiny units neither vanish nor lose their precision.
    tiny = [dataset_digest_from(_imaging(scale=scale, dtype=float)) for scale in (1.0e-60, 1.1e-60)]
    assert len({digest, *tiny}) == 3


def test__dataset__anything_that_differs():
    mask = _mask()
    data = np.random.default_rng(1).normal(size=mask.pixels_in_mask)
    changed = data.copy()
    changed[3] += 1.0e-4

    datasets = [
        _imaging(),
        _imaging(data=changed),
        _imaging(data=data[::-1]),
        _imaging(noise=0.2),
        _imaging(psf_sigma=0.11),
        _imaging(over_sample_size_lp=2),
        _imaging(mask=_mask(pixel_scale=0.2)),
        _imaging(mask=_mask(origin=(0.0, 0.05))),
        _interferometer(),
        _interferometer(uv_scale=1.01),
        _interferometer(noise=0.2),
    ]
    assert len({dataset_digest_from(dataset) for dataset in datasets}) == len(datasets)


def test__dataset__same_in_another_process():
    code = (
        "from test_autogalaxy.analysis.test_result_digest import _imaging, dataset_digest_from; "
        "print(dataset_digest_from(_imaging()))"
    )
    output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert output.split()[-1] == dataset_digest_from(_imaging())


def test__large_dataset__computed_once_until_an_array_is_replaced(monkeypatch):
    dataset = _interferometer()
    digest = dataset_digest_from(dataset)
    # A small one is not kept, so changing it in place is seen.
    assert result_digest._KEPT_DIGESTS == {}

    monkeypatch.setattr(result_digest, "_KEEP_DIGEST_BYTES", 1)
    assert dataset_digest_from(dataset) == digest
    assert len(result_digest._KEPT_DIGESTS) == 1

    with monkeypatch.context() as context:
        context.setattr(result_digest, "_digest_of", None)
        assert dataset_digest_from(dataset) == digest

    dataset.noise_map = _interferometer(noise=0.2).noise_map
    assert dataset_digest_from(dataset) == dataset_digest_from(_interferometer(noise=0.2)) != digest

    # Nothing outlives the dataset.
    del dataset
    gc.collect()
    assert result_digest._KEPT_DIGESTS == {}


def _result(dataset=None, intensity=1.0, adapt_images=None, settings=None, redshift=0.5, **attributes):
    instance = af.ModelInstance(
        {
            "galaxies": af.ModelInstance(
                {"galaxy": ag.Galaxy(redshift=redshift, bulge=ag.lp.Sersic(intensity=intensity))}
            )
        }
    )
    analysis = ag.AnalysisImaging(
        dataset=dataset if dataset is not None else _imaging(),
        adapt_images=adapt_images,
        settings=settings,
        use_jax=False,
    )
    for name, value in attributes.items():
        setattr(analysis, name, value)
    return SimpleNamespace(analysis=analysis, instance=instance)


def test__result__what_its_values_depend_on():
    image = _imaging().data
    digests = [
        result_digest_from(result)
        for result in (
            _result(),
            _result(intensity=1.001),
            _result(redshift=0.6),
            _result(dataset=_imaging(noise=0.2)),
            _result(adapt_images=ag.AdaptImages(galaxy_name_image_dict={"a": image})),
            _result(adapt_images=ag.AdaptImages(galaxy_name_image_dict={"a": 2.0 * image})),
            _result(settings=ag.Settings(use_border_relocator=False)),
            _result(settings=ag.Settings(use_border_relocator=True)),
            _result(dataset_list=[_imaging(), _imaging(noise=0.2)], reference_index=0),
            _result(dataset_list=[_imaging(noise=0.2), _imaging()], reference_index=0),
            _result(dataset_list=[_imaging(), _imaging(noise=0.2)], reference_index=1),
        )
    ]
    # The default of the settings above is one of the two.
    assert len(set(digests)) == len(digests) - 1
    assert result_digest_from(_result()) == digests[0]
    assert result_digest_from(_result(), precision=0.1) != digests[0]


def test__result__unchanged_by_using_it():
    result = _result()
    digest = result_digest_from(result)
    galaxy = result.instance.galaxies.galaxy
    galaxy.image_2d_from(grid=result.analysis.dataset.grids.lp)
    result.analysis.fit_from(instance=result.instance).figure_of_merit
    assert result_digest_from(result) == digest


def test__result__that_cannot_be_digested():
    class Unreadable:
        def __getattribute__(self, name):
            raise RuntimeError("no")

    assert result_digest_from(_result(adapt_images=None, reference_index=Unreadable())) is None
