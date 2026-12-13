"""
Typed row-order writers (PyAutoArray#742).

Every PyAutoGalaxy image and mask writer declares its row order, so the ``PYROWS = 'NATIVE'`` card is written exactly
where the library knows the rows are in its own order: an array or mask loaded with ``orientation="native"`` from
another tool's file (no card) is written without it, and a later ``orientation="north_up"`` load of the copy then
resolves it like the original. Library-built arrays keep the card.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

import autoarray as aa
import autogalaxy as ag

from autoarray.structures.arrays.orientation import rows_native_from
from autogalaxy.aggregator.imaging.imaging import _imaging_from
from autogalaxy.analysis.analysis.dataset import AnalysisDataset

ROWS_KEY = "PYROWS"
PIXEL_SCALE = 0.1
SHAPE = (9, 11)


def _has_card(header) -> bool:
    return ROWS_KEY in header


def _write(path, values):
    """A FITS file as another tool writes it: no PYROWS card."""
    fits.PrimaryHDU(values).writeto(path, overwrite=True)


@pytest.fixture(name="external_files")
def make_external_files(tmp_path):
    """
    Data, noise-map, PSF and an off-centre asymmetric mask in standard disk order, written without the card. The
    data has a bright pixel with a fainter neighbour on the next disk row, so nothing is symmetric.
    """
    ny, nx = SHAPE
    data = 1.0 + 0.01 * np.arange(ny * nx, dtype=float).reshape(SHAPE)
    data[2, 7] = 100.0
    data[3, 7] = 50.0
    noise_map = 1.0 + 0.1 * np.arange(ny * nx, dtype=float).reshape(SHAPE)

    psf = np.full((3, 3), 0.01)
    psf[1, 1] = 1.0
    psf[2, 1] = 0.5

    mask = np.ones(SHAPE)
    mask[1:4, 6:8] = 0.0  # off-centre, asymmetric box around the bright pixel

    path = tmp_path / "external"
    path.mkdir()
    _write(path / "data.fits", data)
    _write(path / "noise_map.fits", noise_map)
    _write(path / "psf.fits", psf)
    _write(path / "mask.fits", mask)

    return path


def _load(path, orientation="native"):
    dataset = ag.Imaging.from_fits(
        data_path=path / "data.fits",
        noise_map_path=path / "noise_map.fits",
        psf_path=path / "psf.fits",
        pixel_scales=PIXEL_SCALE,
        orientation=orientation,
    )
    mask = ag.Mask2D.from_fits(
        file_path=path / "mask.fits", pixel_scales=PIXEL_SCALE, orientation=orientation
    )
    return dataset.apply_mask(mask=mask)


def _dataset_hdu_list_from(dataset, monkeypatch):
    """The `dataset.fits` HDU list `AnalysisImaging.save_attributes` writes for `dataset`."""
    captured = []

    monkeypatch.setattr(
        AnalysisDataset,
        "_save_dataset_fits",
        staticmethod(lambda paths, hdu_list: captured.append(hdu_list)),
    )

    analysis = ag.AnalysisImaging(dataset=dataset, use_jax=False)
    analysis.save_attributes(paths=SimpleNamespace(save_json=lambda **kwargs: None))

    monkeypatch.undo()

    return captured[0]


def _fake_fit(values):
    return SimpleNamespace(children=[], value=lambda name: values.get(name))


def test__save_attributes__external_dataset_writes_no_card_and_reloads_north_up_registered(
    external_files, tmp_path, monkeypatch
):
    masked = _load(external_files)

    hdu_list = _dataset_hdu_list_from(masked, monkeypatch)

    # mask, data, noise_map, psf, over_sample_size_lp, over_sample_size_pixelization
    assert [_has_card(hdu.header) for hdu in hdu_list] == [False] * 6

    # The aggregator reload keeps each extension's provenance, so a re-export still writes no card.
    (reloaded,) = _imaging_from(fit=_fake_fit({"dataset": hdu_list}))

    assert rows_native_from(reloaded.data) is False
    assert rows_native_from(reloaded.noise_map) is False
    assert rows_native_from(reloaded.psf.kernel) is False
    assert rows_native_from(reloaded.mask) is False

    hdu_list_again = _dataset_hdu_list_from(reloaded, monkeypatch)
    assert [_has_card(hdu.header) for hdu in hdu_list_again] == [False] * 6

    # A north-up load of the written file resolves it like the original: data, noise, PSF and mask registered.
    hdu_list.writeto(tmp_path / "dataset.fits")

    north_up = ag.Imaging.from_fits(
        data_path=tmp_path / "dataset.fits",
        data_hdu=1,
        noise_map_path=tmp_path / "dataset.fits",
        noise_map_hdu=2,
        psf_path=tmp_path / "dataset.fits",
        psf_hdu=3,
        pixel_scales=PIXEL_SCALE,
        orientation="north_up",
        check_noise_map=False,
    )
    north_up_mask = ag.Mask2D.from_fits(
        file_path=tmp_path / "dataset.fits",
        hdu=0,
        pixel_scales=PIXEL_SCALE,
        orientation="north_up",
    )
    # Every HDU flips together (the test config zooms the written arrays onto the mask, so compare with what was
    # written rather than the original files).
    for hdu, array in ((1, north_up.data), (2, north_up.noise_map), (3, north_up.psf.kernel)):
        assert np.asarray(array.native.array) == pytest.approx(
            np.asarray(hdu_list[hdu].data, dtype=float)[::-1]
        )
    assert (np.asarray(north_up_mask) == (np.asarray(hdu_list[0].data)[::-1] == 1.0)).all()

    # Registered: the off-centre asymmetric mask still unmasks the bright pixel and its neighbour, now one row
    # above it (+y), as on the sky.
    north_up = north_up.apply_mask(mask=north_up_mask)
    native = np.asarray(north_up.data.native.array)
    iy, ix = np.unravel_index(np.argmax(native), native.shape)
    assert native[iy, ix] == 100.0
    assert native[iy - 1, ix] == 50.0
    assert not north_up_mask[iy, ix] and not north_up_mask[iy - 1, ix]


def test__save_attributes__library_dataset_keeps_the_card(masked_imaging_7x7, monkeypatch):
    hdu_list = _dataset_hdu_list_from(masked_imaging_7x7, monkeypatch)

    assert [_has_card(hdu.header) for hdu in hdu_list] == [True] * 6

    (reloaded,) = _imaging_from(fit=_fake_fit({"dataset": hdu_list}))

    assert rows_native_from(reloaded.data) is True
    assert rows_native_from(reloaded.mask) is True


def test__save_attributes__mixed_bundle__each_component_declares_its_own_order(
    external_files, monkeypatch
):
    external = _load(external_files)

    library_psf = ag.Array2D.no_mask(
        values=np.asarray(external.psf.kernel.native.array), pixel_scales=PIXEL_SCALE
    )

    dataset = ag.Imaging(
        data=external.data,
        noise_map=external.noise_map,
        psf=ag.Convolver(kernel=library_psf),
        check_noise_map=False,
    )

    hdu_list = _dataset_hdu_list_from(dataset, monkeypatch)

    # mask, data, noise_map, psf (library), over-sampling (follow the data)
    assert [_has_card(hdu.header) for hdu in hdu_list] == [
        False,
        False,
        False,
        True,
        False,
        False,
    ]


def test__fits_array__declares_the_arrays_own_order(external_files, tmp_path):
    external = ag.Array2D.from_fits(
        file_path=external_files / "data.fits", pixel_scales=PIXEL_SCALE,
        orientation="native",
    )
    external_mask = ag.Mask2D.from_fits(
        file_path=external_files / "mask.fits", pixel_scales=PIXEL_SCALE,
        orientation="native",
    )
    library = ag.Array2D.no_mask(
        values=np.asarray(external.native.array), pixel_scales=PIXEL_SCALE
    )

    from autogalaxy.plot import fits_array as aplt_fits_array

    aplt_fits_array(array=external, file_path=tmp_path / "external.fits")
    aplt_fits_array(array=external_mask, file_path=tmp_path / "external_mask.fits")
    aplt_fits_array(array=library, file_path=tmp_path / "library.fits")
    aplt_fits_array(array=np.ones((2, 2)), file_path=tmp_path / "plain.fits")

    for name, card in (
        ("external", False),
        ("external_mask", False),
        ("library", True),
        ("plain", True),
    ):
        with fits.open(tmp_path / f"{name}.fits") as hdu_list:
            assert _has_card(hdu_list[0].header) is card

    north_up = ag.Array2D.from_fits(
        file_path=tmp_path / "external.fits",
        pixel_scales=PIXEL_SCALE,
        orientation="north_up",
    )
    expected = ag.Array2D.from_fits(
        file_path=external_files / "data.fits",
        pixel_scales=PIXEL_SCALE,
        orientation="north_up",
    )
    assert np.asarray(north_up.native.array) == pytest.approx(
        np.asarray(expected.native.array)
    )


def test__fit_plots__derived_images_follow_the_data_grid(external_files, tmp_path):
    from autogalaxy.imaging.plot.fit_imaging_plots import (
        fits_fit,
        fits_galaxy_images,
        fits_model_galaxy_images,
    )

    galaxies = [ag.Galaxy(redshift=0.5, light=ag.lp.Sersic(intensity=1.0))]

    for name, dataset, card in (
        ("external", _load(external_files), False),
        (
            "library",
            _load(external_files, orientation="north_up"),
            True,
        ),
    ):
        fit = ag.FitImaging(dataset=dataset, galaxies=galaxies)

        out = tmp_path / f"fit_{name}"
        out.mkdir()

        fits_fit(fit=fit, output_path=out)
        fits_galaxy_images(fit=fit, output_path=out)
        fits_model_galaxy_images(fit=fit, output_path=out)

        for file_name in ("fit", "galaxy_images", "model_galaxy_images"):
            with fits.open(out / f"{file_name}.fits") as hdu_list:
                assert [_has_card(hdu.header) for hdu in hdu_list] == [card] * len(
                    hdu_list
                )


def test__ellipse_plotter__dataset_fits_declares_each_components_order(
    external_files, tmp_path
):
    from autogalaxy.ellipse.model.plotter import PlotterEllipse

    PlotterEllipse(image_path=tmp_path).imaging(dataset=_load(external_files))

    with fits.open(tmp_path / "dataset.fits") as hdu_list:
        assert [_has_card(hdu.header) for hdu in hdu_list] == [False, False, False]


class _StubCachePaths:
    def __init__(self, files_path):
        self._files_path = files_path

    def preserve_in_zip(self, file_path):
        pass


class _StubResult:
    """A result whose analysis dataset has a given row order; raises if the cache is bypassed when poisoned."""

    def __init__(self, files_path, image_dict, dataset, poisoned=False):
        self.paths = _StubCachePaths(files_path)
        self._image_dict = image_dict
        self._poisoned = poisoned
        self.analysis = SimpleNamespace(dataset=dataset)
        self.mask = dataset.mask

    @property
    def path_galaxy_tuples(self):
        return [(name, None) for name in self._image_dict]

    @property
    def subtracted_signal_to_noise_map_galaxy_dict(self):
        if self._poisoned:
            raise AssertionError("recompute path taken -- the cache should have been loaded")
        return self._image_dict


def test__adapt_image_cache__provenance_stored_restored_and_conflicts_miss(tmp_path):
    """
    Review finding 5: the same mask on data loaded in the other row order must not reuse a cached image (a hit
    would relabel its pixels), and a hit restores the provenance the entry was written with.
    """
    from autogalaxy.analysis.adapt_images.adapt_images import (
        galaxy_name_image_dict_via_result_from,
    )
    from autogalaxy.galaxy.plot.adapt_plots import fits_adapt_images

    # The mask of the existing cache tests (it keeps its shape under the test config's zoomed FITS output), with
    # data loaded "native" from a card-less file.
    fits.PrimaryHDU(np.arange(49.0).reshape(7, 7) + 1.0).writeto(tmp_path / "data_7x7.fits")
    mask = ag.Mask2D.circular(shape_native=(7, 7), pixel_scales=PIXEL_SCALE, radius=0.3)

    external_data = ag.Array2D.from_fits(
        file_path=tmp_path / "data_7x7.fits", pixel_scales=PIXEL_SCALE,
        orientation="native",
    ).apply_mask(mask=mask)
    external = SimpleNamespace(data=external_data, mask=mask)
    assert rows_native_from(external.data) is False

    # The same mask, on data whose rows were resolved instead.
    resolved = SimpleNamespace(
        data=ag.Array2D(
            values=external_data.native,
            mask=mask,
            header=ag.Header(header_hdu_obj={}, sky_frame="north_up"),
        ),
        mask=mask,
    )
    assert rows_native_from(resolved.data) is True

    # A library-computed, asymmetric image, with no header of their own.
    image = ag.Array2D(
        values=np.arange(mask.pixels_in_mask, dtype=float) + 1.0,
        mask=mask,
    )
    image_dict = {"('galaxies', 'source')": image}

    files_path = tmp_path / "files"
    files_path.mkdir()
    cache_path = files_path / "galaxy_images_snr.fits"

    # Cold: the computed images take the external data's provenance, and the cache records it.
    cold = galaxy_name_image_dict_via_result_from(
        result=_StubResult(files_path, image_dict, dataset=external)
    )
    assert rows_native_from(cold["('galaxies', 'source')"]) is False
    # The result's own array is not modified.
    assert rows_native_from(image) is True

    with fits.open(cache_path) as hdu_list:
        # The mask HDU is a library-built mask; the image HDU follows the data.
        assert [_has_card(hdu.header) for hdu in hdu_list] == [True, False]

    # Warm: the cache is hit and the provenance restored.
    warm = galaxy_name_image_dict_via_result_from(
        result=_StubResult(files_path, image_dict, dataset=external, poisoned=True)
    )
    assert rows_native_from(warm["('galaxies', 'source')"]) is False
    assert np.asarray(warm["('galaxies', 'source')"].array) == pytest.approx(
        np.asarray(cold["('galaxies', 'source')"].array)
    )

    # Written out by the adapt plotter, the images carry no card.
    adapt_images = ag.AdaptImages(galaxy_name_image_dict=warm)
    fits_adapt_images(adapt_images=adapt_images, output_path=tmp_path)
    with fits.open(tmp_path / "adapt_images.fits") as hdu_list:
        assert [_has_card(hdu.header) for hdu in hdu_list] == [True, False]

    # Conflicting provenance with an identical mask: a miss, so the images are recomputed.
    with pytest.raises(AssertionError):
        galaxy_name_image_dict_via_result_from(
            result=_StubResult(files_path, image_dict, dataset=resolved, poisoned=True)
        )

    # The recompute overwrites the entry with the new provenance, which then hits.
    recomputed = galaxy_name_image_dict_via_result_from(
        result=_StubResult(files_path, image_dict, dataset=resolved)
    )
    assert rows_native_from(recomputed["('galaxies', 'source')"]) is True

    with fits.open(cache_path) as hdu_list:
        assert [_has_card(hdu.header) for hdu in hdu_list[1:]] == [True]

    warm_resolved = galaxy_name_image_dict_via_result_from(
        result=_StubResult(files_path, image_dict, dataset=resolved, poisoned=True)
    )
    assert rows_native_from(warm_resolved["('galaxies', 'source')"]) is True


def _external_7x7(tmp_path):
    """Card-less 7x7 data and a card-less copy of the cache tests' circular mask, both loaded "native"."""
    library_mask = ag.Mask2D.circular(shape_native=(7, 7), pixel_scales=PIXEL_SCALE, radius=0.3)

    fits.PrimaryHDU(np.arange(49.0).reshape(7, 7) + 1.0).writeto(tmp_path / "data_7x7.fits")
    fits.PrimaryHDU(np.asarray(library_mask).astype(float)).writeto(tmp_path / "mask_7x7.fits")

    external_mask = ag.Mask2D.from_fits(file_path=tmp_path / "mask_7x7.fits", pixel_scales=PIXEL_SCALE, orientation="native")
    assert external_mask.rows_native is False

    return library_mask, external_mask


def test__adapt_images_from_result__soft_maps_follow_the_data_cold_and_warm(tmp_path):
    """
    Review 2 finding 2: ``AdaptImages.from_result`` turns the S/N maps into soft maps, which must keep the S/N maps'
    row provenance, so ``fits_adapt_images`` writes no card for card-less external data, cold and warm.
    """
    from autogalaxy.galaxy.plot.adapt_plots import fits_adapt_images

    library_mask, _ = _external_7x7(tmp_path)

    external_data = ag.Array2D.from_fits(
        file_path=tmp_path / "data_7x7.fits", pixel_scales=PIXEL_SCALE,
        orientation="native",
    ).apply_mask(mask=library_mask)
    library_data = ag.Array2D(values=external_data.native, mask=library_mask)

    image = ag.Array2D(
        values=np.arange(library_mask.pixels_in_mask, dtype=float) + 1.0,
        mask=library_mask,
    )
    image_dict = {"('galaxies', 'source')": image}

    for name, data, card in (("external", external_data, False), ("library", library_data, True)):
        dataset = SimpleNamespace(data=data, mask=library_mask)
        assert rows_native_from(dataset.data) is card

        files_path = tmp_path / name / "files"
        files_path.mkdir(parents=True)

        for run, poisoned in (("cold", False), ("warm", True)):
            adapt_images = ag.AdaptImages.from_result(
                result=_StubResult(files_path, image_dict, dataset=dataset, poisoned=poisoned)
            )

            assert rows_native_from(adapt_images.galaxy_name_image_dict["('galaxies', 'source')"]) is card

            out = tmp_path / name / run
            out.mkdir()
            fits_adapt_images(adapt_images=adapt_images, output_path=out)

            with fits.open(out / "adapt_images.fits") as hdu_list:
                # The mask HDU is the library-built mask; the soft map follows the data.
                assert [_has_card(hdu.header) for hdu in hdu_list] == [True, card]


def test__adapt_image_cache__mask_provenance_restored_and_conflicts_miss(tmp_path):
    """
    Review 2 finding 3: a cache hit restores the cached mask's row provenance from HDU 0 instead of the Mask2D
    default, and an equal-valued mask with the other provenance is a miss.
    """
    from autogalaxy.analysis.adapt_images.adapt_images import (
        galaxy_name_image_dict_via_result_from,
    )
    from autogalaxy.galaxy.plot.adapt_plots import fits_adapt_images

    library_mask, external_mask = _external_7x7(tmp_path)

    external_data = ag.Array2D.from_fits(
        file_path=tmp_path / "data_7x7.fits", pixel_scales=PIXEL_SCALE,
        orientation="native",
    ).apply_mask(mask=external_mask)
    external = SimpleNamespace(data=external_data, mask=external_mask)

    image = ag.Array2D(
        values=np.arange(external_mask.pixels_in_mask, dtype=float) + 1.0,
        mask=external_mask,
    )
    image_dict = {"('galaxies', 'source')": image}

    files_path = tmp_path / "files"
    files_path.mkdir()
    cache_path = files_path / "galaxy_images_snr.fits"

    galaxy_name_image_dict_via_result_from(result=_StubResult(files_path, image_dict, dataset=external))

    with fits.open(cache_path) as hdu_list:
        assert [_has_card(hdu.header) for hdu in hdu_list] == [False, False]

    # Warm: the hit keeps the card-less mask, so a re-write still has no card.
    warm = galaxy_name_image_dict_via_result_from(
        result=_StubResult(files_path, image_dict, dataset=external, poisoned=True)
    )
    assert warm["('galaxies', 'source')"].mask.rows_native is False

    fits_adapt_images(adapt_images=ag.AdaptImages(galaxy_name_image_dict=warm), output_path=tmp_path)
    with fits.open(tmp_path / "adapt_images.fits") as hdu_list:
        assert [_has_card(hdu.header) for hdu in hdu_list] == [False, False]

    # The same pixels as a library-built mask (provenance differs): a miss, so the images are recomputed.
    assert np.array_equal(np.asarray(library_mask), np.asarray(external_mask))
    stamped = SimpleNamespace(data=external_data, mask=library_mask)

    with pytest.raises(AssertionError):
        galaxy_name_image_dict_via_result_from(
            result=_StubResult(files_path, image_dict, dataset=stamped, poisoned=True)
        )
