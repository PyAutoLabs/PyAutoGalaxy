import pytest
import numpy as np

import autofit as af
import autoarray as aa
import autogalaxy as ag
from autogalaxy.interferometer.model.result import ResultInterferometer


def test__instance_with_associated_adapt_images_from(masked_imaging_7x7):
    g0 = ag.Galaxy(redshift=0.5)
    g1 = ag.Galaxy(redshift=1.0)

    galaxy_image_dict = {
        g0: ag.Array2D.ones(shape_native=(3, 3), pixel_scales=1.0),
        g1: ag.Array2D.full(fill_value=2.0, shape_native=(3, 3), pixel_scales=1.0),
    }

    adapt_images = ag.AdaptImages(
        galaxy_image_dict=galaxy_image_dict,
    )

    assert adapt_images.model_image.native == pytest.approx(
        3.0 * np.ones((3, 3)), 1.0e-4
    )


def test__image_for_galaxy__resolves_after_galaxy_identity_changes():
    """
    Simulates the post-``jax.jit`` unflatten boundary: ``adapt_images.galaxy_image_dict`` is keyed by the
    trace-time ``Galaxy`` instances, but the lookup at ``GalaxiesToInversion.mapper_galaxy_dict`` is performed
    against fresh ``Galaxy`` objects whose ``__hash__`` differs. The path-tuple lookup via
    ``galaxy_name_image_dict`` must still resolve to the right adapt image.
    """
    galaxies = af.ModelInstance()
    galaxies.lens = ag.Galaxy(redshift=0.5)
    galaxies.source = ag.Galaxy(redshift=1.0)

    instance = af.ModelInstance()
    instance.galaxies = galaxies

    galaxy_name_image_dict = {
        str(("galaxies", "lens")): ag.Array2D.ones(shape_native=(3, 3), pixel_scales=1.0),
        str(("galaxies", "source")): ag.Array2D.full(
            fill_value=2.0, shape_native=(3, 3), pixel_scales=1.0
        ),
    }

    trace_galaxies = [galaxies.lens, galaxies.source]

    adapt_images = ag.AdaptImages(
        galaxy_name_image_dict=galaxy_name_image_dict,
    ).updated_via_instance_from(instance=instance, galaxies=trace_galaxies)

    assert adapt_images.galaxy_path_list == [
        str(("galaxies", "lens")),
        str(("galaxies", "source")),
    ]

    # Fast path: by-instance lookup still works for the trace-time galaxies.
    assert adapt_images.image_for_galaxy(
        trace_galaxies[0], trace_galaxies
    ).native == pytest.approx(np.ones((3, 3)), 1.0e-4)

    # Simulate post-unflatten: fresh ``Galaxy`` objects with new ``.id`` values
    # placed at the same positions as the trace-time list. ``galaxy_image_dict``
    # cannot resolve them (hash mismatch) so the helper must fall back to
    # ``galaxy_name_image_dict`` via ``galaxy_path_list``.
    fresh_galaxies = [ag.Galaxy(redshift=0.5), ag.Galaxy(redshift=1.0)]

    assert adapt_images.galaxy_image_dict.get(fresh_galaxies[0]) is None
    assert adapt_images.image_for_galaxy(
        fresh_galaxies[0], fresh_galaxies
    ).native == pytest.approx(np.ones((3, 3)), 1.0e-4)
    assert adapt_images.image_for_galaxy(
        fresh_galaxies[1], fresh_galaxies
    ).native == pytest.approx(2.0 * np.ones((3, 3)), 1.0e-4)


def test__image_plane_mesh_grid_for_galaxy__resolves_after_galaxy_identity_changes():
    """
    Companion to :func:`test__image_for_galaxy__resolves_after_galaxy_identity_changes` for the mesh-grid
    lookup path used by ``GalaxiesToInversion.image_plane_mesh_grid_list``.
    """
    galaxies = af.ModelInstance()
    galaxies.lens = ag.Galaxy(redshift=0.5)
    galaxies.source = ag.Galaxy(redshift=1.0)

    instance = af.ModelInstance()
    instance.galaxies = galaxies

    galaxy_name_image_plane_mesh_grid_dict = {
        str(("galaxies", "lens")): ag.Grid2DIrregular(values=[(3.0, 3.0), (3.0, 3.0)]),
        str(("galaxies", "source")): ag.Grid2DIrregular(values=[(4.0, 4.0), (4.0, 4.0)]),
    }

    trace_galaxies = [galaxies.lens, galaxies.source]

    adapt_images = ag.AdaptImages(
        galaxy_name_image_plane_mesh_grid_dict=galaxy_name_image_plane_mesh_grid_dict,
    ).updated_via_instance_from(instance=instance, galaxies=trace_galaxies)

    fresh_galaxies = [ag.Galaxy(redshift=0.5), ag.Galaxy(redshift=1.0)]

    assert adapt_images.image_plane_mesh_grid_for_galaxy(
        fresh_galaxies[0], fresh_galaxies
    ) == pytest.approx(3.0 * np.ones((2, 2)), 1.0e-4)
    assert adapt_images.image_plane_mesh_grid_for_galaxy(
        fresh_galaxies[1], fresh_galaxies
    ) == pytest.approx(4.0 * np.ones((2, 2)), 1.0e-4)


class _StubCachePaths:
    """Duck-typed paths: only what the galaxy-image cache helpers touch."""

    def __init__(self, files_path):
        self._files_path = files_path

    def preserve_in_zip(self, file_path):
        """No zip in the stub — mirrors AbstractPaths' no-zip no-op."""


class _StubCacheResult:
    """Duck-typed result for `galaxy_name_image_dict_via_result_from`."""

    def __init__(self, files_path, image_dict, poisoned=False):
        self.paths = _StubCachePaths(files_path)
        self._image_dict = image_dict
        self._poisoned = poisoned

    @property
    def path_galaxy_tuples(self):
        return [(name, None) for name in self._image_dict]

    @property
    def subtracted_signal_to_noise_map_galaxy_dict(self):
        if self._poisoned:
            raise AssertionError(
                "recompute path taken — the cache should have been loaded"
            )
        return self._image_dict


def _cache_test_image_dict():
    mask = ag.Mask2D.circular(shape_native=(7, 7), pixel_scales=0.1, radius=0.3)
    image_0 = ag.Array2D.ones(shape_native=(7, 7), pixel_scales=0.1).apply_mask(
        mask=mask
    )
    image_1 = ag.Array2D.full(
        fill_value=2.0, shape_native=(7, 7), pixel_scales=0.1
    ).apply_mask(mask=mask)
    return {
        "('galaxies', 'lens')": image_0,
        "('galaxies', 'source')": image_1,
    }


def test__galaxy_image_dict_cache__round_trip(tmp_path):
    from autogalaxy.analysis.adapt_images.adapt_images import (
        _galaxy_image_dict_from_cache,
        _galaxy_image_dict_to_cache,
    )

    image_dict = _cache_test_image_dict()
    cache_path = tmp_path / "galaxy_images_snr.fits"

    _galaxy_image_dict_to_cache(cache_path, image_dict, paths=_StubCachePaths(tmp_path))
    loaded = _galaxy_image_dict_from_cache(cache_path)

    assert set(loaded.keys()) == set(image_dict.keys())
    for name in image_dict:
        assert loaded[name].array == pytest.approx(image_dict[name].array, 1.0e-8)
        assert (loaded[name].mask == image_dict[name].mask).all()


@pytest.mark.parametrize("legacy_version", [None, 0, 1])
def test__galaxy_name_image_dict_via_result_from__loads_cache_on_second_call(
    tmp_path, legacy_version
):
    from astropy.io import fits

    from autogalaxy.analysis.adapt_images.adapt_images import (
        galaxy_name_image_dict_via_result_from,
    )

    image_dict = _cache_test_image_dict()

    result = _StubCacheResult(tmp_path, image_dict)
    first = galaxy_name_image_dict_via_result_from(result=result)

    cache_path = tmp_path / "galaxy_images_snr.fits"
    assert cache_path.exists()
    if legacy_version is not None:
        with fits.open(cache_path, mode="update") as hdus:
            if legacy_version == 0:
                del hdus[0].header["CACHEVER"]
            else:
                hdus[0].header["CACHEVER"] = legacy_version

        # An older cache layout is a miss when validated against a result, so the poisoned stub's compute
        # path runs; the recompute rewrites the file at the current version.
        with pytest.raises(AssertionError):
            galaxy_name_image_dict_via_result_from(
                result=_StubCacheResult(tmp_path, image_dict, poisoned=True)
            )
        galaxy_name_image_dict_via_result_from(result=result)

    # A poisoned result raises if the compute path is taken — the second call
    # must come entirely from the cache written by the first.
    poisoned = _StubCacheResult(tmp_path, image_dict, poisoned=True)
    second = galaxy_name_image_dict_via_result_from(result=poisoned)

    assert set(second.keys()) == set(first.keys())
    for name in first:
        assert second[name].array == pytest.approx(first[name].array, 1.0e-8)


def test__galaxy_name_image_dict_via_result_from__no_paths_always_computes():
    from autogalaxy.analysis.adapt_images.adapt_images import (
        galaxy_name_image_dict_via_result_from,
    )

    image_dict = _cache_test_image_dict()

    result = _StubCacheResult(files_path=None, image_dict=image_dict)
    result.paths = None

    galaxy_name_image_dict = galaxy_name_image_dict_via_result_from(result=result)

    assert set(galaxy_name_image_dict.keys()) == set(image_dict.keys())


def test__galaxy_image_dict_cache__mask_mismatch_is_a_cache_miss(tmp_path):
    """
    The cache lives in a directory keyed by the search identifier, which encodes the model and the search
    but not the dataset. A rerun whose mask changed while the model stayed identical therefore lands on the
    previous run's cache, whose images are sized for the old mask (PyAutoGalaxy#516).
    """
    from autogalaxy.analysis.adapt_images.adapt_images import (
        _galaxy_image_dict_from_cache,
        _galaxy_image_dict_to_cache,
    )

    image_dict = _cache_test_image_dict()
    cache_path = tmp_path / "galaxy_images_snr.fits"

    _galaxy_image_dict_to_cache(cache_path, image_dict, paths=_StubCachePaths(tmp_path))

    cached_mask = next(iter(image_dict.values())).mask

    # The mask the cache was written under is a hit.

    assert _galaxy_image_dict_from_cache(cache_path, mask=cached_mask) is not None

    # A mask enclosing a different number of pixels is a miss, so the caller recomputes.

    other_mask = ag.Mask2D.circular(
        shape_native=(7, 7), pixel_scales=0.1, radius=0.2
    )

    assert other_mask.pixels_in_mask != cached_mask.pixels_in_mask
    assert _galaxy_image_dict_from_cache(cache_path, mask=other_mask) is None

    # So is a mask of the same shape and pixel count on a different geometry.

    rescaled_mask = ag.Mask2D(
        mask=np.asarray(cached_mask), pixel_scales=0.2, origin=cached_mask.origin
    )

    assert _galaxy_image_dict_from_cache(cache_path, mask=rescaled_mask) is None


def test__galaxy_name_image_dict_via_result_from__stale_cache_is_recomputed(tmp_path):
    """
    End-to-end: a result whose mask differs from the one the cache was written under must recompute rather
    than silently load adapt images sized for the old mask.
    """
    from autogalaxy.analysis.adapt_images.adapt_images import (
        galaxy_name_image_dict_via_result_from,
    )

    image_dict = _cache_test_image_dict()
    mask = next(iter(image_dict.values())).mask

    result = _StubCacheResult(tmp_path, image_dict)
    result.mask = mask

    galaxy_name_image_dict_via_result_from(result=result)

    assert (tmp_path / "galaxy_images_snr.fits").exists()

    # Same output directory, same model — but a different mask. The poisoned stub raises if the cache is
    # loaded instead of recomputed, so reaching the compute path is the assertion.

    stale = _StubCacheResult(tmp_path, image_dict, poisoned=True)
    stale.mask = ag.Mask2D.circular(
        shape_native=(7, 7), pixel_scales=0.1, radius=0.2
    )

    with pytest.raises(AssertionError):
        galaxy_name_image_dict_via_result_from(result=stale)

    # The unchanged mask still hits the cache, so the fix does not cost the caching win.

    unchanged = _StubCacheResult(tmp_path, image_dict, poisoned=True)
    unchanged.mask = mask

    assert galaxy_name_image_dict_via_result_from(result=unchanged) is not None


def test__galaxy_name_image_dict_via_result_from__zoom_cropped_mask_hits_cache(tmp_path):
    """
    The test config sets ``fits_are_zoomed: true``. A cache written with zoomed arrays stores a cropped mask
    that never equals ``result.mask``, so every lookup missed (PyAutoGalaxy#849). The cache must store the
    full-frame arrays and mask, so a mask the zoom crops still hits.
    """
    from autonerves import conf

    from autogalaxy.analysis.adapt_images.adapt_images import (
        galaxy_name_image_dict_via_result_from,
    )

    assert conf.instance["visualize"]["plots"]["fits_are_zoomed"]

    mask = ag.Mask2D.circular(shape_native=(15, 15), pixel_scales=0.1, radius=0.3)
    values = np.arange(15 * 15, dtype="float").reshape(15, 15) + 1.0
    image_dict = {
        "('galaxies', 'lens')": ag.Array2D.no_mask(
            values=values, pixel_scales=0.1
        ).apply_mask(mask=mask),
        "('galaxies', 'source')": ag.Array2D.no_mask(
            values=2.0 * values, pixel_scales=0.1
        ).apply_mask(mask=mask),
    }

    # The zoom crops this mask, which is what made the cache miss.
    zoomed = image_dict["('galaxies', 'lens')"].native_for_fits
    assert zoomed.shape_native != mask.shape_native

    result = _StubCacheResult(tmp_path, image_dict)
    result.mask = mask
    first = galaxy_name_image_dict_via_result_from(result=result)

    assert (tmp_path / "galaxy_images_snr.fits").exists()

    # The poisoned stub raises if the compute path is taken, so the second call must hit the cache.
    poisoned = _StubCacheResult(tmp_path, image_dict, poisoned=True)
    poisoned.mask = mask
    second = galaxy_name_image_dict_via_result_from(result=poisoned)

    assert set(second.keys()) == set(first.keys())
    for name in first:
        assert second[name].shape_native == mask.shape_native
        assert (second[name].mask == mask).all()
        assert second[name].array == pytest.approx(first[name].array, 1.0e-8)


def test__galaxy_name_image_dict_via_result_from__legacy_zoomed_cache_is_a_miss(tmp_path):
    """
    The version 1 writer stored zoomed (cropped) pixels with the original mask origin. A dataset whose full
    mask equals that cropped mask, with the same origin, scales and row provenance, passes every mask check,
    so only the cache version can tell the file holds spatially shifted images. It must be a miss, and the
    rewritten file must then hit.
    """
    from autonerves.fitsable import hdu_list_for_output_from

    from autogalaxy.analysis.adapt_images.adapt_images import (
        galaxy_name_image_dict_via_result_from,
    )

    # The new dataset: a 7x7 frame with a centred 5x5 opening.
    mask = ag.Mask2D(
        mask=np.pad(np.zeros((5, 5), dtype=bool), 1, constant_values=True),
        pixel_scales=0.1,
    )
    values = np.arange(7 * 7, dtype="float").reshape(7, 7) + 1.0
    image_dict = {
        "('galaxies', 'lens')": ag.Array2D.no_mask(
            values=values, pixel_scales=0.1
        ).apply_mask(mask=mask),
        "('galaxies', 'source')": ag.Array2D.no_mask(
            values=3.0 * values, pixel_scales=0.1
        ).apply_mask(mask=mask),
    }

    # A version 1 zoomed file: the same cropped mask and origin, but asymmetric pixels from an old frame whose
    # opening sat two columns right of centre.
    shifted = np.roll(values, -2, axis=1) * 100.0
    cache_path = tmp_path / "galaxy_images_snr.fits"
    hdu_list = hdu_list_for_output_from(
        values_list=[mask.astype("float"), shifted, 3.0 * shifted],
        ext_name_list=["mask"] + list(image_dict.keys()),
        header_dict=mask.header_dict,
    )
    hdu_list[0].header["CACHEVER"] = 1
    hdu_list.writeto(cache_path)

    result = _StubCacheResult(tmp_path, image_dict)
    result.mask = mask
    first = galaxy_name_image_dict_via_result_from(result=result, minimum_percent=0.0)

    for name, image in image_dict.items():
        assert first[name].array == pytest.approx(image.array, 1.0e-8)

    # The recompute rewrote the file at the current version, so a second lookup hits it.
    poisoned = _StubCacheResult(tmp_path, image_dict, poisoned=True)
    poisoned.mask = mask
    second = galaxy_name_image_dict_via_result_from(result=poisoned, minimum_percent=0.0)

    for name, image in image_dict.items():
        assert second[name].array == pytest.approx(image.array, 1.0e-8)


def _snr_test_image_dict():
    """A lens and a source S/N map with negatives, noise-level values and a bright peak (S/N 250)."""
    mask = ag.Mask2D.circular(shape_native=(7, 7), pixel_scales=0.1, radius=0.3)
    n = int((~np.asarray(mask)).sum())
    source = np.linspace(-3.0, 40.0, n)
    source[-1] = 250.0
    lens = np.linspace(-1.0, 10.0, n)
    return {
        "('galaxies', 'lens')": ag.Array2D(values=lens, mask=mask),
        "('galaxies', 'source')": ag.Array2D(values=source, mask=mask),
    }


@pytest.mark.parametrize("cached", [False, True])
def test__galaxy_name_image_dict_via_result_from__minimum_percent(tmp_path, cached):
    from autogalaxy.analysis.adapt_images.adapt_images import (
        galaxy_name_image_dict_via_result_from,
    )

    image_dict = _snr_test_image_dict()
    raw = {name: np.asarray(image.array).copy() for name, image in image_dict.items()}

    result = _StubCacheResult(tmp_path if cached else None, image_dict)
    if not cached:
        result.paths = None

    floored = galaxy_name_image_dict_via_result_from(result=result)
    unfloored = galaxy_name_image_dict_via_result_from(result=result, minimum_percent=0.0)
    floored_again = galaxy_name_image_dict_via_result_from(result=result)

    for name in raw:
        floor = 0.01 * raw[name].max()
        assert floored[name].array == pytest.approx(np.maximum(raw[name], floor), 1.0e-8)
        assert unfloored[name].array == pytest.approx(np.clip(raw[name], 0.0, None), 1.0e-8)
        assert floored_again[name].array == pytest.approx(floored[name].array, 1.0e-8)
        # The result's own arrays are not floored in place.
        assert np.asarray(image_dict[name].array) == pytest.approx(raw[name], 1.0e-8)


def test__soft_snr_maps_from():
    image_dict = _snr_test_image_dict()

    soft = ag.soft_snr_maps_from(image_dict)

    for name, image in image_dict.items():
        expected = aa.image_mesh.soft_snr_map_from(np.asarray(image.array))
        assert soft[name].array == pytest.approx(expected, 1.0e-10)
        assert (soft[name].mask == image.mask).all()

    source_only = ag.soft_snr_maps_from(image_dict, galaxy_names=["source"])

    assert source_only["('galaxies', 'lens')"] is image_dict["('galaxies', 'lens')"]
    assert source_only["('galaxies', 'source')"].array == pytest.approx(
        soft["('galaxies', 'source')"].array, 1.0e-10
    )

    # Sky below S/N 2 sits on the floor; the bright peak saturates rather than dominating.
    values = soft["('galaxies', 'source')"].array
    assert values.min() == pytest.approx(0.01 * values.max(), 1.0e-10)
    assert values.max() == pytest.approx((248.0 / 251.0) ** 2, 1.0e-10)


def test__galaxy_snr_maps_from__is_unfloored(tmp_path):
    image_dict = _snr_test_image_dict()
    raw = {name: np.asarray(image.array).copy() for name, image in image_dict.items()}

    snr_maps = ag.galaxy_snr_maps_from(result=_StubCacheResult(tmp_path, image_dict))

    for name in raw:
        assert snr_maps[name].array == pytest.approx(np.clip(raw[name], 0.0, None), 1.0e-8)


def test__galaxy_name_key_from():
    from autogalaxy.analysis.adapt_images.adapt_images import galaxy_name_key_from

    keys = ["('galaxies', 'lens')", "('galaxies', 'source')", "('extra_galaxies', 'source')"]

    assert galaxy_name_key_from("('galaxies', 'lens')", keys) == "('galaxies', 'lens')"
    assert galaxy_name_key_from("lens", keys) == "('galaxies', 'lens')"
    assert galaxy_name_key_from("galaxies.source", keys) == "('galaxies', 'source')"

    with pytest.raises(KeyError, match="more than one galaxy"):
        galaxy_name_key_from("source", keys)
    with pytest.raises(KeyError, match="No galaxy"):
        galaxy_name_key_from("subhalo", keys)


def test__updated_via_instance_from__short_keys_and_unknown_keys():
    galaxies = af.ModelInstance()
    galaxies.lens = ag.Galaxy(redshift=0.5)
    galaxies.source = ag.Galaxy(redshift=1.0)
    instance = af.ModelInstance()
    instance.galaxies = galaxies

    image = ag.Array2D.ones(shape_native=(3, 3), pixel_scales=1.0)
    grid = ag.Grid2DIrregular(values=[(0.0, 0.0), (1.0, 1.0)])

    adapt_images = ag.AdaptImages(
        galaxy_name_image_dict={"source": 2.0 * image, "('galaxies', 'lens')": image, "subhalo": 3.0 * image},
        galaxy_name_image_plane_mesh_grid_dict={"galaxies.source": grid},
    )

    updated = adapt_images.updated_via_instance_from(instance=instance)

    assert updated.galaxy_image_dict[galaxies.source] == pytest.approx(2.0 * np.ones(9))
    assert updated.galaxy_image_dict[galaxies.lens] == pytest.approx(np.ones(9))
    assert len(updated.galaxy_image_dict) == 2
    assert updated.galaxy_image_plane_mesh_grid_dict[galaxies.source] == pytest.approx(np.asarray(grid))
    assert "('galaxies', 'source')" in updated.galaxy_name_image_dict


class _StubFromResult(_StubCacheResult):
    """A stub result that also has the mask `AdaptImages.from_result` draws mesh grids on."""

    @property
    def mask(self):
        return next(iter(self._image_dict.values())).mask


def test__adapt_images_from_result(tmp_path):
    mask = ag.Mask2D.circular(shape_native=(30, 30), pixel_scales=0.1, radius=1.2)
    y, x = np.indices(mask.shape_native)
    radius = np.sqrt(((14.5 - y) * 0.1) ** 2 + ((x - 14.5) * 0.1) ** 2)
    source = 20.0 * np.exp(-0.5 * ((radius - 0.8) / 0.1) ** 2) - 0.5
    lens = 5.0 * np.exp(-0.5 * (radius / 0.2) ** 2)
    image_dict = {
        "('galaxies', 'lens')": ag.Array2D(values=lens[~np.asarray(mask)], mask=mask),
        "('galaxies', 'source')": ag.Array2D(values=source[~np.asarray(mask)], mask=mask),
    }
    raw_source = np.asarray(image_dict["('galaxies', 'source')"].array).copy()

    image_mesh = ag.image_mesh.HilbertSNR(pixels=40, edge_pixels=10)

    adapt_images = ag.AdaptImages.from_result(
        result=_StubFromResult(tmp_path, image_dict), image_mesh={"source": image_mesh}
    )

    unfloored = ag.Array2D(values=np.clip(raw_source, 0.0, None), mask=mask)
    expected_grid = image_mesh.image_plane_mesh_grid_from(mask=mask, adapt_data=unfloored)

    grid = adapt_images.galaxy_name_image_plane_mesh_grid_dict["('galaxies', 'source')"]
    assert np.asarray(grid).shape == (50, 2)
    assert np.asarray(grid) == pytest.approx(np.asarray(expected_grid), 1.0e-12)

    assert adapt_images.galaxy_name_image_dict["('galaxies', 'source')"].array == pytest.approx(
        aa.image_mesh.soft_snr_map_from(np.clip(raw_source, 0.0, None)), 1.0e-12
    )
    assert set(adapt_images.galaxy_name_image_dict) == set(image_dict)


class _StubInterferometerResult(ResultInterferometer):
    """
    An interferometer result whose maximum likelihood fit is given directly, so
    `Result.subtracted_signal_to_noise_map_galaxy_dict` takes its interferometer branch
    (`FitInterferometer.galaxy_signal_to_noise_map_dict`).
    """

    def __init__(self, fit, path_galaxy_tuples):
        self._fit = fit
        self._path_galaxy_tuples = path_galaxy_tuples
        self.paths = _StubCachePaths(None)

    @property
    def max_log_likelihood_fit(self):
        return self._fit

    @property
    def path_galaxy_tuples(self):
        return self._path_galaxy_tuples

    @property
    def mask(self):
        return self._fit.dataset.real_space_mask


def _small_interferometer_fit():
    mask = ag.Mask2D.circular(shape_native=(21, 21), pixel_scales=0.2, radius=1.9)

    rng = np.random.default_rng(seed=2)
    n_visibilities = 300
    uv_wavelengths = rng.uniform(-2.0e5, 2.0e5, size=(n_visibilities, 2))
    sigma = 0.05

    lens = ag.Galaxy(
        redshift=0.5,
        bulge=ag.lp.Sersic(centre=(0.0, 0.0), intensity=0.5, effective_radius=0.3),
    )
    source = ag.Galaxy(
        redshift=0.5,
        bulge=ag.lp.Sersic(centre=(0.6, 0.4), intensity=0.2, effective_radius=0.4),
    )
    dark = ag.Galaxy(redshift=0.5)

    model = ag.Interferometer(
        data=ag.Visibilities(visibilities=np.zeros(n_visibilities, dtype=np.complex128)),
        noise_map=ag.VisibilitiesNoiseMap(
            visibilities=np.full(n_visibilities, sigma + 1j * sigma)
        ),
        uv_wavelengths=uv_wavelengths,
        real_space_mask=mask,
        transformer_class=ag.TransformerDFT,
    )
    galaxies = [lens, source, dark]
    model_visibilities = ag.FitInterferometer(dataset=model, galaxies=galaxies).model_data

    noise = sigma * (
        rng.standard_normal(n_visibilities) + 1j * rng.standard_normal(n_visibilities)
    )
    dataset = ag.Interferometer(
        data=ag.Visibilities(visibilities=model_visibilities.array + noise),
        noise_map=model.noise_map,
        uv_wavelengths=uv_wavelengths,
        real_space_mask=mask,
        transformer_class=ag.TransformerDFT,
    )

    return ag.FitInterferometer(dataset=dataset, galaxies=galaxies), lens, source, dark


def test__interferometer_galaxy_signal_to_noise_map_dict__rpeak():
    fit, lens, source, dark = _small_interferometer_fit()

    snr_dict = fit.galaxy_signal_to_noise_map_dict

    for galaxy in (lens, source):
        image = np.asarray(fit.galaxy_image_dict[galaxy].array)
        dirty_snr = aa.dataset.interferometer.dataset.dirty_image_natural_from(
            visibilities=fit.galaxy_model_visibilities_dict[galaxy],
            noise_map=fit.dataset.noise_map,
            transformer=fit.dataset.transformer,
        ).array / fit.dirty_noise_level

        # The model image's shape, scaled so its peak is the dirty matched-filter S/N peak.
        assert np.max(snr_dict[galaxy].array) == pytest.approx(np.max(dirty_snr), 1.0e-10)
        assert snr_dict[galaxy].array == pytest.approx(
            image * np.max(dirty_snr) / np.max(image), 1.0e-10
        )

    # A galaxy with no light has no positive peak: its map is zero.
    assert np.all(snr_dict[dark].array == 0.0)


def test__adapt_images_from_result__interferometer_fit():
    fit, lens, source, dark = _small_interferometer_fit()

    result = _StubInterferometerResult(
        fit=fit,
        path_galaxy_tuples=[
            ("('galaxies', 'lens')", lens),
            ("('galaxies', 'source')", source),
        ],
    )

    image_mesh = ag.image_mesh.HilbertSNR(pixels=30)

    adapt_images = ag.AdaptImages.from_result(
        result=result, image_mesh={"source": image_mesh}
    )

    source_snr = fit.galaxy_signal_to_noise_map_dict[source]

    assert set(adapt_images.galaxy_name_image_dict) == {
        "('galaxies', 'lens')",
        "('galaxies', 'source')",
    }
    assert adapt_images.galaxy_name_image_dict[
        "('galaxies', 'source')"
    ].array == pytest.approx(
        aa.image_mesh.soft_snr_map_from(np.clip(source_snr.array, 0.0, None)), 1.0e-10
    )

    expected_grid = image_mesh.image_plane_mesh_grid_from(
        mask=fit.dataset.real_space_mask,
        adapt_data=ag.Array2D(
            values=np.clip(source_snr.array, 0.0, None),
            mask=fit.dataset.real_space_mask,
        ),
    )
    grid = adapt_images.galaxy_name_image_plane_mesh_grid_dict["('galaxies', 'source')"]

    assert np.asarray(grid).shape == (30, 2)
    assert np.asarray(grid) == pytest.approx(np.asarray(expected_grid), 1.0e-10)
