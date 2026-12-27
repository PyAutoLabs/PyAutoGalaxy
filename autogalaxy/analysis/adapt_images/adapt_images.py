from __future__ import annotations
from io import BytesIO
import logging
import numpy as np
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from autonerves import conf
from autonerves import cached_property

import autoarray as aa

from autofit.non_linear.combined_result import CombinedResult
from autofit.non_linear.paths.cache_files import FolderCacheFiles
from autofit.non_linear.paths.cache_files import (
    cache_files_from as cache_files_from_paths,
)

if TYPE_CHECKING:
    from autogalaxy.galaxy.galaxy import Galaxy

logger = logging.getLogger(__name__)


# The layout version of the per-galaxy image cache, stored in HDU 0 as ``CACHEVER``. The reader treats a file
# with a lower version as a cache miss whenever it validates against a result or mask, so the caller recomputes
# and rewrites it:
#
# - 0 (no card): images written before mixed-light galaxies (ordinary light plus a linear reconstruction) had
#   both contributions in their image.
# - 1: mixed-light images are complete, but under ``fits_are_zoomed`` the writer stored zoomed (cropped) pixels
#   with the *original* mask origin. A later dataset whose full mask equals that cropped mask passes every
#   mask check yet would load spatially shifted images, so a version 1 file cannot be trusted.
# - 2: full-frame arrays and the full mask, never zoomed (PyAutoGalaxy#849).
_GALAXY_IMAGES_CACHE_VERSION_KEY = "CACHEVER"
_GALAXY_IMAGES_CACHE_VERSION = 2


# The digest of everything the cached images depend on (`result_digest_from`), stored in HDU 0. A file with another
# digest, or without one, is a miss.
_GALAXY_IMAGES_CACHE_DIGEST_KEY = "CACHEDIG"


def cache_files_from(result):
    """
    Where files cached from a finished result are kept, with a ``path``, ``read(name)`` and ``write(name, data)``
    (``af.Result.cache_files``), or ``None`` for a result that cannot cache.

    For one dataset of a multi-dataset (``FactorGraphModel``) fit the folder is that dataset's own,
    ``analyses/analysis_<i>/files``. Every dataset's result has the same ``paths``, so a cache in the fit's
    ``files/`` gave every dataset the images of whichever was cached first. A file left there by an earlier version
    is not read by any dataset.
    """
    # Looked up on the class, so an error inside the property is raised, not taken for its absence.
    if hasattr(type(result), "cache_files"):
        return result.cache_files
    return cache_files_from_paths(getattr(result, "paths", None))


def _masks_are_equal(mask_0, mask_1) -> bool:
    """
    Returns whether two masks describe the same set of unmasked pixels on the same
    geometry, comparing shape, pixel scales, origin and the mask array itself.

    Used to decide whether an on-disk adapt-image cache was written under the mask
    the caller is now fitting with.
    """
    if mask_0.shape_native != mask_1.shape_native:
        return False
    if not np.allclose(mask_0.pixel_scales, mask_1.pixel_scales):
        return False
    if not np.allclose(mask_0.origin, mask_1.origin):
        return False
    return bool(np.array_equal(np.asarray(mask_0), np.asarray(mask_1)))


def _result_rows_native(result) -> bool:
    """
    The row order of the data a result was fitted to (``Header.rows_native``): ``False`` when it was loaded with
    ``orientation="native"`` from another tool's file (no ``PYROWS`` card), ``True`` otherwise.

    The per-galaxy images a result produces are on the data's grid, so they share it. It is read from
    ``analysis.dataset`` rather than ``result.dataset``, which would rebuild the maximum log likelihood fit the
    adapt-image cache exists to avoid. A result without one (e.g. a test stub) is native.
    """
    from autoarray.structures.arrays.orientation import rows_native_from

    analysis = getattr(result, "analysis", None)
    dataset = getattr(analysis, "dataset", None)

    return rows_native_from(getattr(dataset, "data", None))


def _result_sky_frame(result) -> str:
    """
    The sky frame of the data a result was fitted to (``AbstractDataset.sky_frame``), read from
    ``analysis.dataset`` for the reason given in ``_result_rows_native``. ``"unknown"`` for a result without one.
    """
    from autoarray.structures.arrays.orientation import SKY_FRAME_UNKNOWN

    analysis = getattr(result, "analysis", None)
    dataset = getattr(analysis, "dataset", None)

    return getattr(dataset, "sky_frame", SKY_FRAME_UNKNOWN)


def _on_result_mask(image: aa.Array2D, mask) -> aa.Array2D:
    """
    ``image`` on the mask of the dataset it is of, when it differs from that mask only in its origin.

    The model images of an exposure fitted with a ``DatasetModel.grid_offset`` are evaluated at that dataset's pixels,
    in its pixel order, but carry the offset grid's mask, whose origin is shifted. Kept there, the images are not on
    the grid of the dataset they adapt, and their cache is a miss on every call.
    """
    if mask is None or np.allclose(image.mask.origin, mask.origin):
        return image
    if not np.array_equal(np.asarray(image.mask), np.asarray(mask)):
        return image
    return aa.Array2D(values=np.array(image.array), mask=mask)


def _with_rows_native(
    image: aa.Array2D, rows_native: bool, sky_frame: str = "unknown"
) -> aa.Array2D:
    """
    ``image`` carrying the row provenance ``rows_native`` (read by the FITS writers) and, when known, the sky frame
    ``sky_frame`` of the data it is on. An image that already has both is returned as it is; otherwise a copy is
    given a header recording them, so the original (e.g. an array the result owns) is not changed. A known frame
    implies native rows.
    """
    from autoarray.structures.arrays.orientation import (
        SKY_FRAME_UNKNOWN,
        rows_native_from,
        sky_frame_from,
    )

    known = sky_frame != SKY_FRAME_UNKNOWN

    if rows_native_from(image) == (rows_native or known) and (
        not known or sky_frame_from(image) == sky_frame
    ):
        return image

    image = image.copy()
    if known:
        image.header = aa.Header(sky_frame=sky_frame)
    else:
        image.header = aa.Header(header_hdu_obj={}) if not rows_native else None
    return image


def _galaxy_image_dict_from_cache(
    cache_path,
    mask=None,
    result=None,
    rows_native: Optional[bool] = None,
    sky_frame: Optional[str] = None,
    digest: Optional[str] = None,
) -> Optional[Dict]:
    """
    Load the raw (pre minimum-percent clip) per-galaxy image dictionary from a
    result's cache file (on disk, or in the search's zip under ``remove_files``),
    or ``None`` when there is none (the first
    arrival at this result computes and writes it).

    The FITS layout mirrors the ``adapt_images.fits`` artifact the aggregator
    reads (``agg_util.adapt_images_from``): HDU 0 is the mask (header carries
    pixel scales and origin), HDU 1+ are one image per galaxy with the galaxy
    path as ``EXTNAME``.

    ``None`` is also returned when ``mask`` is supplied and does not match the
    mask the cache was written under, which makes the mismatch a cache miss so
    the caller recomputes and overwrites the stale file. The cache lives in a
    directory keyed by the search identifier, which encodes the model and the
    search but **not** the dataset — so a run whose dataset shaping changed while
    the model stayed identical lands on the previous run's cache. Without this
    check the stale images load silently and surface much later as an
    ``IndexError`` deep in the inversion, when adapt data sized for the old mask
    is indexed by the new mask's slim indexes (PyAutoGalaxy#516). Data with the same mask are told apart by
    ``digest``.

    Parameters
    ----------
    cache_path
        The cache file to load, or ``None`` when the result cannot cache.
    mask
        The mask the caller expects the cached images to be defined on. When
        ``None`` no mask validation is performed. HDU 0 records the row order of
        the mask the cache was written under (``PYROWS``), which is restored on the
        cached mask; a cached mask with equal pixels but a different row
        provenance (``Mask2D.rows_native``) is a miss too.
    result
        The result the cache is validated against, whose ``cache_files`` find it in the search's zip when it is not
        on disk. When ``result`` or ``mask``
        is supplied, a file written with an older cache layout
        (``CACHEVER`` below ``_GALAXY_IMAGES_CACHE_VERSION``) is a miss.
    rows_native
        The row order the caller expects the cached images to have (that of the
        data the result was fitted to, see ``_result_rows_native``). Each image
        HDU records the row order of the images it was written from in its
        ``PYROWS`` card, and that provenance is restored on the loaded images. An
        entry whose provenance differs is a cache miss: the same mask on data
        loaded in the other row order would otherwise relabel the pixels. When
        ``None`` the provenance is restored but not validated.
    sky_frame
        The sky frame the caller expects the cached images to have (that of the data the result was fitted to, see
        ``_result_sky_frame``). Handled like ``rows_native``: each image HDU records it in its ``PYFRAME`` card,
        it is restored on the loaded images, and an entry whose frame differs is a miss. HDU 0 records the frame
        of the cached mask the same way, and a cached mask in another frame than ``mask`` is a miss. When ``None``
        the frames are restored but the images' are not validated.
    digest
        The digest of what the images depend on (``result_digest_from``). A file with another digest or without one
        is a miss. When ``None`` it is not validated.
    """
    from astropy.io import fits as astropy_fits

    from autoarray.mask.mask_2d import Mask2DKeys
    from autoarray.structures.arrays.orientation import (
        rows_are_native_from,
        rows_native_from,
        sky_frame_of_header,
    )
    from autonerves.fitsable import ndarray_via_hdu_from

    if cache_path is None:
        return None

    cache_files = None if result is None else cache_files_from(result)
    if cache_files is None:
        cache_files = FolderCacheFiles(cache_path.parent)
    data = cache_files.read(cache_path.name)
    if data is None:
        return None

    with astropy_fits.open(BytesIO(data)) as hdu_list:
        header = hdu_list[0].header
        # An older layout cannot be validated against the caller's result or mask (see
        # ``_GALAXY_IMAGES_CACHE_VERSION``), so it is a miss: the caller recomputes and rewrites the file.
        if header.get(
            _GALAXY_IMAGES_CACHE_VERSION_KEY, 0
        ) < _GALAXY_IMAGES_CACHE_VERSION and (result is not None or mask is not None):
            return None

        if digest is not None and header.get(_GALAXY_IMAGES_CACHE_DIGEST_KEY) != digest:
            return None

        pixel_scales = (
            header[Mask2DKeys.PIXSCAY.value],
            header[Mask2DKeys.PIXSCAX.value],
        )
        origin = (
            header[Mask2DKeys.ORIGINY.value],
            header[Mask2DKeys.ORIGINX.value],
        )
        # HDU 0 records the row order of the mask it was written from (``PYROWS``), restored on the cached mask.
        cached_mask = aa.Mask2D(
            mask=ndarray_via_hdu_from(hdu_list[0]),
            pixel_scales=pixel_scales,
            origin=origin,
            rows_native=bool(rows_are_native_from(header)),
            sky_frame=sky_frame_of_header(header),
        )

        if mask is not None and not _masks_are_equal(cached_mask, mask):
            return None

        # Equal pixels in another sky frame are a different mask.
        if mask is not None and cached_mask.sky_frame != getattr(
            mask, "sky_frame", "unknown"
        ):
            return None

        # Equal pixels in the other row order are a different mask: a hit would relabel the mask's provenance.
        if mask is not None and rows_native_from(cached_mask) != rows_native_from(mask):
            return None

        galaxy_name_image_dict = {}
        for hdu in hdu_list[1:]:
            cached_rows_native = bool(rows_are_native_from(hdu.header))
            cached_sky_frame = sky_frame_of_header(hdu.header)

            if rows_native is not None and cached_rows_native != bool(rows_native):
                return None

            if sky_frame is not None and cached_sky_frame != sky_frame:
                return None

            image = aa.Array2D.no_mask(
                values=ndarray_via_hdu_from(hdu),
                pixel_scales=cached_mask.pixel_scales,
                origin=cached_mask.origin,
            )
            image = image.apply_mask(mask=cached_mask)
            galaxy_name_image_dict[hdu.header["EXTNAME"].lower()] = _with_rows_native(
                image=image, rows_native=cached_rows_native, sky_frame=cached_sky_frame
            )

    return galaxy_name_image_dict


def _galaxy_image_dict_to_cache(
    cache_path,
    galaxy_name_image_dict: Dict,
    paths=None,
    sky_frame: str = "unknown",
    digest: Optional[str] = None,
    cache_files=None,
):
    """
    Persist the raw per-galaxy image dictionary to the result's cache file, in
    the same FITS layout ``_galaxy_image_dict_from_cache`` reads, and preserve
    it in the search's zip archive so later resumes keep it.

    The cache is internal, never user-facing output, so it always stores the full-frame ``native`` arrays and
    the full mask, whatever ``visualize/plots/fits_are_zoomed`` says. A zoomed copy (``native_for_fits``) would
    store a cropped mask that never equals ``result.mask``, so every lookup would miss (PyAutoGalaxy#849).

    A known sky frame is recorded per HDU (``PYFRAME``): the mask's own frame on HDU 0 and ``sky_frame`` (that of
    the data the images were computed from) on each image. An unknown frame writes no card, as before.

    ``digest`` identifies what the images depend on and is stored in HDU 0. ``cache_files`` (of the result) writes the
    file, whole or not at all; without it the file is written to ``cache_path`` and passed to ``paths``.
    """
    from autonerves.fitsable import hdu_list_for_output_from
    from autoarray.structures.arrays.orientation import (
        rows_native_from,
        stamp_sky_frames,
    )

    image_list = [
        aa.Array2D(
            values=image, mask=image.mask, header=image.header, store_native=True
        )
        for image in galaxy_name_image_dict.values()
    ]
    first_image = next(iter(galaxy_name_image_dict.values()))
    # Each image HDU records the row order of its image (``PYROWS``), which the reader restores and validates.
    hdu_list = hdu_list_for_output_from(
        values_list=[first_image.mask.astype("float")] + image_list,
        ext_name_list=["mask"] + list(galaxy_name_image_dict.keys()),
        header_dict=first_image.mask.header_dict,
        rows_native=[rows_native_from(first_image.mask)]
        + [rows_native_from(galaxy_name_image_dict[name]) for name in galaxy_name_image_dict],
    )
    stamp_sky_frames(
        hdu_list, [first_image.mask.sky_frame] + [sky_frame] * len(image_list)
    )
    hdu_list[0].header[_GALAXY_IMAGES_CACHE_VERSION_KEY] = _GALAXY_IMAGES_CACHE_VERSION
    if digest is not None:
        hdu_list[0].header[_GALAXY_IMAGES_CACHE_DIGEST_KEY] = digest

    data = BytesIO()
    hdu_list.writeto(data)

    if cache_files is None:
        cache_files = FolderCacheFiles(
            cache_path.parent, preserve=getattr(paths, "preserve_in_zip", None)
        )
    cache_files.write(cache_path.name, data.getvalue())


def galaxy_name_image_dict_via_result_from(
    result, use_model_images: bool = False, minimum_percent: Optional[float] = None
) -> "AdaptImages":
    """
    Returns per-galaxy subtracted signal-to-noise maps by default, or model images.

    For model-fitting, the adapt-images are typically setup using the maximum log likelihood model of the
    previous model-fit. This means the model-fitting is used to cleanly deblend the light of the different
    galaxies in the image (e.g. separate the lens light from the source light).

    This method uses attributes of a result (e.g. dictionary mapping galaxy instances to their model-images)
    to create the adapt-images.

    This can use either:

    - The model image of each galaxy in the best-fit model.
    - The subtracted signal-to-noise map of each galaxy in the best-fit model, where the dataset minus
      the model images of all other galaxies is divided by the dataset noise map (the default).

    Certain models produce galaxy-images with negative values (e.g. a pixelization), which can cause
    numerical issues with the adaptive schemes. To prevent this, we set a minimum value for each
    galaxy-image, which is a fraction of its maximum value defined via a config file. This flooring applies
    to both signal-to-noise maps and model images.

    The `HilbertSNR` image mesh and the soft maps of `soft_snr_maps_from` need the
    signal-to-noise maps *before* that floor: they work in absolute S/N, and above a peak S/N of 200 the default
    1% floor lifts empty sky over their noise threshold of S/N 2 (sky reads 2.5 at a peak of 250), which is then
    weighted as source. Pass ``minimum_percent=0.0`` for those: negative values are set to 0 and nothing else
    changes.

    The raw per-galaxy images are cached to the result's own ``files/`` folder on first computation
    (``galaxy_images_model.fits`` / ``galaxy_images_snr.fits``; each dataset of a multi-dataset fit has its own
    folder, ``analyses/analysis_<i>/files``) and loaded from there on every later call —
    computing them rebuilds the result's maximum log likelihood fit, which on a resumed pipeline pays a fresh
    JIT compile plus (for pixelized fits) an inversion, and dominates SLaM resume overhead
    (autolens_profiling#70). Results with no on-disk output (e.g. ``NullPaths``) always compute.

    The folder's identifier encodes the model and the search but not the data, so the file may have been written for
    another dataset with the same model: a new reduction, another mask, or the exposures of a multi-dataset fit in
    another order. It therefore stores a digest of everything the images depend on (``result_digest_from``: the
    data, noise map, mask, pixel geometry, PSF and uv-coordinates, the maximum log likelihood instance, and the
    analysis' adapt images, settings and cosmology). A file with another digest, or an older one without a digest, is
    not used: the images are computed once more and replace it, on disk and in the search's zip. The mask, row order
    (``Header.rows_native``) and sky frame it stores are checked too. None of this rebuilds the maximum log likelihood
    fit (PyAutoGalaxy#516, PyAutoFit#1414).

    Parameters
    ----------
    result
        The result of a previous model-fit, providing per-galaxy subtracted signal-to-noise maps and model images.
    use_model_images
        If True, use the model images of the galaxies. If False (the default), use their subtracted
        signal-to-noise maps, which have already been divided by the noise map.
    minimum_percent
        The fraction of each image's maximum it is floored at. None (the default) uses the config value
        ``general.adapt.adapt_minimum_percent`` (0.01). ``0.0`` gives the images before the floor, with negative
        values set to 0: the input for `HilbertSNR` and `soft_snr_maps_from` (see also `galaxy_snr_maps_from`).

    Returns
    -------
    A dictionary mapping galaxy paths to subtracted signal-to-noise maps by default, or model images when
    use_model_images is True, floored at ``minimum_percent`` of each image's maximum in either mode.
    """
    if minimum_percent is None:
        adapt_minimum_percent = conf.instance["general"]["adapt"]["adapt_minimum_percent"]
    else:
        adapt_minimum_percent = minimum_percent

    from autogalaxy.analysis.result_digest import result_digest_from

    if isinstance(result, CombinedResult):
        # The result of a multi-dataset fit gives the images of its first dataset, so it is cached as that one's.
        result = result[0]

    cache_files = cache_files_from(result)
    digest = None
    if cache_files is not None:
        digest = result_digest_from(
            result, images="model" if use_model_images else "signal_to_noise"
        )
        if digest is None:
            cache_files = None

    cache_path = None
    if cache_files is not None:
        name = "galaxy_images_model" if use_model_images else "galaxy_images_snr"
        cache_path = cache_files.path / f"{name}.fits"

    rows_native = _result_rows_native(result)
    sky_frame = _result_sky_frame(result)
    mask = getattr(result, "mask", None)
    try:
        raw_image_dict = _galaxy_image_dict_from_cache(
            cache_path,
            mask=mask,
            result=result,
            rows_native=rows_native,
            sky_frame=sky_frame,
            digest=digest,
        )
    except (OSError, TypeError, ValueError) as e:
        # Half a file, from a writer that was killed before files were written whole.
        logger.warning(f"The cached galaxy images at {cache_path} cannot be read: {e}")
        raw_image_dict = None

    if raw_image_dict is None:
        raw_image_dict = {}

        for path, galaxy in result.path_galaxy_tuples:
            if use_model_images:
                image = result.model_image_galaxy_dict[path]
            else:
                image = result.subtracted_signal_to_noise_map_galaxy_dict[path]

            # The images are on the data's grid, so they carry the data's row provenance.
            raw_image_dict[path] = _with_rows_native(
                image=_on_result_mask(image, mask),
                rows_native=rows_native,
                sky_frame=sky_frame,
            )

        if cache_path is not None:
            _galaxy_image_dict_to_cache(
                cache_path,
                raw_image_dict,
                sky_frame=sky_frame,
                digest=digest,
                cache_files=cache_files,
            )

    galaxy_name_image_dict = {}

    for path, galaxy_image in raw_image_dict.items():
        # Floor a copy: computed without a cache, these arrays are the result's own, and flooring them in place
        # would change what every later call on the same result returns (e.g. a later ``minimum_percent=0.0``).
        galaxy_image = galaxy_image.copy()

        minimum_galaxy_value = adapt_minimum_percent * np.max(galaxy_image.array)
        galaxy_image[galaxy_image < minimum_galaxy_value] = minimum_galaxy_value

        galaxy_name_image_dict[path] = galaxy_image

    return galaxy_name_image_dict


def galaxy_snr_maps_from(result) -> Dict[str, aa.Array2D]:
    """
    Returns each galaxy's signal-to-noise (S/N) map from a previous fit: the data minus the model images of every
    other galaxy, divided by the noise map, with negative values set to 0 and no other floor.

    For an interferometer fit, which has no per-pixel image-plane noise map, each map is instead the galaxy's
    model image rescaled so its peak equals the peak of the galaxy's dirty matched-filter S/N (S/N per synthesised
    beam), from `FitInterferometer.galaxy_signal_to_noise_map_dict`.

    This is the input the `HilbertSNR` image mesh and `soft_snr_maps_from` expect. It is
    ``galaxy_name_image_dict_via_result_from(result=result, minimum_percent=0.0)``: the same maps the default adapt
    images are built from (and cached as ``files/galaxy_images_snr.fits``), before the 1% minimum-percent floor,
    which above a peak S/N of 200 lifts empty sky over S/N 2.

    Parameters
    ----------
    result
        The result of a previous model-fit.

    Returns
    -------
    A dictionary mapping each galaxy's path name (e.g. ``"('galaxies', 'source')"``) to its S/N map.
    """
    return galaxy_name_image_dict_via_result_from(result=result, minimum_percent=0.0)


def soft_snr_maps_from(
    snr_maps: Dict[str, aa.Array2D],
    galaxy_names: Optional[List[str]] = None,
) -> Dict[str, aa.Array2D]:
    """
    Returns the maps to give adaptive regularizations (e.g. `AdaptSplit`) so they adapt to the same signal as the
    `HilbertSNR` image mesh: each S/N map passed through `aa.image_mesh.soft_snr_map_from`
    (``(x / (x + 3)) ** 2`` with ``x = max(S/N - 2, 0)``, floored at 1% of its maximum).

    The regularization schemes are unchanged; only the map they are given changes. `AdaptImages.from_result` does
    this (and builds the meshes) in one call:

        image_mesh = ag.image_mesh.HilbertSNR(pixels=1000, edge_pixels=30)
        adapt_images = ag.AdaptImages.from_result(result=result, image_mesh={"source": image_mesh})

    Parameters
    ----------
    snr_maps
        Galaxy path name -> S/N map, e.g. from `galaxy_snr_maps_from`.
    galaxy_names
        The galaxies to transform, as full path names or short names (e.g. ``"source"``); the others are returned
        unchanged. None (the default) transforms every galaxy.

    Returns
    -------
    A new dictionary with the same keys.
    """
    from autoarray.structures.arrays.orientation import rows_native_from, sky_frame_from

    selected = None
    if galaxy_names is not None:
        selected = {galaxy_name_key_from(name, list(snr_maps)) for name in galaxy_names}

    soft_maps = {}

    for name, snr_map in snr_maps.items():
        if selected is not None and name not in selected:
            soft_maps[name] = snr_map
            continue

        # A soft map is on its S/N map's grid, so it carries the S/N map's row provenance (read by the FITS writers)
        # and sky frame.
        soft_maps[name] = _with_rows_native(
            image=aa.Array2D(
                values=aa.image_mesh.soft_snr_map_from(np.asarray(snr_map.array)),
                mask=snr_map.mask,
            ),
            rows_native=rows_native_from(snr_map),
            sky_frame=sky_frame_from(snr_map),
        )

    return soft_maps


def _galaxy_path_forms(key: str) -> List[str]:
    """
    The names a galaxy path key can be written as: the full key (``"('galaxies', 'source')"``), the dotted path
    (``"galaxies.source"``) and the galaxy's own name (``"source"``).
    """
    import ast

    forms = [key]
    try:
        path = ast.literal_eval(key)
    except (ValueError, SyntaxError):
        return forms
    if isinstance(path, tuple) and path and all(isinstance(part, str) for part in path):
        forms += [".".join(path), path[-1]]
    return forms


def galaxy_name_key_from(name: str, keys: List[str]) -> str:
    """
    Returns the full galaxy path key in ``keys`` that ``name`` refers to.

    ``name`` may be the full key (``"('galaxies', 'source')"``), the dotted path (``"galaxies.source"``) or the
    galaxy's own name (``"source"``). A short name that matches more than one galaxy (e.g. two galaxies called
    ``"source"`` in different collections) raises an error; use the full or dotted form then.

    Parameters
    ----------
    name
        The name as written by the user.
    keys
        The full path keys to resolve against (e.g. ``str(path)`` of every galaxy in the model).
    """
    keys = [str(key) for key in keys]
    if name in keys:
        return name

    matches = [key for key in keys if name in _galaxy_path_forms(key)]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise KeyError(f"No galaxy called {name!r}; the galaxies are {keys}.")
    raise KeyError(
        f"{name!r} matches more than one galaxy ({matches}); use the full or dotted path name."
    )


def _resolved_name_dict(name_dict: Optional[Dict], keys: List[str]) -> Optional[Dict]:
    """
    ``name_dict`` with every short key (``"source"``, ``"galaxies.source"``) replaced by the full galaxy path key it
    refers to. A key that names no galaxy in ``keys`` is kept as it is (and, as before short keys existed, simply
    matches nothing); a short key naming more than one galaxy raises.
    """
    if name_dict is None:
        return None

    resolved = {}
    for name, value in name_dict.items():
        name = str(name)
        try:
            name = galaxy_name_key_from(name, keys)
        except KeyError as exc:
            if "more than one galaxy" in str(exc):
                raise
        resolved[name] = value
    return resolved


class AdaptImages:
    def __init__(
        self,
        galaxy_image_dict: Optional[Dict[Galaxy, aa.Array2D]] = None,
        galaxy_name_image_dict: Optional[Dict[Tuple[str, ...], aa.Array2D]] = None,
        galaxy_image_plane_mesh_grid_dict: Optional[Dict[Galaxy, aa.Array2D]] = None,
        galaxy_name_image_plane_mesh_grid_dict: Optional[
            Dict[Tuple[str, ...], aa.Grid2DIrregular]
        ] = None,
        galaxy_path_list: Optional[List[str]] = None,
    ):
        """
        Contains the adapt-images which are used to make a pixelization's mesh and regularization adapt to the
        reconstructed galaxy's morphology.

        Pixelization image-mesh objects (e.g. `KMeans`, `Hilbert`) adapt the distribution of pixels to the observed
        image's brightness and therefore to the reconstructed source's morphology.

        Certain regularization schemes (e.g. `Adapt`) adapt their regularization coefficients to the
        reconstructed source's morphology.

        These adaptive schemes use "adapt-images", which are images of each galaxy (e.g. the lens and source of a
        strong lens) estimated via an earlier model-fit.

        The adapt-images are stored as the model-image of each galaxy in a model (e.g. the lens and source for a
        strong lens). They are stored as a dictionary mapping each instance of the galaxy to its model-image.

        For model-fitting, the galaxy instances are updated for every iteration of the non-linear search. This means
        an `AdaptImages` instance cannot be passed directly to an `Analysis` class, as the galaxy instances need to be
        updated for every iteration of the non-linear search.

        A dictionary mapping the path name of each galaxy (e.g. "('galaxies', 'lens')", or in short "lens") to its model-image is therefore used
        which is called inside the `log_likelihood_function` o map the model-image of each galaxy to the galaxy
        instance of that iteration's specific model.

        Parameters
        ----------
        galaxy_image_dict
            A dictionary associating each galaxy instance to an image of only that galaxy (e.g. for a strong lens
            one entry will map an instance of the source galaxy entry to an image of the lensed source.
        galaxy_name_image_dict
            A dictionary associating each galaxy path name (e.g. "('galaxies', 'source')", or in short "source"
            or "galaxies.source") to an image of only that
            galaxy (e.g. for a strong lens the `source` entry is an image of the lensed source, without the lens light).
        """

        self.galaxy_image_dict = galaxy_image_dict
        self.galaxy_name_image_dict = galaxy_name_image_dict

        self.galaxy_image_plane_mesh_grid_dict = galaxy_image_plane_mesh_grid_dict
        self.galaxy_name_image_plane_mesh_grid_dict = (
            galaxy_name_image_plane_mesh_grid_dict
        )

        # Parallel to the analysis-time galaxies list (as built by
        # ``Analysis.galaxies_via_instance_from``). Populated by
        # ``updated_via_instance_from`` and used by ``image_for_galaxy`` to
        # recover the galaxy's path-tuple key after a JAX unflatten has produced
        # fresh ``Galaxy`` objects whose hashes no longer match
        # ``galaxy_image_dict`` keys.
        self.galaxy_path_list = galaxy_path_list

    @classmethod
    def from_result(
        cls,
        result,
        image_mesh: Optional[Dict[str, "aa.AbstractImageMesh"]] = None,
        mask: Optional[aa.Mask2D] = None,
    ) -> "AdaptImages":
        """
        Returns the adapt images for the next model-fit of a pipeline, in one call, from the result of the previous
        one: each galaxy's S/N map (`galaxy_snr_maps_from`), the image-plane mesh grid of every galaxy listed in
        ``image_mesh`` drawn from its S/N map, and the soft S/N maps (`soft_snr_maps_from`) the adaptive
        regularizations (e.g. `AdaptSplit`) adapt to.

            image_mesh = ag.image_mesh.HilbertSNR(pixels=1000, edge_pixels=30)
            adapt_images = ag.AdaptImages.from_result(result=result, image_mesh={"source": image_mesh})

            mesh = ag.mesh.Delaunay(pixels=image_mesh.pixels, zeroed_pixels=image_mesh.edge_pixels)

        This is the recommended set-up with `HilbertSNR`. For the older peak-normalised set-up (`Hilbert` with
        ``weight_power`` / ``weight_floor`` on the floored S/N map), build `AdaptImages` directly from
        `galaxy_name_image_dict_via_result_from`.

        It works for imaging and interferometer results alike. For an interferometer fit each galaxy's S/N map is
        its real-space model image rescaled so its peak equals the peak of its dirty matched-filter S/N (the
        naturally weighted dirty image of its model visibilities divided by the dirty noise level
        `1 / sqrt(sum_k 1 / sigma_k^2)`, i.e. S/N per synthesised beam; see
        `FitInterferometer.galaxy_signal_to_noise_map_dict`). The maps are then in absolute S/N, as `HilbertSNR`
        and `soft_snr_maps_from` expect, so no S/N clip is needed.

        Parameters
        ----------
        result
            The result of the previous model-fit.
        image_mesh
            Galaxy name -> the image mesh to draw that galaxy's mesh grid with. Names may be short (``"source"``),
            dotted (``"galaxies.source"``) or full (``"('galaxies', 'source')"``). Edge points are appended when the
            image mesh has ``edge_pixels``. None draws no mesh grids.
        mask
            The mask the mesh grids are drawn on; defaults to the result's mask.
        """
        snr_maps = galaxy_snr_maps_from(result=result)

        mesh_grid_dict = None
        if image_mesh is not None:
            mask = mask if mask is not None else result.mask
            keys = list(snr_maps)
            mesh_grid_dict = {}
            for name, mesh in image_mesh.items():
                key = galaxy_name_key_from(name, keys)
                mesh_grid_dict[key] = mesh.image_plane_mesh_grid_from(
                    mask=mask, adapt_data=snr_maps[key]
                )

        return cls(
            galaxy_name_image_dict=soft_snr_maps_from(snr_maps),
            galaxy_name_image_plane_mesh_grid_dict=mesh_grid_dict,
        )

    @property
    def mask(self) -> aa.Mask2D:
        """
        The mask of the adapt images.
        """
        try:
            return list(self.galaxy_image_dict.values())[0].mask
        except AttributeError:
            return list(self.galaxy_name_image_dict.values())[0].mask

    @cached_property
    def model_image(self) -> aa.Array2D:
        """
        The model-image is the sum of all individual galaxy images in the image dictionary.

        This is computed by summing the model-image of each individual adapt galaxy contained in the dictionary.
        """
        adapt_model_image = aa.Array2D(
            values=np.zeros(self.mask.pixels_in_mask),
            mask=self.mask,
        )

        try:
            for path in self.galaxy_image_dict.keys():
                adapt_model_image += self.galaxy_image_dict[path]
        except AttributeError:
            for path in self.galaxy_name_image_dict.keys():
                adapt_model_image += self.galaxy_name_image_dict[path]

        return adapt_model_image

    def updated_via_instance_from(
        self,
        instance,
        dataset_model: Optional["aa.DatasetModel"] = None,
        mask=None,
        galaxies: Optional[List["Galaxy"]] = None,
        xp=np,
    ) -> "AdaptImages":
        """
        Returns adapt-images which have been updated to map galaxy instances instead of galaxy names.

        For model-fitting, the galaxy instances are updated for every iteration of the non-linear search. This means
        an `AdaptImages` instance cannot be passed directly to an `Analysis` class, as the galaxy instances need to be
        updated for every iteration of the non-linear search.

        A dictionary mapping the path name of each galaxy (e.g. "('galaxies', 'lens')", or in short "lens") to its model-image is therefore used
        which is called inside the `log_likelihood_function` o map the model-image of each galaxy to the galaxy
        instance of that iteration's specific model.

        This function is also called when loading an `AdaptImages` instance from a PyAutoFit database, as the
        galaxy instances are also created on-fly from the database. Database images do not have a mask, so it is
        also applied to the adapt images on-the-fly during database loading.

        When a ``dataset_model`` is supplied with a non-trivial ``grid_offset`` or ``grid_rotation_angle``, the cached
        ``galaxy_name_image_plane_mesh_grid_dict`` entries are transformed into the same frame as the dataset's
        image-plane grid (which ``FitDataset.grids`` rotates by the same amount). Without this transform the cached
        mesh and the data grid would sit in different frames, producing a misaligned source reconstruction.

        Parameters
        ----------
        instance
            The instance of the model-fit (e.g. in a non-linear search) which is used to update the adapt images.
        dataset_model
            The dataset model whose ``grid_offset`` and ``grid_rotation_angle`` are applied to cached mesh grids so
            they remain consistent with the rotated/shifted data grid produced by ``FitDataset.grids``. If ``None``,
            the cached mesh grids are passed through unchanged.
        mask
            A mask which can be applied to the adapt images, which is used when setting up the adaptive images
            via the aggregator and autofit database tools.
        galaxies
            Optional list of galaxies in the order used by the calling ``Analysis`` (i.e. the list passed to
            ``FitImaging`` / ``Tracer``). When provided, a parallel ``galaxy_path_list`` is populated so that
            ``image_for_galaxy`` can recover the path-tuple key for each galaxy after JAX has unflattened the
            galaxy instances into fresh objects. When ``None`` the path list is populated in ``path_instance_tuples_for_class``
            order, which matches ``Analysis.galaxies_via_instance_from`` for the common case (no
            ``extra_galaxies`` / ``scaling_galaxies``).
        xp
            Array backend (``numpy`` or ``jax.numpy``) used when transforming cached mesh grids.

        Returns
        -------

        """
        from autogalaxy.galaxy.galaxy import Galaxy

        path_by_id = {
            id(galaxy): str(galaxy_name)
            for galaxy_name, galaxy in instance.path_instance_tuples_for_class(Galaxy)
        }

        # Keys may be written short ("source", "galaxies.source"); resolve them to the full path keys once.
        galaxy_keys = list(path_by_id.values())
        resolved = AdaptImages(
            galaxy_name_image_dict=_resolved_name_dict(
                self.galaxy_name_image_dict, galaxy_keys
            ),
            galaxy_name_image_plane_mesh_grid_dict=_resolved_name_dict(
                self.galaxy_name_image_plane_mesh_grid_dict, galaxy_keys
            ),
        )

        galaxy_image_dict = None

        if resolved.galaxy_name_image_dict is not None:

            galaxy_image_dict = {}

            for galaxy_name, galaxy in instance.path_instance_tuples_for_class(Galaxy):
                galaxy_name = str(galaxy_name)

                if galaxy_name in resolved.galaxy_name_image_dict:
                    galaxy_image_dict[galaxy] = resolved.galaxy_name_image_dict[galaxy_name]

            if mask is not None:
                for key, image in galaxy_image_dict.items():
                    galaxy_image_dict[key] = aa.Array2D(values=image, mask=mask)

        galaxy_image_plane_mesh_grid_dict = None

        if resolved.galaxy_name_image_plane_mesh_grid_dict is not None:

            galaxy_image_plane_mesh_grid_dict = {}

            for galaxy_name, galaxy in instance.path_instance_tuples_for_class(Galaxy):
                galaxy_name = str(galaxy_name)

                if galaxy_name in resolved.galaxy_name_image_plane_mesh_grid_dict:
                    cached_mesh = resolved.galaxy_name_image_plane_mesh_grid_dict[galaxy_name]
                    if dataset_model is not None:
                        cached_mesh = dataset_model.transformed_grid_from(cached_mesh, xp=xp)
                    galaxy_image_plane_mesh_grid_dict[galaxy] = cached_mesh

        if galaxies is not None:
            galaxy_path_list = [path_by_id.get(id(g)) for g in galaxies]
        else:
            galaxy_path_list = [
                str(galaxy_name)
                for galaxy_name, _ in instance.path_instance_tuples_for_class(Galaxy)
            ]

        return AdaptImages(
            galaxy_image_dict=galaxy_image_dict,
            galaxy_image_plane_mesh_grid_dict=galaxy_image_plane_mesh_grid_dict,
            galaxy_name_image_dict=resolved.galaxy_name_image_dict,
            galaxy_name_image_plane_mesh_grid_dict=resolved.galaxy_name_image_plane_mesh_grid_dict,
            galaxy_path_list=galaxy_path_list,
        )

    def image_for_galaxy(
        self, galaxy: "Galaxy", galaxies: Optional[List["Galaxy"]] = None
    ) -> Optional[aa.Array2D]:
        """
        Return the adapt image for ``galaxy``, robust to JAX ``jit`` boundaries.

        ``galaxy_image_dict`` is keyed by the trace-time ``Galaxy`` instances. After ``jax.jit`` has flattened
        and unflattened a ``FitImaging``, the galaxies inside it are fresh Python objects whose ``__hash__``
        differs from the trace-time keys, so a direct lookup misses. This helper falls back to the path-tuple
        keyed ``galaxy_name_image_dict`` using ``galaxy_path_list`` to map the post-unflatten galaxy back to
        its trace-time path.

        Returns ``None`` when no adapt image is associated with the galaxy.
        """
        try:
            return self.galaxy_image_dict[galaxy]
        except (AttributeError, KeyError, TypeError):
            pass

        path = self._path_for_galaxy(galaxy, galaxies)
        if path is None or self.galaxy_name_image_dict is None:
            return None
        return self.galaxy_name_image_dict.get(path)

    def image_plane_mesh_grid_for_galaxy(
        self,
        galaxy: "Galaxy",
        galaxies: Optional[List["Galaxy"]] = None,
        dataset_model: Optional["aa.DatasetModel"] = None,
        xp=np,
    ) -> Optional[aa.Grid2DIrregular]:
        """
        Return the image-plane mesh grid for ``galaxy``, robust to JAX ``jit`` boundaries.

        Companion to :meth:`image_for_galaxy` for ``galaxy_image_plane_mesh_grid_dict`` /
        ``galaxy_name_image_plane_mesh_grid_dict``.

        The grids keyed by galaxy were already moved into the frame of the dataset's transformed grid, by
        :meth:`updated_via_instance_from`. Those keyed by path never are, so when the galaxy is not found (e.g. the
        fit crossed a ``jit`` boundary or was reloaded by the aggregator) the ``dataset_model`` of the fit moves them.
        """
        try:
            return self.galaxy_image_plane_mesh_grid_dict[galaxy]
        except (AttributeError, KeyError, TypeError):
            pass

        path = self._path_for_galaxy(galaxy, galaxies)
        if path is None or self.galaxy_name_image_plane_mesh_grid_dict is None:
            return None

        mesh_grid = self.galaxy_name_image_plane_mesh_grid_dict.get(path)

        if dataset_model is None:
            return mesh_grid

        return dataset_model.transformed_grid_from(mesh_grid, xp=xp)

    def _path_for_galaxy(
        self, galaxy: "Galaxy", galaxies: Optional[List["Galaxy"]]
    ) -> Optional[str]:
        if not self.galaxy_path_list or galaxies is None:
            return None
        for index, candidate in enumerate(galaxies):
            if candidate is galaxy:
                if index < len(self.galaxy_path_list):
                    return self.galaxy_path_list[index]
                return None
        return None
