"""
A digest of everything the values computed from a finished fit depend on.

The images and positions a result passes to the next search are cached in the output of its fit
(`af.Result.cache_files`). The folder's identifier encodes the model and the search but not the data, so the file
there may have been written for another dataset, or for the same exposures in another order. A cache file therefore
stores this digest, and a file whose digest differs, or which has none, is not used.

The digest is the same in every process, for NumPy and JAX arrays, and for a dataset written to FITS and loaded again:
numbers are rounded to single precision and hashed as little-endian bytes.
"""
import enum
import hashlib
import inspect
import logging
import numbers
import weakref
from typing import Any, Dict, Optional

import numpy as np

import autofit as af
import autoarray as aa

from autoarray.abstract_ndarray import AbstractNDArray
from autofit.mapper.identifier import Identifier
from autonerves.tools.decorators import cached_property_names

logger = logging.getLogger(__name__)

# Part of every digest: increase it when a change to the calculations below, or to what is cached, means that the
# files written before cannot be used.
# 2: the signal-to-noise maps of a PyAutoLens fit no longer include the background sky.
_DIGEST_VERSION = 2

# The digest of a dataset with at least this many bytes is kept for as long as the dataset exists. A smaller one takes
# a few milliseconds and is computed every time, which also sees an array that was changed in place.
_KEEP_DIGEST_BYTES = 2**25

_CHUNK = 2**18

_DATASET_NAMES = (
    "data",
    "noise_map",
    "noise_covariance_matrix",
    "mask",
    "over_sample_size_lp",
    "over_sample_size_pixelization",
    "convolve_over_sample_size_lp",
    "convolve_over_sample_size_pixelization",
    "uv_wavelengths",
    "primary_beam_slim",
    "sky_frame",
)

# How the fit is computed, not what it is of: a setup may be chosen by the machine, and no value depends on it beyond
# rounding.
_ANALYSIS_NAMES = (
    "adapt_images",
    "adapt_images_list",
    "band_list",
    "reference_index",
    "settings",
    "cosmology",
)

# Unique to a process, or a name only.
_IGNORED_NAMES = frozenset({"id", "label", "paths"})


class _Digest:
    def __init__(self):
        self._hash = hashlib.sha256()
        self._open = []

    def hexdigest(self) -> str:
        return self._hash.hexdigest()

    def tag(self, *parts):
        """
        Add short values that are exact, each with its length so that no two sequences read alike.
        """
        for part in parts:
            part = str(part).encode("utf-8")
            self._hash.update(f"{len(part)}:".encode())
            self._hash.update(part)

    def add(self, value: Any):
        if value is None:
            self.tag("none")
        elif isinstance(value, (bool, np.bool_)):
            self.tag("bool", int(value))
        elif isinstance(value, (str, bytes)):
            self.tag("text", value)
        elif isinstance(value, enum.Enum):
            self.tag("enum", type(value).__qualname__, value.name)
        elif isinstance(value, (numbers.Number, np.generic)):
            self._add_array(np.asarray(value))
        elif inspect.isclass(value) or inspect.isroutine(value):
            self.tag("name", value.__module__, value.__qualname__)
        elif isinstance(value, dict):
            self._add_items("dict", {str(key): item for key, item in value.items()})
        elif isinstance(value, (list, tuple)):
            self.tag("list", len(value))
            for item in value:
                self.add(item)
        elif isinstance(value, AbstractNDArray):
            self._add_structure(value)
        elif hasattr(value, "__array__") and hasattr(value, "dtype"):
            self._add_array(np.asarray(value))
        elif isinstance(value, (set, frozenset)):
            self._add_items("set", {_digest_of(item): None for item in value})
        else:
            self._add_object(value)

    def _add_items(self, kind: str, items: Dict[str, Any]):
        self.tag(kind, len(items))
        for name in sorted(items):
            self.tag(name)
            self.add(items[name])

    def _add_structure(self, value):
        """
        An array, grid, visibilities or mask with the geometry it is on.
        """
        if isinstance(value, aa.Mask2D):
            self.tag("mask", getattr(value, "sky_frame", None))
            self._add_array(np.asarray(value.array, dtype=bool))
            self.add(tuple(value.pixel_scales))
            self.add(tuple(value.origin))
            return

        self.tag("structure")
        self._add_array(np.asarray(getattr(value, "slim", value).array))
        mask = getattr(value, "mask", None)
        self.add(mask if isinstance(mask, aa.Mask2D) else None)

    def _add_array(self, array: np.ndarray):
        self.tag("array", *array.shape)

        flat = array.ravel()

        if array.dtype.kind == "b":
            self._hash.update(np.packbits(flat).tobytes())
            return
        if array.dtype.kind == "c":
            flat = flat.astype(np.complex128, copy=False).view(np.float64)
            self.tag("complex")
        elif array.dtype.kind not in "iuf":
            self.tag(array.dtype.kind, repr(array.tolist()))
            return

        # Scaled by the power of two of the largest value, so single precision neither overflows nor underflows, and
        # rounded, so an array saved in single precision has the digest of the original.
        exponent = 0
        finite = True
        if flat.size > 0:
            limits = float(np.min(flat)), float(np.max(flat))
            finite = bool(np.all(np.isfinite(limits)))
            if not finite:
                values = np.abs(flat[np.isfinite(flat)])
                limits = (float(np.max(values)),) if values.size > 0 else (0.0,)
            mantissa, exponent = np.frexp(max(abs(limit) for limit in limits))
            exponent = int(exponent) + int(np.float32(mantissa) >= 1.0)

        self.tag(exponent)

        for start in range(0, flat.size, _CHUNK):
            chunk = flat[start : start + _CHUNK].astype(np.float64, copy=False)
            # Adding zero makes -0.0 and 0.0 the same.
            chunk = np.ldexp(chunk, -exponent).astype("<f4") + np.float32(0.0)
            if not finite:
                chunk[np.isnan(chunk)] = np.nan
            self._hash.update(chunk.astype("<f4", copy=False).tobytes())

    def _add_object(self, value: Any):
        """
        Any other object, e.g. a galaxy or a light profile: its class, its constructor arguments and its public
        attributes, leaving out values that its cached properties store on it.

        What a class leaves out of the identifier (`__exclude_identifier_fields__`) is left out here too: it is not
        part of what the object is, and may differ in every process, as the `pytree_token` of a linear light profile
        does. Do not list there anything which changes an image.
        """
        cls = type(value)
        self.tag("object", cls.__module__, cls.__qualname__)

        if any(value is other for other in self._open):
            self.tag("repeated")
            return

        attributes = getattr(value, "__dict__", {})
        names = {name for name in attributes if not str(name).startswith("_")}
        names -= cached_property_names(cls)

        for base in cls.__mro__:
            if "__init__" in base.__dict__ and base is not object:
                parameters = inspect.signature(base.__init__).parameters
                names.update(
                    name
                    for name, parameter in parameters.items()
                    if parameter.kind
                    not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)
                    and name != "self"
                )

        names -= _IGNORED_NAMES
        names -= set(getattr(cls, "__exclude_identifier_fields__", ()))

        items = {}
        for name in names:
            for key in (name, f"_{name}"):
                try:
                    items[name] = getattr(value, key)
                    break
                except Exception:
                    continue

        self._open.append(value)
        self._add_items("attributes", items)
        self._open.pop()


def _digest_of(value: Any) -> str:
    digest = _Digest()
    digest.add(value)
    return digest.hexdigest()


def _dataset_items_from(dataset) -> Dict[str, Any]:
    """
    What a fit to `dataset` depends on: the data, noise, mask and pixel geometry, the PSF, and the uv-coordinates (the
    weights of the visibilities are their noise). A dataset without visibilities, or without the arrays at all, holds
    the same information in its sparse terms and operator.
    """
    items = {name: getattr(dataset, name, None) for name in _DATASET_NAMES}

    items["psf"] = getattr(getattr(dataset, "psf", None), "kernel", None)

    if items["data"] is None:
        items["sparse_terms"] = getattr(dataset, "sparse_terms", None)
        items["sparse_operator"] = getattr(dataset, "sparse_operator", None)

    return items


def _bytes_of(value: Any) -> int:
    return int(getattr(getattr(value, "array", value), "nbytes", 0))


_KEPT_DIGESTS = {}


def dataset_digest_from(dataset) -> str:
    """
    The digest of a dataset (see the module docstring), of its values and not of how they are stored.

    That of a large dataset, such as an interferometer dataset of millions of visibilities, is computed once and kept
    with the dataset, and computed again if one of its arrays is replaced by another. Changing the values of a large
    array in place is not seen.
    """
    if not isinstance(dataset, aa.AbstractDataset):
        return _digest_of(dataset)

    items = _dataset_items_from(dataset)

    kept = _KEPT_DIGESTS.get(id(dataset))
    if (
        kept is not None
        and kept[0]() is dataset
        and all(kept[1][name] is value for name, value in items.items())
    ):
        return kept[2]

    digest = _digest_of(items)

    if sum(map(_bytes_of, items.values())) >= _KEEP_DIGEST_BYTES:
        key = id(dataset)
        reference = weakref.ref(dataset, lambda _: _KEPT_DIGESTS.pop(key, None))
        _KEPT_DIGESTS[key] = (reference, items, digest)

    return digest


def result_digest_from(result, **settings) -> Optional[str]:
    """
    The digest of everything a value computed from the maximum log likelihood model of `result` depends on: the
    dataset, or every dataset of a joint fit in order with its reference index; the maximum log likelihood instance
    and the parameters it was made from; and the adapt images, inversion settings and cosmology of the analysis.

    A result without some of these (e.g. a test stub) has a digest of what it does have. If a part cannot be digested
    the result has none, which is logged, and nothing may be cached from it.

    An attribute which only a user's own `Analysis` subclass has is not included, because it may be different in
    every run (a scratch folder, a job number) and nothing would ever be read again. Such a subclass gives its fits
    their own folder with `identifier_tag`, see `AnalysisDataset`.

    Parameters
    ----------
    result
        The result of a fit of one analysis, or one child of a graph fit.
    settings
        The settings of the calculation whose value is cached.

    Returns
    -------
    The digest, 64 hexadecimal characters, or `None`.
    """
    analysis = getattr(result, "analysis", None)
    while isinstance(analysis, af.AnalysisFactor):
        analysis = analysis.analysis

    try:
        dataset_list = getattr(analysis, "dataset_list", None)
        if dataset_list is None:
            dataset_list = [getattr(analysis, "dataset", None)]

        summary = getattr(result, "samples_summary", None)
        parameters = getattr(
            getattr(summary, "max_log_likelihood_sample", None), "kwargs", None
        )
        model = getattr(summary, "model", None)

        return _digest_of(
            {
                "version": _DIGEST_VERSION,
                "analysis_class": type(analysis),
                "datasets": [dataset_digest_from(dataset) for dataset in dataset_list],
                "analysis": {
                    name: getattr(analysis, name, None) for name in _ANALYSIS_NAMES
                },
                "instance": getattr(result, "instance", None),
                "parameters": parameters if isinstance(parameters, dict) else None,
                "model": None if model is None else str(Identifier(model)),
                "settings": settings,
            }
        )
    except Exception as e:
        logger.warning(
            f"The values computed from this result are not cached, because what they depend on could not be "
            f"identified: {type(e).__name__}: {e}"
        )
        return None
