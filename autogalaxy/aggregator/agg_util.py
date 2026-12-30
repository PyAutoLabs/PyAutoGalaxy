"""
Shared utility functions for the **PyAutoGalaxy** aggregator interface.

This module provides low-level helpers used by all dataset-specific aggregator classes
(`ImagingAgg`, `FitImagingAgg`, `GalaxiesAgg`, etc.).  They centralise the logic that
is repeated across every aggregator module so that the higher-level classes stay concise.

Key functions
-------------
- `instance_list_from` — Converts a ``PyAutoFit`` ``Fit`` into the correct list of model
  instances, handling both single-analysis fits and multi-analysis ``FactorGraphModel``
  fits.
- `mask_header_from` — Loads a ``Mask2D`` and its FITS header from a stored dataset file.
  Used whenever a dataset must be reconstructed from the database.
- `adapt_images_from` — Reconstructs ``AdaptImages`` objects from files stored during the
  model-fit.  Needed so that adaptive features (e.g. an ``Hilbert`` image-mesh) reproduce
  the same behaviour on a local machine as on the HPC cluster where the fit was run.
- `mesh_grids_of_planes_list_from` — Loads the pre-computed image-plane mesh grids that
  were saved during the fit, removing any stochastic variation when inspecting results
  offline.
- `dataset_with_setup_from` — Reapplies the compute setup a search wrote to
  ``files/setup.json`` to a reloaded dataset, so a reloaded fit takes the same operator
  route as the search.
"""
from __future__ import annotations
import logging
import numpy as np
from typing import List, Optional

from autonerves.fitsable import ndarray_via_hdu_from

import autofit as af
import autoarray as aa

from autoarray.mask.mask_2d import Mask2DKeys

from autogalaxy.analysis.adapt_images.adapt_images import AdaptImages

logger = logging.getLogger(__name__)


def _is_instance_of_analysis(instance) -> bool:
    """
    Whether an entry of the instance of a ``FactorGraphModel`` is that of an analysis, which has a dataset, as
    opposed to that of a factor which only relates parameters:

    - a ``HierarchicalFactor`` gives one entry per drawn variable, with the distribution and the variable;
    - a factor with a closed form (e.g. ``LinearGaussianFactor``) gives one entry with parameter values only.
    """
    if not isinstance(instance, af.ModelInstance):
        return True

    items = instance.child_items

    if set(items) == {"distribution_model", "drawn_prior"}:
        return False

    return not items or not all(
        isinstance(value, (int, float)) for value in items.values()
    )


def instance_list_from(
    fit: af.Fit, instance: Optional[af.ModelInstance] = None
) -> List[af.ModelInstance]:
    """
    Returns the list of instances of the maximum likelihood model, depending on the model composition and whether
    multiple `Analysis` objects were fitted simultaneously.

    This if loop accounts for 4 scenarios:

    - A single `Analysis` object was fitted, in which case the instance is a single object and converted to a list.

    - Multiple `Analysis` objects were fitted via a `FactorGraphModel`, in which case the instance is a list of
    objects and those of an `Analysis` are returned. The last object (which is the overall `FactorGraphModel`) and
    those of factors without a dataset (e.g. a `HierarchicalFactor`) are left out.

    - A single instance is manually input, in which case it is converted to a list.

    - Multiple `Analysis` objects were fitted via a `FactorGraphModel`, in which case the instance is a list of
    objects and those of an `Analysis` are returned. The last object (which is the overall `FactorGraphModel`) and
    those of factors without a dataset (e.g. a `HierarchicalFactor`) are left out.

    Parameters
    ----------
    fit
        A `PyAutoFit` `Fit` object which contains the results of a model-fit as an entry which has been loaded from
        an output directory or from an sqlite database.
    instance
        An optional instance that overwrites the max log likelihood instance in fit (e.g. for drawing the instance
        randomly from the PDF).

    Returns
    -------
    The list of instances of the maximum likelihood model.
    """

    if instance is None:
        if len(fit.children) == 0:
            return [fit.instance]
        entries = fit.instance[0:-1]
    elif isinstance(list(instance.child_items.values())[-1], af.FactorGraphModel):
        entries = list(instance.child_items.values())[0:-1]
    else:
        return [instance]

    return [entry for entry in entries if _is_instance_of_analysis(entry)]


def mask_header_from(fit, name="dataset"):
    """
    Returns the mask, header and pixel scales of the `PyAutoFit` `Fit` object.

    These quantities are commonly loaded during the aggregator interface therefore this method is used to
    avoid code duplication.

    Parameters
    ----------
    fit
        A `PyAutoFit` `Fit` object which contains the results of a model-fit as an entry which has been loaded from
        an output directory or from an sqlite database.


    Returns
    -------
    The mask, header and pixel scales of the `PyAutoFit` `Fit` object.
    """

    header = aa.Header(header_sci_obj=fit.value(name=name)[0].header)
    pixel_scales_y = header.header_sci_obj[Mask2DKeys.PIXSCAY.value]
    # Files written without a `PIXSCAX` card are assumed to have square pixels.
    pixel_scales = (
        pixel_scales_y,
        header.header_sci_obj.get(Mask2DKeys.PIXSCAX.value, pixel_scales_y),
    )
    origin = (
        header.header_sci_obj[Mask2DKeys.ORIGINY.value],
        header.header_sci_obj[Mask2DKeys.ORIGINX.value],
    )
    mask = aa.Mask2D(
        mask=ndarray_via_hdu_from(fit.value(name=name)[0]),
        pixel_scales=pixel_scales,
        origin=origin,
    )
    # The mask HDU's own row-order card (``PYROWS``) records its provenance, so a re-export declares it again, and
    # its ``PYFRAME`` card the sky frame it was fitted in (``"unknown"`` without the card).
    mask_header = header_for_hdu_from(hdu=fit.value(name=name)[0])
    mask.rows_native = mask_header.rows_native
    mask.sky_frame = mask_header.sky_frame

    return mask, header


def recorded_analysis_tag_from(fit) -> Optional[str]:
    """
    The analysis tag (``Analysis.identifier_tag``) a fit recorded (``files/analysis_tag.json``, or the database
    row's ``analysis_tag`` json), or ``None`` for an untagged fit.
    """
    record = fit.value(name="analysis_tag")
    if isinstance(record, dict):
        return record.get("analysis_tag")
    return None


def check_sky_frames_of_fit(fit, dataset_list, adapt_images_list):
    """
    Raise an ``AnalysisException`` before the aggregator builds a fit from ``fit`` (one entry of ``dataset_list``
    and ``adapt_images_list`` per analysis, i.e. per child of a combined fit) when what it rebuilt is in another sky
    frame than the fit was:

    - each rebuilt dataset must give the analysis tag the fit recorded: a tagged fit whose stored dataset rebuilds
      untagged (or the reverse) would silently refit other pixels. A fit that recorded a tag is checked against the
      dataset's frame (``sky_frame_tag_from``) even while ``SKY_FRAME_IN_IDENTIFIER`` is off; an untagged fit is
      checked against what the identifier would carry now (``sky_frame_identifier_tag_from``);
    - each set of adapt images (and every image's mask) must be in its dataset's frame
      (``check_adapt_images_sky_frame_for``), as checked before the fit.

    A default fit (untagged, every frame ``"unknown"``) always passes. The tag of a model
    (``regularized_light_tag_from``) says nothing about the dataset, so it is ignored.
    """
    from autogalaxy import exc
    from autogalaxy.analysis.analysis.dataset import (
        REGULARIZED_LIGHT_TAG,
        check_adapt_images_sky_frame_for,
        sky_frame_identifier_tag_from,
        sky_frame_tag_from,
    )

    recorded = recorded_analysis_tag_from(fit)

    if recorded is not None:
        tags = [tag for tag in recorded.split(",") if tag != REGULARIZED_LIGHT_TAG]
        recorded = ",".join(tags) or None

    for dataset, adapt_images in zip(dataset_list, adapt_images_list):
        rebuilt = (
            sky_frame_identifier_tag_from(dataset)
            if recorded is None
            else sky_frame_tag_from(dataset)
        )
        if rebuilt != recorded:
            raise exc.AnalysisException(
                f"The fit at {fit} recorded analysis tag {recorded!r}, but its stored dataset rebuilds with tag "
                f"{rebuilt!r} (sky frame {getattr(dataset, 'sky_frame', None)!r}). The stored dataset is not the "
                f"one the fit was run on, so the fit cannot be rebuilt from it."
            )
        check_adapt_images_sky_frame_for(dataset=dataset, adapt_images=adapt_images)


def header_for_hdu_from(hdu, header_sci_obj=None) -> aa.Header:
    """
    The ``Header`` of an array rebuilt from one extension of a stored FITS file (e.g. ``dataset.fits``), recording
    that extension's own row-order card (``PYROWS``).

    Each extension of a stored file can have a different row order (e.g. data loaded ``"native"`` from another
    tool's file with a library-built PSF), so it is read per extension, never from the primary header alone: a
    rebuilt array then declares the row order it was written with when it is exported again. The extension's
    ``PYFRAME`` card (a known sky frame) is restored as ``sky_frame``, so a rebuilt dataset is in the frame it was
    fitted in and a refit gets the same identifier.
    """
    return aa.Header.from_row_card(
        hdu_header=hdu.header, header_sci_obj=header_sci_obj, restore_sky_frame=True
    )


def adapt_images_from(
    fit: af.Fit,
) -> List[AdaptImages]:
    """
    Updates adaptive images when loading the galaxies from a `PyAutoFit` loaded directory `Fit` or sqlite
    database `Fit` object.

    This function ensures that if adaptive features (e.g. an `Hilbert` image-mesh) are used in a model-fit,
    they work when using the database to load and inspect the results of the model-fit.

    Parameters
    ----------
    fit
        A `PyAutoFit` `Fit` object which contains the results of a model-fit as an entry which has been loaded from
        an output directory or from an sqlite database.
    galaxies
        A list of galaxies corresponding to a sample of a non-linear search and model-fit.

    Returns
    -------
    A list of galaxies associated with a sample of the non-linear search with adaptive images associated with them.
    """

    parent_fit = fit
    fit_list = [fit] if not fit.children else fit.children

    adapt_images_list = []

    for index, fit in enumerate(fit_list):
        # Per fit, not from the parent of a combined fit: each child keeps its own adapt images (under
        # ``analyses/analysis_<i>/image``), which the parent need not hold. A fit without them gives ``None``.
        adapt_hdu_list = fit.value(name="adapt_images")

        if adapt_hdu_list is None:
            adapt_images_list.append(None)
            continue

        mask, header = mask_header_from(fit=fit, name="adapt_images")

        galaxy_name_image_dict = {}

        for i, value in enumerate(adapt_hdu_list[1:]):
            adapt_image = aa.Array2D.no_mask(
                values=ndarray_via_hdu_from(value),
                pixel_scales=mask.pixel_scales,
                header=header_for_hdu_from(
                    hdu=value, header_sci_obj=header.header_sci_obj
                ),
                origin=mask.origin,
            )
            adapt_image = adapt_image.apply_mask(mask=mask)

            galaxy_name_image_dict[value.header["EXTNAME"].lower()] = adapt_image

        # `fits_adapt_images` writes `adapt_image_plane_mesh_grids.fits` only when the adapt images hold
        # image-plane mesh grids. Meshes that need none (e.g. the rectangular adapt meshes) write no file, so
        # the reload keeps the dictionary `None`, as it was when the search saved it.
        galaxy_name_image_plane_mesh_grid_dict = None

        mesh_grid_hdu_list = fit.value(name="adapt_image_plane_mesh_grids")

        if mesh_grid_hdu_list is not None:
            galaxy_name_image_plane_mesh_grid_dict = {}

            for value in mesh_grid_hdu_list[1:]:

                adapt_image_plane_mesh_grid = aa.Grid2DIrregular(
                    values=value.data.astype("float"),
                )

                galaxy_name_image_plane_mesh_grid_dict[
                    value.header["EXTNAME"].lower()
                ] = adapt_image_plane_mesh_grid

        if fit.model is not None:
            instance = fit.model.instance_from_prior_medians(ignore_assertions=True)
        else:
            # A child of a combined fit stores no model of its own. The names of its adapt images are the paths of
            # the galaxies in the model of its analysis: an entry of the combined fit's model for a graph, otherwise
            # the combined fit's model itself.
            instance = parent_fit.model.instance_from_prior_medians(
                ignore_assertions=True
            )
            instance_list = instance_list_from(fit=parent_fit, instance=instance)

            if len(instance_list) == len(fit_list):
                instance = instance_list[index]

        adapt_images = AdaptImages(
            galaxy_name_image_dict=galaxy_name_image_dict,
            galaxy_name_image_plane_mesh_grid_dict=galaxy_name_image_plane_mesh_grid_dict,
        )

        adapt_images = adapt_images.updated_via_instance_from(
            instance=instance,
            mask=mask,
        )

        adapt_images_list.append(adapt_images)

    return adapt_images_list


def mesh_grids_of_planes_list_from(
    fit: af.Fit, total_fits: int
) -> List[Optional[aa.Grid2D]]:
    """
    Returns the image-plane pixelization grid(s) used by the fit.

    A subset of image-mesh objects (e.g. `Hilbert`, `KMeans`) create the grid of points that act as the mesh
    centres (e.g. the centers of Voronoi cells) in the image-plane. For lensing calculations this may then be
    traced to the source-plane to form the pixelization.

    This calculation can depend on the library used to determine the image-plane grid and may have a random element
    associated with it. This means that performing an analysis on a super computer and then downloading the results
    for inspection on your laptop may produce different image-plane grids, changing the result and quantities like
    the `log_likelihood`.

    By storing this grid as a result in the `files` folder and loading it via the database before creating a fit
    this possible mismatch is removed, ensuring results on a local computer are identical to those computer elsewhere.

    Parameters
    ----------
    fit
        A `PyAutoFit` `Fit` object which contains the results of a model-fit as an entry which has been loaded from
        an output directory or from an sqlite database..
    total_fits
        The total number of `Analysis` objects summed to create the fit.

    Returns
    -------
    The list of image-plane mesh centres used when creating the overall fit.
    """
    if not fit.children:
        return [fit.value(name="preload_mesh_grids_of_planes")]
    else:
        try:
            return fit.child_values(name="preload_mesh_grids_of_planes")
        except AttributeError:
            return [None] * total_fits


def dataset_with_setup_from(fit: af.Fit, dataset):
    """
    Returns a dataset reloaded from a model-fit with the compute setup of that search reapplied, so a fit of
    the reloaded dataset takes the same operator route (e.g. the sparse operator) as the search did.

    The setup is read from ``files/setup.json`` (``fit.value(name="setup")``), the plain dict written by
    `autogalaxy.analysis.setup_util.setup_dict_from` when the analysis was given a ``setup``, and applied
    with ``dataset.apply_setup(setup_id)``. This is best-effort:

    - a search with no ``setup.json`` (no ``setup`` was given) returns the dataset unchanged;
    - an array-free dataset (``dataset.data is None``, rebuilt by ``Interferometer.from_sparse_terms``)
      already carries its operator and is returned unchanged;
    - on success one INFO line says so (`Compute setup: reapplied <setup_id> from the search's setup.json`;
      ``apply_setup`` itself logs nothing);
    - if the setup cannot be applied here (e.g. a JAX sparse setup reloaded without JAX installed, or an
      unreadable file), one warning is logged and the dataset is returned unapplied.

    Parameters
    ----------
    fit
        A `PyAutoFit` `Fit` object (a directory output or sqlite database entry) of one analysis.
    dataset
        The reloaded `Imaging` / `Interferometer` dataset, already masked and over-sampled.
    """
    if getattr(dataset, "data", None) is None:
        return dataset

    try:
        setup_dict = fit.value(name="setup")
    except Exception as e:
        logger.warning(
            f"Aggregator: could not read files/setup.json ({e}); the dataset is reloaded without "
            f"its search's compute setup."
        )
        return dataset

    if setup_dict is None:
        return dataset

    setup_id = setup_dict.get("setup_id") if isinstance(setup_dict, dict) else setup_dict

    try:
        dataset = dataset.apply_setup(setup_id)
    except Exception as e:
        logger.warning(
            f"Aggregator: the search's compute setup {setup_id!r} could not be reapplied to the "
            f"reloaded dataset ({type(e).__name__}: {e}); the dataset is reloaded without it, so a fit "
            f"of it may take a different operator route from the search."
        )
        return dataset

    logger.info(f"Compute setup: reapplied {setup_id} from the search's setup.json")

    return dataset
