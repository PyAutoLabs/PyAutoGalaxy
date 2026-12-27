import logging
import os
from pathlib import Path
import numpy as np

logger = logging.getLogger(__name__)


def _to_lines(*items):
    """Convert multiple line sources into a flat list of (N,2) numpy arrays.

    Each item may be ``None`` (skipped), a list of line-like objects, or a
    single line-like object.  A line-like object is anything that either has
    an ``.array`` attribute or can be coerced to a 2-D numpy array with shape
    ``(N, 2)``.  Items that cannot be converted, or that are empty, are
    silently dropped.

    Parameters
    ----------
    *items
        Any number of line sources to merge.

    Returns
    -------
    list of np.ndarray or None
        A flat list of ``(N, 2)`` arrays, or ``None`` if nothing valid was
        found.
    """
    result = []
    for item in items:
        if item is None:
            continue
        if isinstance(item, list):
            for sub in item:
                try:
                    arr = np.array(sub.array if hasattr(sub, "array") else sub)
                    if arr.ndim == 2 and arr.shape[1] == 2 and len(arr) > 0:
                        result.append(arr)
                except Exception:
                    pass
        else:
            try:
                arr = np.array(item.array if hasattr(item, "array") else item)
                if arr.ndim == 2 and arr.shape[1] == 2 and len(arr) > 0:
                    result.append(arr)
            except Exception:
                pass
    return result or None


def _to_positions(*items):
    """Convert multiple position sources into a flat list of (N,2) numpy arrays.

    Thin wrapper around :func:`_to_lines` — positions and lines share the same
    underlying representation (lists of ``(N, 2)`` coordinate arrays).

    Parameters
    ----------
    *items
        Any number of position sources to merge.

    Returns
    -------
    list of np.ndarray or None
        A flat list of ``(N, 2)`` arrays, or ``None`` if nothing valid was
        found.
    """
    return _to_lines(*items)


def _save_subplot(fig, output_path, output_filename, output_format=None,
                  dpi=300):
    """Save a subplot figure to disk (or show it if output_format/output_path say so).

    For FITS output use the dedicated ``fits_*`` functions instead.
    """
    import matplotlib.pyplot as plt
    from autoarray.plot.utils import _output_mode_save, _conf_output_format, _FAST_PLOTS

    if _output_mode_save(fig, output_filename):
        return

    if _FAST_PLOTS:
        plt.close(fig)
        return

    fmt = output_format[0] if isinstance(output_format, (list, tuple)) else (output_format or _conf_output_format())
    if fmt == "show" or not output_path:
        plt.show()
    else:
        os.makedirs(str(output_path), exist_ok=True)
        fpath = Path(output_path) / f"{output_filename}.{fmt}"
        fig.savefig(fpath, dpi=dpi, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def _resolve_colormap(colormap):
    """Resolve 'default' or None to the autoarray default colormap."""
    if colormap in ("default", None):
        from autoarray.plot.utils import _default_colormap
        return _default_colormap()
    return colormap


def _mask_edge(mask):
    """Convert a mask to the ``(N, 2)`` edge coordinates ``plot_array`` overlays.

    Accepts a ``Mask2D`` (or anything exposing ``derive_grid.edge``) as well as
    coordinates that are already in that form. Mirrors the contract of
    ``autoarray.plot.utils.auto_mask_edge``, returning ``None`` when there is no
    edge to draw.
    """
    if mask is None:
        return None
    try:
        if mask.is_all_false:
            return None
        return np.array(mask.derive_grid.edge.array)
    except AttributeError:
        pass
    try:
        return np.asarray(mask)
    except Exception:
        return None


def norm_from(array, use_log10=False, vmin=None, vmax=None):
    """Build the matplotlib colour norm for *array* from flat arguments.

    This is the flat-API replacement for the removed ``Cmap`` object's
    ``norm_from`` method. It exists so that code drawing its own axes — the
    ``Clicker`` and ``Scribbler`` GUIs — scales colour the same way the
    ``plot_*`` functions do, without needing a plotter object that the public
    namespaces no longer export.

    The behaviour is not defined here: this is a thin delegate to
    ``autoarray.plot.utils.norm_from``, the one implementation every PyAuto
    colour scale is built from. It used to be a third copy of that logic, and
    the copies had diverged — see the autoarray helper's docstring for the
    behaviour and for which divergence was resolved which way. Only the name
    is autogalaxy's, so the GUI callers keep working.

    Parameters
    ----------
    array
        The values being coloured. Only read when *use_log10* is ``True`` and
        no explicit *vmax* is given.
    use_log10
        When ``True`` a ``LogNorm`` is applied, with values clipped at the
        configured ``log10_min_value`` floor.
    vmin, vmax
        Explicit colour-scale limits. When both are ``None`` and *use_log10* is
        ``False``, ``None`` is returned and matplotlib applies its own default.

    Returns
    -------
    matplotlib.colors.Normalize or None
    """
    from autoarray.plot.utils import norm_from as _norm_from

    return _norm_from(array=array, use_log10=use_log10, vmin=vmin, vmax=vmax)


def _resolve_format(output_format):
    """Normalise output_format: accept a list/tuple or a plain string."""
    from autoarray.plot.utils import _conf_output_format

    if isinstance(output_format, (list, tuple)):
        return output_format[0]
    return output_format or _conf_output_format()


def _numpy_grid(grid):
    """Convert a grid-like object to a numpy array, or return None."""
    if grid is None:
        return None
    try:
        return np.array(grid.array if hasattr(grid, "array") else grid)
    except Exception:
        return None


def plot_array(
    array,
    title="",
    output_path=None,
    output_filename="array",
    output_format=None,
    colormap="default",
    use_log10=False,
    vmin=None,
    vmax=None,
    symmetric=False,
    positions=None,
    lines=None,
    line_colors=None,
    grid=None,
    mask=None,
    cb_unit=None,
    ax=None,
    arcsec_after_decimal=None,
    stretch=None,
    north_arrow=False,
    sky_frame=None,
    regions=None,
    region_colors=None,
    region_alpha=0.25,
    region_labels=None,
    dataset_model=None,
):
    """Plot an autoarray ``Array2D`` to file or onto an existing ``Axes``.

    All array preprocessing (zoom, mask-edge extraction, native/extent
    unpacking) is handled internally so callers never need to duplicate it.
    The actual rendering is delegated to ``autoarray.plot.plot_array``.

    Parameters
    ----------
    array
        The ``Array2D`` (or array-like) to plot.
    title : str
        Title displayed above the panel.
    output_path : str or None
        Directory in which to save the figure.  ``None`` → call
        ``plt.show()`` instead.
    output_filename : str
        Stem of the output file name (extension is added from
        *output_format*).
    output_format : str
        File format, e.g. ``"png"`` or ``"pdf"``.
    colormap : str
        Matplotlib colormap name, or ``"default"`` to use the autoarray
        default (``"jet"``).
    stretch : float or None
        Positive asinh linear-width fraction of the colour range. Smaller
        values reveal fainter structure. Incompatible with ``use_log10=True``.
    use_log10 : bool
        If ``True`` apply a log₁₀ stretch to the array values.
    vmin, vmax : float or None
        Explicit colour-bar limits.  Ignored when *symmetric* is ``True``.
    symmetric : bool
        If ``True`` set ``vmin = -vmax`` so that zero maps to the middle of
        the colormap.
    positions : list or array-like or None
        Point positions to scatter-plot over the image.
    lines : list or array-like or None
        Line coordinates to overlay on the image.
    line_colors : list or None
        Colours for each entry in *lines*.
    grid : array-like or None
        An additional grid of points to overlay.
    mask : Mask2D or array-like or None
        A mask whose edge is overlaid as black dots. Pass this when the outline
        wanted is *not* the array's own mask — for an already-masked array the
        edge is derived automatically and this can be left ``None``.
    ax : matplotlib.axes.Axes or None
        Existing ``Axes`` to draw into.  When provided the figure is *not*
        saved — the caller is responsible for saving.
    arcsec_after_decimal : bool or None
        Per-call override of the ``ticks.symbol_over_decimal`` config flag.
        When ``True`` the arcsecond tick labels place the ``″`` symbol over
        the decimal point (``3.″8``) instead of suffixing it (``3.8"``); when
        ``False`` the suffix form is forced.  ``None`` (the default) reads the
        config.
    north_arrow : bool
        Ask for a north (N) and east (E) arrow. Set it only on a panel of the data itself (never a model,
        residual or source-plane panel). It is drawn only when the data's sky frame is ``"north_up"`` and the
        ``general.north_arrow`` config switch is on (see ``autoarray.plot.plot_array``).
    sky_frame : str or None
        The sky frame of *array*. ``None`` reads it from the array (its header, else its mask). Pass it when the
        frame is held elsewhere, e.g. an interferometer dataset's ``sky_frame`` for its dirty image.
    regions : list or None
        Regions to overlay as filled polygons, each a list of ``(N, 2)`` arrays of ``(y, x)``
        coordinates, e.g. ``[mapping.image_contours for mapping in mappings]`` to show the image
        pixels each source-plane region maps to. Each region is drawn in its own colour.
    region_colors : list or None
        The colour of each region, cycled if there are more regions than colours. ``None`` uses
        the autoarray default cycle.
    region_alpha : float
        The alpha of each region's fill; the outline is always drawn opaque.
    region_labels : list or None
        A text label for each region, e.g. ``["1", "2"]``, drawn once on every separate piece of
        the region (every multiple image of a lensed source is labelled).
    dataset_model : aa.DatasetModel or None
        The dataset model of a fit, for a panel of its model image. If it has a grid offset or rotation, how
        far the model is shifted and turned on the image is drawn in its top corners (see
        ``autoarray.plot.utils.draw_grid_transform``).
    """
    from autoarray.plot import plot_array as _aa_plot_array

    colormap = _resolve_colormap(colormap)
    output_format = _resolve_format(output_format)

    if symmetric:
        try:
            arr = array.native.array
        except AttributeError:
            arr = np.asarray(array)
        finite = arr[np.isfinite(arr)]
        abs_max = float(np.max(np.abs(finite))) if len(finite) > 0 else 1.0
        vmin, vmax = -abs_max, abs_max

    _positions_list = positions if isinstance(positions, list) else _to_positions(positions)
    _lines_list = lines if isinstance(lines, list) else _to_lines(lines)

    if ax is not None:
        _output_path = None
    else:
        _output_path = output_path if output_path is not None else "."

    _aa_plot_array(
        array=array,
        ax=ax,
        mask=_mask_edge(mask),
        grid=_numpy_grid(grid),
        positions=_positions_list,
        lines=_lines_list,
        line_colors=line_colors,
        title=title or "",
        colormap=colormap,
        use_log10=use_log10,
        vmin=vmin,
        vmax=vmax,
        stretch=stretch,
        cb_unit=cb_unit,
        arcsec_after_decimal=arcsec_after_decimal,
        north_arrow=north_arrow,
        sky_frame=sky_frame,
        regions=regions,
        region_colors=region_colors,
        region_alpha=region_alpha,
        region_labels=region_labels,
        dataset_model=dataset_model,
        output_path=_output_path,
        output_filename=output_filename,
        output_format=output_format,
    )


def _fits_values_and_header(array):
    """Extract raw numpy values, header dict and row order from an autoarray object.

    Returns ``(values, header_dict, ext_name, rows_native)`` where *header_dict* and
    *ext_name* may be ``None`` for plain arrays. *rows_native* is read from the
    object's provenance (``autoarray.structures.arrays.orientation.rows_native_from``)
    before it is converted to a plain array: ``False`` for an array or mask loaded
    with ``orientation="native"`` from another tool's file (no ``PYROWS`` card),
    ``True`` otherwise (including visibilities and plain arrays).
    """
    from autoarray.structures.visibilities import AbstractVisibilities
    from autoarray.mask.abstract_mask import Mask
    from autoarray.structures.arrays.orientation import rows_native_from

    if isinstance(array, AbstractVisibilities):
        return np.asarray(array.in_array), None, None, True
    if isinstance(array, Mask):
        header = array.header_dict if hasattr(array, "header_dict") else None
        return np.asarray(array.astype("float")), header, "mask", rows_native_from(array)
    if hasattr(array, "native"):
        try:
            header = array.mask.header_dict
        except (AttributeError, TypeError):
            header = None
        return (
            np.asarray(array.native.array).astype("float"),
            header,
            None,
            rows_native_from(array),
        )

    return np.asarray(array), None, None, True


def fits_array(array, file_path, overwrite=False, ext_name=None):
    """Write an autoarray ``Array2D``, ``Mask2D``, or array-like to a ``.fits`` file.

    Handles header metadata (pixel scales, origin) automatically for
    autoarray objects, and declares the row order (``PYROWS``) from the
    object's own provenance: an array or mask loaded with
    ``orientation="native"`` from another tool's file is written without the
    card, everything else is stamped.

    Parameters
    ----------
    array
        The data to write.
    file_path : str or Path
        Full path including filename and ``.fits`` extension.
    overwrite : bool
        If ``True`` an existing file at *file_path* is replaced.
    ext_name : str or None
        FITS extension name.  Auto-detected for masks (``"mask"``).
    """
    from autonerves.fitsable import output_to_fits

    values, header_dict, auto_ext_name, rows_native = _fits_values_and_header(array)
    if ext_name is None:
        ext_name = auto_ext_name

    output_to_fits(
        values=values,
        file_path=file_path,
        overwrite=overwrite,
        header_dict=header_dict,
        ext_name=ext_name,
        rows_native=rows_native,
    )


def plot_grid(
    grid,
    title="",
    output_path=None,
    output_filename="grid",
    output_format=None,
    lines=None,
    ax=None,
    indexes=None,
):
    """Plot an autoarray ``Grid2D`` as a scatter plot.

    Delegates to ``autoarray.plot.plot_grid`` after converting the grid to a
    plain numpy array.

    Parameters
    ----------
    grid
        The ``Grid2D`` (or grid-like) to plot.
    title : str
        Title displayed above the panel.
    output_path : str or None
        Directory in which to save the figure.  ``None`` → call
        ``plt.show()`` instead.
    output_filename : str
        Stem of the output file name.
    output_format : str
        File format, e.g. ``"png"``.
    lines : list or None
        Line coordinates to overlay on the grid plot.
    ax : matplotlib.axes.Axes or None
        Existing ``Axes`` to draw into.
    indexes : list or None
        Groups of grid indexes to highlight, each group drawn in its own colour (see
        ``autoarray.plot.plot_grid``).
    """
    from autoarray.plot import plot_grid as _aa_plot_grid

    output_format = _resolve_format(output_format)

    if ax is not None:
        _output_path = None
    else:
        _output_path = output_path if output_path is not None else "."

    _aa_plot_grid(
        grid=np.array(grid.array if hasattr(grid, "array") else grid),
        ax=ax,
        indexes=indexes,
        title=title or "",
        output_path=_output_path,
        output_filename=output_filename,
        output_format=output_format,
    )


def lines_in_dataset_frame_from(lines, dataset_model, array, origin):
    """
    Map lines from the reference frame, in which galaxies are defined, to the frame of a
    dataset, so that they can be drawn over one of its images.

    Critical curves are computed in the reference frame. A fit with a `dataset_model` maps the
    coordinates of the dataset to that frame with an offset, a rotation or a linear map, so
    the curves must have the inverse transform to be drawn over an image of the dataset.
    Caustics are in the source plane, which has no such transform.

    The transform is read off `DatasetModel.transformed_grid_from`, which is the one the fit
    applies, by mapping three points: it is affine, so they define it.

    An image computed on a transformed grid has the pixels of the dataset, but the origin of its
    mask, and so the axes it is plotted on, are shifted by the offset. The images of a fit are
    put back on the mask of the dataset (`FitDataset.image_in_dataset_frame_from`). If one which
    is not is passed, the lines are shifted by the same amount as its axes.

    Parameters
    ----------
    lines
        A list of lines, each of (y,x) coordinates of shape (N, 2), or `None`.
    dataset_model
        The `DatasetModel` of the fit, or `None`.
    array
        The image the lines are drawn over.
    origin
        The (y,x) origin of the mask of the dataset.

    Returns
    -------
    list or None
        The lines in the frame of the dataset. If there is no transform the input is returned.
    """
    if not lines or dataset_model is None:
        return lines

    from autoarray import Grid2DIrregular

    basis = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    mapped = np.array(
        dataset_model.transformed_grid_from(grid=Grid2DIrregular(basis)).array
    )

    if np.array_equal(mapped, basis):
        return lines

    # The transform is p_ref = p @ matrix + mapped[0], for (y,x) coordinates p in rows.
    inverse = np.linalg.inv(mapped[1:] - mapped[0])
    shift = np.array(array.mask.origin) - np.array(origin)

    return [
        (np.array(line.array if hasattr(line, "array") else line) - mapped[0]) @ inverse
        + shift
        for line in lines
    ]


def _critical_curves_method():
    """Read ``general.critical_curves_method`` from the visualize config.

    Returns ``"marching_squares"`` (the default) or ``"zero_contour"``.
    Any unrecognised value falls back to ``"marching_squares"`` with a warning.
    If ``"zero_contour"`` is requested but ``jax_zero_contour`` is not installed,
    falls back to ``"marching_squares"`` with a warning.
    """
    from autonerves import conf

    try:
        method = conf.instance["visualize"]["general"]["general"]["critical_curves_method"]
    except (KeyError, TypeError):
        method = "marching_squares"

    if method not in ("zero_contour", "marching_squares"):
        logger.warning(
            f"visualize/general.yaml: unrecognised critical_curves_method "
            f"'{method}'. Falling back to 'marching_squares'."
        )
        return "marching_squares"

    if method == "zero_contour":
        try:
            import jax_zero_contour  # noqa: F401
        except ImportError:
            logger.warning(
                "critical_curves_method='zero_contour' requested, but "
                "jax_zero_contour is not installed. It is a default dependency "
                "except on platforms without JAX wheels (e.g. Intel macOS); "
                "install it with `pip install jax_zero_contour` to use this "
                "method. Falling back to 'marching_squares'."
            )
            return "marching_squares"

    return method


def _caustics_from(mass_obj, grid):
    """Compute tangential and radial caustics for a mass object via LensCalc.

    The algorithm used is controlled by ``general.critical_curves_method`` in
    ``visualize/general.yaml``:

    - ``"marching_squares"`` *(default)* — evaluates eigen values on the full *grid* and
      uses marching squares to find the contours.
    - ``"zero_contour"`` traces eigenvalue zero contours directly with
      ``jax_zero_contour``. JAX currently recompiles on every call. The
      automatic 25 × 25 seed grid spans only ±3 arcsec on each axis, so it
      can miss critical curves in group and cluster lenses.

    See the `critical-curve profiling campaign
    <https://github.com/PyAutoLabs/autolens_profiling/blob/main/wiki/campaigns/lens/critical_curves/critical_curves.md>`_.

    Parameters
    ----------
    mass_obj
        Any object understood by ``LensCalc.from_mass_obj`` (e.g. a
        :class:`~autogalaxy.galaxy.galaxies.Galaxies` or autolens ``Tracer``).
    grid : aa.type.Grid2DLike
        The grid on which to evaluate the caustics (used only for the
        ``"marching_squares"`` path; ignored by ``"zero_contour"``).

    Returns
    -------
    tuple[list, list]
        ``(tangential_caustics, radial_caustics)``.
    """
    if os.environ.get("PYAUTO_FAST_PLOTS") == "1":
        return [], []

    from autogalaxy.operate.lens_calc import LensCalc

    od = LensCalc.from_mass_obj(mass_obj)
    method = _critical_curves_method()

    if method == "zero_contour":
        tan_ca = od.tangential_caustic_list_via_zero_contour_from()
        rad_ca = od.radial_caustic_list_via_zero_contour_from()
    else:
        tan_ca = od.tangential_caustic_list_from(grid=grid)
        rad_ca = od.radial_caustic_list_from(grid=grid)

    return tan_ca, rad_ca


def _critical_curves_and_caustics_from(mass_obj, grid):
    """Compute the critical curves and caustics of a mass object together, from one ``LensCalc``.

    Returns exactly what ``_critical_curves_from(mass_obj, grid)`` followed by
    ``_caustics_from(mass_obj, grid)`` return, but on the default
    ``"marching_squares"`` path it computes the lensing Hessian once instead of
    once per curve:

    - one ``LensCalc`` is shared, so its evaluation-grid Hessian cache serves the
      tangential curve, the radial curve and the radial-curve area check;
    - the caustics are traced from the critical curves already found
      (``critical_curve - deflections(critical_curve)``), not found again.

    As in ``_critical_curves_from``, the radial critical curves are ``None``
    unless at least one radial critical-curve area exceeds the grid pixel scale.
    As in ``_caustics_from``, the radial caustics are traced from every radial
    critical curve, without that check.

    The ``"zero_contour"`` path calls the same four methods the two separate
    helpers call, on the one ``LensCalc``. With ``PYAUTO_FAST_PLOTS=1`` all four
    are empty lists.

    Parameters
    ----------
    mass_obj
        Any object understood by ``LensCalc.from_mass_obj`` (e.g. a
        :class:`~autogalaxy.galaxy.galaxies.Galaxies` or autolens ``Tracer``).
    grid : aa.type.Grid2DLike
        Evaluation grid (used only for the ``"marching_squares"`` path).

    Returns
    -------
    tuple[list, list or None, list, list]
        ``(tangential_critical_curves, radial_critical_curves,
        tangential_caustics, radial_caustics)``.
    """
    if os.environ.get("PYAUTO_FAST_PLOTS") == "1":
        return [], [], [], []

    from autogalaxy.operate.lens_calc import LensCalc

    od = LensCalc.from_mass_obj(mass_obj)
    method = _critical_curves_method()

    if method == "zero_contour":
        tan_cc = od.tangential_critical_curve_list_via_zero_contour_from()
        rad_cc = od.radial_critical_curve_list_via_zero_contour_from()
        tan_ca = od.tangential_caustic_list_via_zero_contour_from()
        rad_ca = od.radial_caustic_list_via_zero_contour_from()
        return tan_cc, rad_cc, tan_ca, rad_ca

    tan_cc = od.tangential_critical_curve_list_from(grid=grid)
    rad_cc_all = od.radial_critical_curve_list_from(grid=grid)

    rad_cc = None
    rc_area = od.area_within_curve_list_from(curve_list=rad_cc_all)
    if any(area > grid.pixel_scale for area in rc_area):
        rad_cc = rad_cc_all

    tan_ca = od._caustic_list_from(critical_curve_list=tan_cc)
    rad_ca = od._caustic_list_from(critical_curve_list=rad_cc_all)

    return tan_cc, rad_cc, tan_ca, rad_ca


def _critical_curves_from(mass_obj, grid, tc=None, rc=None):
    """Compute tangential and radial critical curves for a mass object.

    If *tc* is already provided it is returned unchanged (along with *rc*),
    allowing callers to cache the curves across multiple plot calls.

    The algorithm used when *tc* is ``None`` is controlled by
    ``general.critical_curves_method`` in ``visualize/general.yaml``:

    - ``"marching_squares"`` *(default)* — evaluates eigen values on the full *grid* and
      uses marching squares.  Radial critical curves are only computed when at
      least one radial critical-curve area exceeds the grid pixel scale.
    - ``"zero_contour"`` traces eigenvalue zero contours directly with
      ``jax_zero_contour``. JAX currently recompiles on every call. The
      automatic 25 × 25 seed grid spans only ±3 arcsec on each axis, so it
      can miss critical curves in group and cluster lenses.

    See the `critical-curve profiling campaign
    <https://github.com/PyAutoLabs/autolens_profiling/blob/main/wiki/campaigns/lens/critical_curves/critical_curves.md>`_.

    Parameters
    ----------
    mass_obj
        Any object understood by ``LensCalc.from_mass_obj``.
    grid : aa.type.Grid2DLike
        Evaluation grid (used only for the ``"marching_squares"`` path).
    tc : list or None
        Pre-computed tangential critical curves; ``None`` to trigger
        computation.
    rc : list or None
        Pre-computed radial critical curves; ``None`` to trigger computation.

    Returns
    -------
    tuple[list, list or None]
        ``(tangential_critical_curves, radial_critical_curves)``.
    """
    from autogalaxy.operate.lens_calc import LensCalc

    if os.environ.get("PYAUTO_FAST_PLOTS") == "1":
        return [], []

    if tc is None:
        od = LensCalc.from_mass_obj(mass_obj)
        method = _critical_curves_method()

        if method == "zero_contour":
            tc = od.tangential_critical_curve_list_via_zero_contour_from()
            rc = od.radial_critical_curve_list_via_zero_contour_from()
        else:
            tc = od.tangential_critical_curve_list_from(grid=grid)
            rc_area = od.radial_critical_curve_area_list_from(grid=grid)
            if any(area > grid.pixel_scale for area in rc_area):
                rc = od.radial_critical_curve_list_from(grid=grid)

    return tc, rc
