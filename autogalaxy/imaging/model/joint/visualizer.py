"""
Visualization of a joint fit to several imaging datasets (`AnalysisImagingJoint`).

Every figure goes in the search's `image` folder:

- `dataset_<i>/fit.png`: the fit subplot of dataset `i`, with the joint solution.
- `fit_combined.png`: one row per dataset, so the data, model and residuals of every dataset can be compared, with the
  one source they share drawn once, at the top right.
- `fit_stack.png`: the stack of every dataset in the reference frame, with the same panels, to judge the overall fit.
- `footprints.png`: the outline of every dataset's mask, mapped into the reference frame, over the reference data; the
  datasets are named in the legend.
- `source_colour.png`: for a fit of several bands, the source of every band and its ratio to the reference band's.
- `inversion_joint.png`: the joint reconstruction, its noise map, the reference dataset's regularization weights and
  the mesh.

Fit-type cues (which dataset, which band) appear in legends only.
"""

import logging
from pathlib import Path

import numpy as np

import autofit as af
import autoarray as aa

from autoarray import exc
from autoarray.inversion.plot.mapper_plots import plot_mapper
from autoarray.plot.utils import subplots, conf_subplot_figsize, tight_layout

from autogalaxy.imaging.model.plotter import PlotterImaging
from autogalaxy.imaging.plot import fit_imaging_plots
from autogalaxy.util.plot_utils import plot_array, _save_subplot

logger = logging.getLogger(__name__)


# The colour of each dataset's outline and legend entry: colours which stand out from the dark sky of the data.
_DATASET_COLORS = ["w", "m", "c", "y", "lime", "orange"]


def _dataset_colors(total: int) -> list:
    return [_DATASET_COLORS[index % len(_DATASET_COLORS)] for index in range(total)]


def _reference_mapper_and_view(fit):
    """
    The reference dataset's first mapper and its view of the joint inversion, or `(None, None)`.
    """
    if fit.inversion is None:
        return None, None

    view = fit.reference_fit.inversion
    mapper_list = view.cls_list_from(cls=aa.Mapper)

    if not mapper_list:
        return None, None

    return mapper_list[0], view


def _reconstruction_noise_map_from(fit, mapper):
    """
    The noise map of the joint reconstruction of `mapper`, from the joint group whose representative it is, or
    `None` if it cannot be computed.
    """
    for group in fit.inversion.group_inversion_list:
        try:
            return group.reconstruction_noise_map_dict[mapper]
        except (KeyError, TypeError, np.linalg.LinAlgError, exc.InversionException):
            continue

    return None


def _symmetric_vmax_from(array_list) -> float:
    """
    The largest absolute finite value of all the arrays, so their panels can share one colour scale centred on zero.
    """
    vmax_list = [
        np.max(np.abs(values[np.isfinite(values)]), initial=0.0)
        for values in (np.asarray(array.array) for array in array_list)
    ]

    return float(max(vmax_list)) or 1.0


_SIGNAL_TO_NOISE_TITLE = "Signal-To-Noise Map"


def _stack_index_list_from(fit) -> list:
    """
    For every dataset, the index of the reference dataset's (unmasked) pixel which each of its pixels lands on, or -1
    for a pixel outside the reference mask.

    A pixel's centre is mapped into the reference frame by its `dataset_model`, the transform the fit uses, and then
    onto the pixels of the reference dataset by the inverse of the reference dataset's own transform.
    """

    def frame_from(index, points):
        dataset_model = fit.dataset_model_list[index] or aa.DatasetModel()
        return np.asarray(
            dataset_model.transformed_grid_from(
                grid=aa.Grid2DIrregular(values=points), xp=np
            ).array
        )

    mask = fit.dataset_list[fit.reference_index].mask

    slim_index = np.full(mask.shape_native, -1)
    slim_index[~np.asarray(mask.array, dtype=bool)] = np.arange(mask.pixels_in_mask)

    grid = np.asarray(mask.derive_grid.all_false.native.array)
    step = np.array([grid[1, 0, 0] - grid[0, 0, 0], grid[0, 1, 1] - grid[0, 0, 1]])

    # The reference transform is affine, so its values at three points define it.
    corners = frame_from(fit.reference_index, [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)])
    inverse = np.linalg.inv(corners[1:] - corners[0])

    index_list = []

    for index, dataset in enumerate(fit.dataset_list):
        points = np.asarray(dataset.mask.derive_grid.unmasked.array)
        points = (frame_from(index, points) - corners[0]) @ inverse
        pixels = np.rint((points - grid[0, 0]) / step).astype(int)

        inside = np.all((pixels >= 0) & (pixels < mask.shape_native), axis=1)

        landed = np.full(len(pixels), -1)
        landed[inside] = slim_index[tuple(pixels[inside].T)]
        index_list.append(landed)

    return index_list


class _Stack:
    def __init__(self, fit, dataset_index_list):
        """
        The stack of several datasets of a joint fit, on the pixels of its reference dataset.

        Every pixel is added whole to the reference pixel its centre lands on, weighted by its inverse variance. It is
        not interpolated, so the noise of the stacked pixels stays independent and a good fit has normalized residuals
        of about one sigma. The data and the model images are stacked in the same way, so their residuals compare like
        with like. A dataset's `flux_scale` is divided out.

        A reference pixel which no pixel lands on is masked.
        """
        reference_mask = fit.dataset_list[fit.reference_index].mask
        index_list = _stack_index_list_from(fit)

        self.pixels = reference_mask.pixels_in_mask
        self.dataset_index_list = dataset_index_list
        self.index_list = [index_list[i] for i in dataset_index_list]

        flux_scale_list = fit.flux_scale_list or [1.0] * fit.total_datasets
        self.flux_scale_list = [float(flux_scale_list[i]) for i in dataset_index_list]
        self.weight_list = [
            (flux_scale / np.asarray(fit.fit_list[i].noise_map.array)) ** 2
            for i, flux_scale in zip(dataset_index_list, self.flux_scale_list)
        ]

        self.weight = self._sum_of(self.weight_list)
        self.covered = self.weight > 0.0

        masked = np.full(reference_mask.shape_native, True)
        masked[~np.asarray(reference_mask.array, dtype=bool)] = ~self.covered
        self.mask = aa.Mask2D(
            mask=masked,
            pixel_scales=reference_mask.pixel_scales,
            origin=reference_mask.origin,
        )

        single_fit_list = [fit.fit_list[i] for i in dataset_index_list]
        data = self.stacked_from([single_fit.data for single_fit in single_fit_list])
        model_data = self.stacked_from(
            [single_fit.model_data for single_fit in single_fit_list]
        )

        self.noise_map = self._array_from(1.0 / np.sqrt(self.weight[self.covered]))
        self.signal_to_noise_map = self._array_from(
            np.maximum(data.array / self.noise_map.array, 0.0)
        )
        self.normalized_residual_map = self._array_from(
            (data.array - model_data.array) / self.noise_map.array
        )
        self.chi_squared_map = self._array_from(self.normalized_residual_map.array**2)

    def _sum_of(self, values_list):
        total = np.zeros(self.pixels)

        for index, values in zip(self.index_list, values_list):
            landed = index >= 0
            total += np.bincount(
                index[landed], weights=values[landed], minlength=self.pixels
            )

        return total

    def _array_from(self, values):
        return aa.Array2D(values=np.asarray(values), mask=self.mask)

    def stacked_from(self, array_list):
        """
        The inverse-variance weighted mean of one array of every dataset, or `None` if a dataset does not have it.
        """
        if any(array is None for array in array_list):
            return None

        total = self._sum_of(
            [
                weight * np.asarray(array.array) / flux_scale
                for weight, array, flux_scale in zip(
                    self.weight_list, array_list, self.flux_scale_list
                )
            ]
        )

        return self._array_from(total[self.covered] / self.weight[self.covered])

    def panels_from(self, panels_list) -> list:
        """
        The `(title, array)` of the stack's row, from those of every dataset's row.
        """
        return [
            (
                title,
                (
                    self.signal_to_noise_map
                    if title == _SIGNAL_TO_NOISE_TITLE
                    else self.stacked_from(
                        [panels_list[i][column][1] for i in self.dataset_index_list]
                    )
                ),
            )
            for column, (title, _) in enumerate(panels_list[0])
        ]


def _stack_dict_from(fit, band_list=None) -> dict:
    """
    The `_Stack` of every band which has more than one dataset, by the label it has in the figure's legend. Different
    bands are not stacked together, because the lens and source look different in each.
    """
    band_list = list(band_list) if band_list is not None else [0] * fit.total_datasets
    bands = list(dict.fromkeys(band_list))

    stack_dict = {}

    for band in bands:
        index_list = [i for i, value in enumerate(band_list) if value == band]

        if len(index_list) > 1:
            label = f"stack of {len(index_list)} datasets"
            stack_dict[label if len(bands) == 1 else f"{band}: {label}"] = _Stack(
                fit=fit, dataset_index_list=index_list
            )

    return stack_dict


def _panels_from(fit) -> list:
    """
    The `(title, array)` of the panels of one dataset's row of `fit_combined.png`, before its normalized residuals.
    """
    return [
        ("Data", fit.data),
        (_SIGNAL_TO_NOISE_TITLE, fit.signal_to_noise_map),
        ("Model Image", fit.model_data),
    ]


def _plot_source(fit, ax, title_prefix_func) -> bool:
    """
    Plot the joint source reconstruction on `ax`. Returns `False` if the fit has none.
    """
    mapper, view = _reference_mapper_and_view(fit)

    if mapper is None:
        return False

    plot_mapper(
        mapper,
        solution_vector=view.reconstruction_dict[mapper],
        ax=ax,
        title=title_prefix_func("Source Reconstruction"),
    )

    return True


def _title_func_from(title_prefix):
    """
    A function which adds the optional prefix to a panel's title.
    """

    def title_from(title):
        return f"{title_prefix.rstrip()} {title}" if title_prefix else title

    return title_from


def _plot_rows(axes, row_list, title_func):
    """
    Plot the rows of `fit_combined.png` or `fit_stack.png`: the panels of every row, then its normalized residual map
    and chi-squared map, each with one colour scale for all rows.

    Parameters
    ----------
    axes
        The axes, one row per entry of `row_list`. Columns after the chi-squared map are left to the caller.
    row_list
        The label, colour, `(title, array)` panels and fit (or stack) of every row. An array which is `None` leaves
        its panel empty.
    title_func
        Returns the title drawn above a panel from its name.
    """
    vmax = _symmetric_vmax_from(
        [row_fit.normalized_residual_map for _, _, _, row_fit in row_list]
    )

    for row_axes, (label, color, panels, row_fit) in zip(axes, row_list):
        for ax, (title, array) in zip(row_axes, panels):
            if array is None:
                ax.axis("off")
                continue

            plot_array(
                array=array,
                title=title_func(title),
                ax=ax,
                north_arrow=ax is row_axes[0],
            )

        _legend(row_axes[0], [label], [color], fontsize=16)

        plot_array(
            array=row_fit.normalized_residual_map,
            title=title_func("Normalized Residual Map"),
            vmin=-vmax,
            vmax=vmax,
            cb_unit=r"$\sigma$",
            ax=row_axes[len(panels)],
        )
        plot_array(
            array=row_fit.chi_squared_map,
            title=title_func("Chi-Squared Map"),
            vmin=0.0,
            vmax=vmax**2,
            cb_unit=r"$\chi^2$",
            ax=row_axes[len(panels) + 1],
        )


def _plot_joint_source(fit, axes, row, plot_source, title_func):
    """
    Plot the one source every dataset shares in the last column of row `row`, leaving the rest of the column empty.
    With `row=None`, or a fit without a source to plot, the whole column is empty.
    """
    for index, ax in enumerate(axes[:, -1]):
        if index == row and plot_source(fit, ax, title_func):
            _legend(ax, [f"joint, {fit.total_datasets} datasets"], ["w"], fontsize=16)
        else:
            ax.axis("off")


def subplot_fit_combined_joint(
    fit,
    output_path,
    output_format=None,
    title_prefix=None,
    panels_from=_panels_from,
    plot_source=_plot_source,
):
    """
    Every dataset of a joint fit in one figure, written as `fit_combined.png`.

    Each row is one dataset, named in the legend of its data: the panels of `panels_from`, then its normalized residual
    map and chi-squared map. Every normalized residual map has the same colour scale, centred on zero, and every
    chi-squared map the same scale, so the datasets can be compared by eye.

    All datasets share one source, so it is drawn once, at the top right.

    Parameters
    ----------
    fit
        The joint fit, e.g. a `FitImagingJoint`.
    output_path
        The folder the figure is written to.
    output_format
        The format(s) of the figure, e.g. `"png"`.
    title_prefix
        An optional prefix of every panel's title.
    panels_from
        Returns the `(title, array)` of the first panels of a dataset's row from its fit, the data first. An array
        which is `None` leaves its panel empty.
    plot_source
        Plots the source on the axes it is given, returning `False` if the fit has no source to plot.
    """
    title_func = _title_func_from(title_prefix)

    row_list = [
        (_dataset_label_from(fit, index), color, panels_from(single_fit), single_fit)
        for index, (color, single_fit) in enumerate(
            zip(_dataset_colors(fit.total_datasets), fit.fit_list)
        )
    ]

    rows, columns = len(row_list), len(row_list[0][2]) + 3

    fig, axes = subplots(rows, columns, figsize=conf_subplot_figsize(rows, columns))
    axes = np.array(axes).reshape(rows, columns)

    _plot_rows(axes, row_list, title_func)

    _plot_joint_source(fit, axes, 0, plot_source, title_func)

    tight_layout()
    _save_subplot(fig, output_path, "fit_combined", output_format)


def subplot_fit_stack_joint(
    fit,
    output_path,
    output_format=None,
    title_prefix=None,
    panels_from=_panels_from,
    plot_source=_plot_source,
    band_list=None,
):
    """
    The stack of the datasets of a joint fit, written as `fit_stack.png`: the panels of a row of `fit_combined.png`,
    with the source they share at the right.

    The datasets are stacked on the pixels of the reference dataset, with their offsets and rotations undone
    (`_Stack`). The stack's noise is lower than any one dataset's, so it shows how good the overall fit is, including
    residuals too faint to see in one dataset.

    With several bands there is one row per band of two or more datasets, and the source, which is the reference
    dataset's, is on the row of its band. If no band has two datasets there is nothing to stack and no figure is written.

    Parameters
    ----------
    fit
        The joint fit, e.g. a `FitImagingJoint`.
    output_path
        The folder the figure is written to.
    output_format
        The format(s) of the figure, e.g. `"png"`.
    title_prefix
        An optional prefix of every panel's title.
    panels_from
        Returns the `(title, array)` of the first panels from a dataset's fit (see `subplot_fit_combined_joint`).
    plot_source
        Plots the source on the axes it is given, returning `False` if the fit has no source to plot.
    band_list
        The band of every dataset. `None` puts every dataset in one band.
    """
    stack_dict = _stack_dict_from(fit=fit, band_list=band_list)

    if not stack_dict:
        return

    panels_list = [panels_from(single_fit) for single_fit in fit.fit_list]

    row_list = [
        (label, "w", stack.panels_from(panels_list), stack)
        for label, stack in stack_dict.items()
    ]

    rows, columns = len(row_list), len(panels_list[0]) + 3

    fig, axes = subplots(rows, columns, figsize=conf_subplot_figsize(rows, columns))
    axes = np.array(axes).reshape(rows, columns)

    title_func = _title_func_from(title_prefix)

    _plot_rows(axes, row_list, title_func)

    source_row = next(
        (
            row
            for row, stack in enumerate(stack_dict.values())
            if fit.reference_index in stack.dataset_index_list
        ),
        None,
    )
    _plot_joint_source(fit, axes, source_row, plot_source, title_func)

    tight_layout()
    _save_subplot(fig, output_path, "fit_stack", output_format)


def _mask_outline_list_from(mask) -> list:
    """
    The outlines of the unmasked region(s) of a mask, along the edges of its pixels: a list of `(N, 2)`
    arrays of (y,x) arc-second coordinates, in the order they are drawn.
    """
    from contourpy import contour_generator

    # Padded by one masked pixel, so that a region which reaches the edge of the array has a closed outline.
    masked = np.pad(np.asarray(mask.array, dtype=float), 1, constant_values=1.0)

    grid = np.asarray(mask.derive_grid.all_false.native.array)
    origin = grid[0, 0]
    step = np.array([grid[1, 0, 0] - grid[0, 0, 0], grid[0, 1, 1] - grid[0, 0, 1]])

    return [
        origin + (line[:, ::-1] - 1.0) * step
        for line in contour_generator(z=masked).lines(0.5)
    ]


def subplot_footprints(fit, output_path, output_format=None):
    """
    The outline of every dataset's mask, mapped into the reference frame by its `dataset_model`, over the reference
    data. The datasets are named in the legend, below the panel. Written as `footprints.png`.
    """
    colors = _dataset_colors(fit.total_datasets)

    line_list, line_color_list = [], []

    for index, dataset in enumerate(fit.dataset_list):
        dataset_model = fit.dataset_model_list[index] or aa.DatasetModel()

        for outline in _mask_outline_list_from(dataset.mask):
            line = dataset_model.transformed_grid_from(
                grid=aa.Grid2DIrregular(values=outline), xp=np
            )
            line_list.append(np.asarray(line.array))
            line_color_list.append(colors[index])

    fig, axes = subplots(1, 1, figsize=conf_subplot_figsize(1, 1))
    ax = np.array(axes).flatten()[0]

    plot_array(
        array=fit.dataset_list[fit.reference_index].data,
        title="Mask of Every Dataset",
        lines=line_list,
        line_colors=line_color_list,
        ax=ax,
    )

    _legend(
        ax,
        [_dataset_label_from(fit, index) for index in range(fit.total_datasets)],
        colors,
        linestyle="-",
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=2,
    )

    tight_layout()
    _save_subplot(fig, output_path, "footprints", output_format)


def _match_view(ax, ax_reference):
    """
    Show the same region of the source plane on `ax` as on `ax_reference`.
    """
    ax.set_xlim(ax_reference.get_xlim())
    ax.set_ylim(ax_reference.get_ylim())
    ax.set_aspect(ax_reference.get_aspect(), adjustable="box")
    ax.set_xticks(
        ax_reference.get_xticks(),
        [label.get_text() for label in ax_reference.get_xticklabels()],
    )
    ax.set_yticks(
        ax_reference.get_yticks(),
        [label.get_text() for label in ax_reference.get_yticklabels()],
    )


def _plot_triangles(ax, mapper):
    """
    Draw the edges of the triangles of a Delaunay mesh. A mesh without triangles is left as it is.
    """
    simplices = getattr(
        getattr(mapper.interpolator, "delaunay", None), "simplices", None
    )

    if simplices is None:
        return

    simplices = np.asarray(simplices)
    simplices = simplices[np.all(simplices >= 0, axis=1)]
    mesh_grid = np.asarray(mapper.source_plane_mesh_grid.array)

    ax.triplot(mesh_grid[:, 1], mesh_grid[:, 0], simplices, color="w", linewidth=0.4)


def subplot_inversion_joint(fit, output_path, output_format=None):
    """
    The joint reconstruction, its noise map (over the same region), the reference dataset's regularization weights and
    the shared mesh. Written as `inversion_joint.png`.
    """
    mapper, view = _reference_mapper_and_view(fit)

    if mapper is None:
        return

    fig, axes = subplots(1, 4, figsize=conf_subplot_figsize(1, 4))
    axes = list(np.array(axes).flatten())

    plot_mapper(
        mapper,
        solution_vector=view.reconstruction_dict[mapper],
        ax=axes[0],
        title="Reconstruction",
    )

    noise_map = _reconstruction_noise_map_from(fit, mapper)

    if noise_map is not None:
        plot_mapper(
            mapper,
            solution_vector=noise_map,
            ax=axes[1],
            title="Reconstruction Noise-Map",
            zoom_to_brightest=False,
        )
        _match_view(axes[1], axes[0])
    else:
        axes[1].axis("off")

    try:
        regularization_weights = view.regularization_weights_mapper_dict[mapper]
    except (KeyError, TypeError, exc.InversionException):
        regularization_weights = None

    plot_mapper(
        mapper,
        solution_vector=regularization_weights,
        ax=axes[2],
        title="Regularization Weights",
        zoom_to_brightest=False,
    )

    plot_mapper(
        mapper,
        solution_vector=np.zeros(int(mapper.params)),
        ax=axes[3],
        title="Mesh",
        zoom_to_brightest=False,
        mesh_grid=mapper.source_plane_mesh_grid,
    )
    _plot_triangles(axes[3], mapper)

    _legend(axes[0], [f"joint, {fit.total_datasets} datasets"], ["w"])
    _legend(axes[2], [f"reference dataset {fit.reference_index}"], ["w"])

    tight_layout()
    _save_subplot(fig, output_path, "inversion_joint", output_format)


def _colour_ratio_from(values, noise_map, values_reference, noise_map_reference):
    """
    The ratio of one band's source to the reference band's, in the pixels where both are detected at three sigma. It is
    NaN in the others, and everywhere if a noise map could not be computed.
    """
    ratio = np.full(len(values), np.nan)

    if noise_map is None or noise_map_reference is None:
        return ratio

    # A pixel held at zero by the solver has a NaN noise, for which this is `False`.
    detected = (values > 3.0 * noise_map) & (
        values_reference > 3.0 * noise_map_reference
    )
    ratio[detected] = values[detected] / values_reference[detected]

    return ratio


def subplot_source_colour(fit, output_path, output_format=None, title_prefix=None):
    """
    The source of every band of a joint fit, written as `source_colour.png`.

    There is one column per band. The top row is its reconstruction. The bottom row is the ratio of this to the
    reference band's reconstruction, pixel by pixel, where both are detected at three sigma; all bands share one mesh,
    so no interpolation is needed. If a cross regularization couples the bands, the legend of the ratio gives the flux
    scale of the band relative to the reference, which is the ratio of a source with one colour.

    A fit of one band, or without a pixelization, has no colour and no figure is written.
    """
    band_index_dict = fit.band_reconstruction_index_dict

    if len(band_index_dict) < 2:
        return

    source_dict = {}

    for band, index in band_index_dict.items():
        view = fit.fit_list[index].inversion
        mapper_list = view.cls_list_from(cls=aa.Mapper)

        if not mapper_list:
            return

        noise_map = _reconstruction_noise_map_from(fit, mapper_list[0])

        source_dict[band] = (
            mapper_list[0],
            np.asarray(view.reconstruction_dict[mapper_list[0]]),
            None if noise_map is None else np.asarray(noise_map),
        )

    reference_band = next(
        (
            band
            for band, index in band_index_dict.items()
            if index == fit.reference_index
        ),
        next(iter(band_index_dict)),
    )
    _, values_reference, noise_map_reference = source_dict[reference_band]

    flux_scale_dict = {}

    if len(fit.cross_regularization_list) == 1:
        bands = [key[0] for key in fit.solve_plan.coupling_list[0].key_list]
        flux_scales = fit.cross_regularization_list[0].flux_scales_from(
            total=len(bands)
        )
        flux_scale_dict = dict(zip(bands, np.asarray(flux_scales, dtype=float)))

    title_func = _title_func_from(title_prefix)
    columns = len(source_dict)
    fig, axes = subplots(2, columns, figsize=conf_subplot_figsize(2, columns))
    axes = np.array(axes).reshape(2, columns)

    for column, (band, (mapper, values, noise_map)) in enumerate(source_dict.items()):
        is_reference = band == reference_band

        plot_mapper(
            mapper,
            solution_vector=values,
            ax=axes[0, column],
            title=title_func("Source Reconstruction"),
        )
        _legend(
            axes[0, column],
            [f"band {band}" + (" (reference)" if is_reference else "")],
            ["w"],
            fontsize=16,
        )

        if is_reference:
            axes[1, column].axis("off")
            continue

        plot_mapper(
            mapper,
            solution_vector=_colour_ratio_from(
                values, noise_map, values_reference, noise_map_reference
            ),
            ax=axes[1, column],
            title=title_func("Ratio to Reference Band"),
            zoom_to_brightest=False,
            cb_unit="",
        )

        if band in flux_scale_dict:
            ratio = flux_scale_dict[band] / flux_scale_dict[reference_band]
            _legend(axes[1, column], [f"flux scale {ratio:.3g}"], ["w"], fontsize=16)

    # Every panel shows the region of the reference band's, so the bands can be compared by eye.
    reference_column = list(source_dict).index(reference_band)

    for column in range(columns):
        if column != reference_column:
            _match_view(axes[0, column], axes[0, reference_column])
            _match_view(axes[1, column], axes[0, reference_column])

    tight_layout()
    _save_subplot(fig, output_path, "source_colour", output_format)


def _dataset_label_from(fit, index: int) -> str:
    return f"dataset {index}" + (" (reference)" if index == fit.reference_index else "")


def _legend(ax, label_list, color_list, linestyle="", loc="upper right", **kwargs):
    from matplotlib.lines import Line2D

    ax.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="" if linestyle else "o",
                linestyle=linestyle,
                color=color,
                label=label,
            )
            for label, color in zip(label_list, color_list)
        ],
        loc=loc,
        facecolor="0.25",
        labelcolor="w",
        framealpha=1.0,
        **kwargs,
    )


class VisualizerImagingJoint(af.Visualizer):
    @staticmethod
    def visualize_before_fit(
        analysis,
        paths: af.AbstractPaths,
        model: af.AbstractPriorModel,
    ):
        """
        Before the fit, output every dataset (`dataset_<i>/dataset.png`).
        """
        for index, dataset in enumerate(analysis.dataset_list):
            plotter = PlotterImaging(
                image_path=Path(paths.image_path) / f"dataset_{index}",
                title_prefix=analysis.title_prefix,
            )

            plotter.imaging(dataset=dataset)

    @staticmethod
    def visualize(
        analysis,
        paths: af.DirectoryPaths,
        instance: af.ModelInstance,
        during_analysis: bool,
        quick_update: bool = False,
    ):
        """
        Output the figures of the maximum log likelihood joint fit (see the module docstring). A quick update
        outputs only every dataset's `fit.png`.
        """
        fit = analysis.fit_for_visualization(instance=instance)

        image_path = Path(paths.image_path)

        plotter = PlotterImaging(
            image_path=image_path, title_prefix=analysis.title_prefix
        )
        output_format = plotter.fmt

        try:
            for index, single_fit in enumerate(fit.fit_list):
                fit_imaging_plots.subplot_fit(
                    fit=single_fit,
                    output_path=image_path / f"dataset_{index}",
                    output_format=output_format,
                    title_prefix=analysis.title_prefix,
                )
        except exc.InversionException:
            logger.info(exc.invalid_linear_algebra_for_visualization_message())
            return

        if quick_update:
            return

        subplot_footprints(fit=fit, output_path=image_path, output_format=output_format)

        try:
            subplot_fit_combined_joint(
                fit=fit,
                output_path=image_path,
                output_format=output_format,
                title_prefix=analysis.title_prefix,
            )
            subplot_fit_stack_joint(
                fit=fit,
                output_path=image_path,
                output_format=output_format,
                title_prefix=analysis.title_prefix,
                band_list=analysis.band_list,
            )
            subplot_source_colour(
                fit=fit,
                output_path=image_path,
                output_format=output_format,
                title_prefix=analysis.title_prefix,
            )
            subplot_inversion_joint(
                fit=fit, output_path=image_path, output_format=output_format
            )
        except exc.InversionException:
            logger.info(exc.invalid_linear_algebra_for_visualization_message())
