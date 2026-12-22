"""
Visualization of a joint fit to several imaging datasets (`AnalysisImagingJoint`).

Every figure goes in the search's `image` folder:

- `dataset_<i>/fit.png`: the fit subplot of dataset `i`, with the joint solution.
- `fit_combined.png`: one row per dataset, so the data, model and residuals of every dataset can be compared, with the
  one source they share drawn once, at the top right.
- `footprints.png`: the outline of every dataset's mask, mapped into the reference frame, over the reference data; the
  datasets are named in the legend.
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


def _panels_from(fit) -> list:
    """
    The `(title, array)` of the panels of one dataset's row of `fit_combined.png`, before its normalized residuals.
    """
    return [
        ("Data", fit.data),
        ("Signal-To-Noise Map", fit.signal_to_noise_map),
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

    def _pf(title):
        return f"{title_prefix.rstrip()} {title}" if title_prefix else title

    panels_list = [panels_from(single_fit) for single_fit in fit.fit_list]

    total_panels = len(panels_list[0])
    rows, columns = fit.total_datasets, total_panels + 3

    fig, axes = subplots(rows, columns, figsize=conf_subplot_figsize(rows, columns))
    axes = np.array(axes).reshape(rows, columns)

    vmax = _symmetric_vmax_from(
        [single_fit.normalized_residual_map for single_fit in fit.fit_list]
    )
    colors = _dataset_colors(rows)

    for index, (single_fit, panels) in enumerate(zip(fit.fit_list, panels_list)):
        row_axes = axes[index]

        for ax, (title, array) in zip(row_axes, panels):
            if array is None:
                ax.axis("off")
                continue

            plot_array(
                array=array, title=_pf(title), ax=ax, north_arrow=ax is row_axes[0]
            )

        _legend(
            row_axes[0], [_dataset_label_from(fit, index)], [colors[index]], fontsize=16
        )

        plot_array(
            array=single_fit.normalized_residual_map,
            title=_pf("Normalized Residual Map"),
            vmin=-vmax,
            vmax=vmax,
            cb_unit=r"$\sigma$",
            ax=row_axes[total_panels],
        )
        plot_array(
            array=single_fit.chi_squared_map,
            title=_pf("Chi-Squared Map"),
            vmin=0.0,
            vmax=vmax**2,
            cb_unit=r"$\chi^2$",
            ax=row_axes[total_panels + 1],
        )

    if plot_source(fit, axes[0, -1], _pf):
        _legend(axes[0, -1], [f"joint, {rows} datasets"], ["w"], fontsize=16)
    else:
        axes[0, -1].axis("off")

    for ax in axes[1:, -1]:
        ax.axis("off")

    tight_layout()
    _save_subplot(fig, output_path, "fit_combined", output_format)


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
            subplot_inversion_joint(
                fit=fit, output_path=image_path, output_format=output_format
            )
        except exc.InversionException:
            logger.info(exc.invalid_linear_algebra_for_visualization_message())
