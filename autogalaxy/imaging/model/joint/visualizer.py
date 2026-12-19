"""
Visualization of a joint fit to several imaging datasets (`AnalysisImagingJoint`).

Every figure goes in the search's `image` folder:

- `dataset_<i>/fit.png`: the fit subplot of dataset `i`, with the joint solution.
- `joint_source.png`: the joint reconstruction on the shared mesh (and its noise map), beside every dataset's
  normalized residual map.
- `footprints.png`: every dataset's mask border, mapped into the reference frame, over the reference data; the
  datasets are named in the legend.
- `inversion_joint.png`: the joint reconstruction, the reference dataset's regularization weights and the mesh.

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


# The colours `plot_array` gives its `positions` overlays, in order, so legends match the points drawn.
_POSITION_COLORS = ["k", "g", "b", "m", "c", "y"]


def _dataset_colors(total: int) -> list:
    return [_POSITION_COLORS[index % len(_POSITION_COLORS)] for index in range(total)]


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


def subplot_joint_source(fit, output_path, output_format=None):
    """
    The joint reconstruction (and its noise map) on the shared mesh, beside every dataset's normalized residual
    map. Written as `joint_source.png`.
    """
    mapper, view = _reference_mapper_and_view(fit)

    noise_map = (
        _reconstruction_noise_map_from(fit, mapper) if mapper is not None else None
    )

    source_panels = 0 if mapper is None else (2 if noise_map is not None else 1)
    columns = max(source_panels, fit.total_datasets)
    rows = 2 if source_panels > 0 else 1

    fig, axes = subplots(rows, columns, figsize=conf_subplot_figsize(rows, columns))
    axes = np.array(axes).reshape(rows, columns)

    if mapper is not None:
        plot_mapper(
            mapper,
            solution_vector=view.reconstruction_dict[mapper],
            ax=axes[0, 0],
            title="Reconstruction",
        )

        _legend(axes[0, 0], [f"joint, {fit.total_datasets} datasets"], ["k"])

        if noise_map is not None:
            plot_mapper(
                mapper,
                solution_vector=noise_map,
                ax=axes[0, 1],
                title="Reconstruction Noise-Map",
                zoom_to_brightest=False,
            )

        for ax in axes[0, source_panels:]:
            ax.axis("off")

    colors = _dataset_colors(fit.total_datasets)

    for index, single_fit in enumerate(fit.fit_list):
        ax = axes[-1, index]

        plot_array(
            array=single_fit.normalized_residual_map,
            title="Normalized Residual Map",
            ax=ax,
        )

        _legend(ax, [f"dataset {index}"], [colors[index]])

    for ax in axes[-1, fit.total_datasets :]:
        ax.axis("off")

    tight_layout()
    _save_subplot(fig, output_path, "joint_source", output_format)


def subplot_footprints(fit, output_path, output_format=None):
    """
    Every dataset's mask border, mapped into the reference frame by its `dataset_model`, over the reference data.
    The datasets are named in the legend. Written as `footprints.png`.
    """
    border_list = []

    for index, dataset in enumerate(fit.dataset_list):
        dataset_model = fit.dataset_model_list[index] or aa.DatasetModel()

        border = dataset_model.transformed_grid_from(
            grid=dataset.mask.derive_grid.border, xp=np
        )

        border_list.append(np.asarray(border.array))

    colors = _dataset_colors(fit.total_datasets)

    fig, axes = subplots(1, 1, figsize=conf_subplot_figsize(1, 1))
    ax = np.array(axes).flatten()[0]

    plot_array(
        array=fit.dataset_list[fit.reference_index].data,
        title="Data",
        positions=border_list,
        ax=ax,
    )

    _legend(
        ax,
        [
            f"dataset {index}"
            + (" (reference)" if index == fit.reference_index else "")
            for index in range(fit.total_datasets)
        ],
        colors,
    )

    tight_layout()
    _save_subplot(fig, output_path, "footprints", output_format)


def subplot_inversion_joint(fit, output_path, output_format=None):
    """
    The joint reconstruction, the reference dataset's regularization weights and the shared mesh. Written as
    `inversion_joint.png`.
    """
    mapper, view = _reference_mapper_and_view(fit)

    if mapper is None:
        return

    fig, axes = subplots(1, 3, figsize=conf_subplot_figsize(1, 3))
    axes = list(np.array(axes).flatten())

    mesh_grid = mapper.source_plane_mesh_grid

    plot_mapper(
        mapper,
        solution_vector=view.reconstruction_dict[mapper],
        ax=axes[0],
        title="Reconstruction",
    )

    try:
        regularization_weights = view.regularization_weights_mapper_dict[mapper]
    except (KeyError, TypeError, exc.InversionException):
        regularization_weights = None

    plot_mapper(
        mapper,
        solution_vector=regularization_weights,
        ax=axes[1],
        title="Regularization Weights",
        zoom_to_brightest=False,
    )

    plot_mapper(
        mapper,
        solution_vector=np.zeros(int(mapper.params)),
        ax=axes[2],
        title="Mesh",
        zoom_to_brightest=False,
        mesh_grid=mesh_grid,
    )

    _legend(
        axes[0],
        [f"joint, {fit.total_datasets} datasets"],
        ["k"],
    )
    _legend(axes[1], [f"reference dataset {fit.reference_index}"], ["k"])

    tight_layout()
    _save_subplot(fig, output_path, "inversion_joint", output_format)


def _legend(ax, label_list, color_list):
    from matplotlib.lines import Line2D

    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", linestyle="", color=color, label=label)
            for label, color in zip(label_list, color_list)
        ],
        loc="upper right",
        fontsize="small",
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
            subplot_joint_source(
                fit=fit, output_path=image_path, output_format=output_format
            )
            subplot_inversion_joint(
                fit=fit, output_path=image_path, output_format=output_format
            )
        except exc.InversionException:
            logger.info(exc.invalid_linear_algebra_for_visualization_message())
