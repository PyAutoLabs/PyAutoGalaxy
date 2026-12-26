"""
Critical curves are computed in the reference frame and drawn over images in the frame of a
dataset, which a `dataset_model` can offset, rotate or map linearly from it.
"""

import numpy as np
import pytest

import autogalaxy as ag
from autogalaxy.galaxy.plot import galaxies_plots
from autogalaxy.util.plot_utils import lines_in_dataset_frame_from

dataset_models = [
    pytest.param(ag.DatasetModel(grid_offset=(0.7, -0.5)), id="offset"),
    pytest.param(
        ag.DatasetModel(grid_offset=(0.7, -0.5), grid_rotation_angle=40.0),
        id="offset_and_rotation",
    ),
    pytest.param(
        ag.DatasetModel(
            grid_offset=(-0.4, 0.3), grid_linear_map=((-1.0, 0.2), (0.1, 0.9))
        ),
        id="linear_map",
    ),
]


def _reference_frame_from(line, dataset_model):
    return np.array(
        dataset_model.transformed_grid_from(grid=ag.Grid2DIrregular(line)).array
    )


@pytest.mark.parametrize("dataset_model", dataset_models)
def test__lines_in_dataset_frame_from(dataset_model):
    lines = [np.array([[0.1, 0.2], [1.0, -0.4], [-2.0, 0.3]]), np.array([[0.0, 1.0]])]

    grid = ag.Grid2D.uniform(
        shape_native=(5, 5), pixel_scales=0.1, origin=(0.2, 0.1)
    )
    mapped = lines_in_dataset_frame_from(
        lines, dataset_model, array=grid, origin=(0.2, 0.1)
    )

    assert len(mapped) == 2
    for line, line_mapped in zip(lines, mapped):
        assert _reference_frame_from(line_mapped, dataset_model) == pytest.approx(
            line, abs=1.0e-10
        )

    # An image computed on the transformed grid is plotted on axes shifted by the offset.
    mapped_shifted = lines_in_dataset_frame_from(
        lines,
        dataset_model,
        array=dataset_model.transformed_grid_from(grid=grid),
        origin=(0.2, 0.1),
    )

    for line_mapped, line_shifted in zip(mapped, mapped_shifted):
        assert line_shifted == pytest.approx(
            line_mapped - np.array(dataset_model.grid_offset), abs=1.0e-10
        )


def test__lines_in_dataset_frame_from__no_transform_returns_the_input():
    lines = [np.array([[0.1, 0.2], [1.0, -0.4]])]

    for dataset_model in [None, ag.DatasetModel(background_sky_level=1.0)]:
        assert (
            lines_in_dataset_frame_from(
                lines, dataset_model, array=None, origin=(0.0, 0.0)
            )
            is lines
        )

    assert (
        lines_in_dataset_frame_from(
            None, ag.DatasetModel(grid_offset=(1.0, 0.0)), array=None, origin=(0.0, 0.0)
        )
        is None
    )


@pytest.mark.parametrize("dataset_model", dataset_models)
def test__subplot_galaxies__critical_curves_follow_the_convergence(
    dataset_model, monkeypatch, tmp_path
):
    """
    The tangential critical curve of a singular isothermal ellipsoid is where its convergence
    is 0.5, so a curve in the right place has this value in the convergence panel.
    """
    monkeypatch.setenv("PYAUTO_FAST_PLOTS", "0")

    grid = ag.Grid2D.uniform(shape_native=(120, 120), pixel_scales=0.05)
    galaxies = [
        ag.Galaxy(
            redshift=0.5, mass=ag.mp.Isothermal(einstein_radius=1.0, ell_comps=(0.2, 0.1))
        )
    ]

    panels = {}

    def plot_array(array, title, lines=None, **kwargs):
        panels[title] = (array, lines)

    monkeypatch.setattr(galaxies_plots, "plot_array", plot_array)

    galaxies_plots.subplot_galaxies(
        galaxies=galaxies,
        grid=dataset_model.transformed_grid_from(grid=grid),
        output_path=tmp_path,
        output_format="png",
        dataset_model=dataset_model,
    )

    array, lines = panels["Convergence"]
    (y_max, x_min) = array.geometry.extent[3], array.geometry.extent[0]
    rows = ((y_max - lines[0][:, 0]) / 0.05).astype("int")
    columns = ((lines[0][:, 1] - x_min) / 0.05).astype("int")
    values = np.array(array.native.array)[rows, columns]

    assert values == pytest.approx(0.5, abs=0.06)
