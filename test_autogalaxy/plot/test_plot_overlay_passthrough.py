"""
The `aplt.plot_array` / `aplt.plot_grid` wrappers forward the autoarray overlay inputs.

`regions=` (with its colours, alpha and labels) on `plot_array` and `indexes=` on `plot_grid` are
drawn by `autoarray.plot`. Before they were forwarded, `aplt.plot_array(..., regions=[...])` raised
a `TypeError`, so every script drawing a mapping overlay had to import `autoarray.plot` directly.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

import autogalaxy as ag
import autogalaxy.plot as aplt


BOX = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]])


def _array():
    return ag.Array2D.no_mask(values=np.ones((30, 30)), pixel_scales=0.1)


def test__plot_array__forwards_region_inputs(monkeypatch):
    import autoarray.plot as aaplt

    captured = {}

    def _capture(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(aaplt, "plot_array", _capture)

    aplt.plot_array(
        array=_array(),
        regions=[[BOX]],
        region_colors=["c"],
        region_alpha=0.5,
        region_labels=["A"],
        output_path="unused",
    )

    assert captured["regions"] == [[BOX]]
    assert captured["region_colors"] == ["c"]
    assert captured["region_alpha"] == 0.5
    assert captured["region_labels"] == ["A"]


def test__plot_array__draws_the_regions_with_their_labels():
    fig, ax = plt.subplots()

    aplt.plot_array(
        array=_array(),
        ax=ax,
        regions=[[BOX], [BOX + 0.5]],
        region_colors=["c", "m"],
        region_labels=["A", "B"],
    )

    assert len(ax.patches) == 2
    assert sorted(text.get_text() for text in ax.texts if text.get_text() in "AB") == [
        "A",
        "B",
    ]

    plt.close(fig)


def test__plot_array__default_draws_no_regions():
    fig, ax = plt.subplots()

    aplt.plot_array(array=_array(), ax=ax)

    assert len(ax.patches) == 0

    plt.close(fig)


def test__plot_grid__forwards_indexes(monkeypatch):
    import autoarray.plot as aaplt

    captured = {}

    def _capture(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(aaplt, "plot_grid", _capture)

    grid = ag.Grid2D.uniform(shape_native=(4, 4), pixel_scales=0.5)

    aplt.plot_grid(grid=grid, indexes=[[0, 1], [5]], output_path="unused")

    assert captured["indexes"] == [[0, 1], [5]]
