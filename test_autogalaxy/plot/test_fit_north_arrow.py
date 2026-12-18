"""
The north arrow on the data panel of PyAutoGalaxy's fit subplots (PyAutoArray#753).

The data panel of an imaging fit (``fit.data``) and of an interferometer fit (the dataset's dirty image) asks for
a north arrow. It is drawn only when the dataset is north-up; model, residual and chi-squared panels never get one.
"""

import numpy as np
import pytest
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import autoarray as aa
import autogalaxy as ag
from autoarray import fixtures as aa_fixtures
from autoarray.plot.utils import NORTH_ARROW_GID
from autogalaxy import fixtures
from autogalaxy.imaging.plot import fit_imaging_plots
from autogalaxy.interferometer.plot import fit_interferometer_plots


def _masked_imaging(sky_frame):
    """A 7x7 imaging dataset whose data is in ``sky_frame``, masked by a library-built mask."""
    frame_mask = aa.Mask2D(
        mask=np.array(aa_fixtures.make_mask_2d_7x7()),
        pixel_scales=(1.0, 1.0),
        sky_frame=sky_frame,
    )
    dataset = aa.Imaging(
        data=aa.Array2D(
            values=np.array(aa_fixtures.make_image_7x7().native), mask=frame_mask
        ),
        noise_map=aa.Array2D(
            values=np.array(aa_fixtures.make_noise_map_7x7().native), mask=frame_mask
        ),
        psf=aa_fixtures.make_psf_3x3(),
        over_sample_size_lp=1,
    )
    return dataset.apply_mask(mask=aa_fixtures.make_mask_2d_7x7())


def _fit_imaging(sky_frame):
    return ag.FitImaging(
        dataset=_masked_imaging(sky_frame),
        galaxies=[fixtures.make_gal_x1_lp(), fixtures.make_gal_x1_mp()],
    )


def _fit_interferometer():
    return ag.FitInterferometer(
        dataset=fixtures.make_interferometer_7(),
        galaxies=[fixtures.make_gal_x1_lp(), fixtures.make_gal_x1_mp()],
    )


def _arrow_axes(fig):
    """The titles of the panels of ``fig`` that carry a north arrow."""
    return [
        ax.get_title()
        for ax in fig.axes
        if any(artist.get_gid() == NORTH_ARROW_GID for artist in ax.get_children())
    ]


@pytest.fixture(name="captured")
def make_captured(monkeypatch):
    """Capture every figure a subplot saves instead of writing it."""
    figures = []

    def _capture(fig, *args, **kwargs):
        figures.append(fig)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", _capture)
    yield figures
    plt.close("all")


@pytest.fixture(name="north_up_interferometer")
def make_north_up_interferometer(monkeypatch):
    """An interferometer dataset reports north-up (it stays ``"unknown"`` until north-up phase 2c)."""
    monkeypatch.setattr(
        aa.Interferometer, "sky_frame", property(lambda self: "north_up")
    )


def test__imaging_fit_subplots__north_up__arrow_on_data_panel_only(captured, tmp_path):
    fit = _fit_imaging("north_up")

    assert fit.dataset.sky_frame == "north_up"

    fit_imaging_plots.subplot_fit(fit=fit, output_path=tmp_path, output_format="png")
    fit_imaging_plots.subplot_of_galaxy(
        fit=fit, galaxy_index=0, output_path=tmp_path, output_format="png"
    )
    fit_imaging_plots.subplot_fit_imaging_list(
        fit_list=[fit], output_path=tmp_path, output_format="png"
    )

    assert len(captured) == 3
    for fig in captured:
        assert _arrow_axes(fig) == ["Data"]


def test__imaging_fit_subplots__unknown_frame__no_arrow(captured, tmp_path):
    fit = _fit_imaging("unknown")

    assert fit.dataset.sky_frame == "unknown"

    fit_imaging_plots.subplot_fit(fit=fit, output_path=tmp_path, output_format="png")
    fit_imaging_plots.subplot_fit_imaging_list(
        fit_list=[fit], output_path=tmp_path, output_format="png"
    )

    assert len(captured) == 2
    for fig in captured:
        assert _arrow_axes(fig) == []


def test__interferometer_fit_subplots__north_up__arrow_on_dirty_image_only(
    captured, north_up_interferometer, tmp_path
):
    fit = _fit_interferometer()

    fit_interferometer_plots.subplot_fit_dirty_images(
        fit=fit, output_path=tmp_path, output_format="png"
    )
    fit_interferometer_plots._subplot_natural(
        fit=fit,
        output_path=tmp_path,
        output_filename="fit",
        output_format="png",
        colormap="default",
        use_log10=False,
        title_prefix=None,
    )

    assert len(captured) == 2
    assert _arrow_axes(captured[0]) == ["Dirty Image"]
    assert _arrow_axes(captured[1]) == ["Dirty Image (Natural)"]


def test__interferometer_fit_subplots__unknown_frame__no_arrow(captured, tmp_path):
    fit = _fit_interferometer()

    assert fit.dataset.sky_frame == "unknown"

    fit_interferometer_plots.subplot_fit_dirty_images(
        fit=fit, output_path=tmp_path, output_format="png"
    )

    assert len(captured) == 1
    assert _arrow_axes(captured[0]) == []
