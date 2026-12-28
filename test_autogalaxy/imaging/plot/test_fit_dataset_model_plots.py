"""
A fit with a `dataset_model` evaluates its galaxies on a grid which is offset and rotated from the dataset. Its images
have the pixels of the dataset, so they are plotted on the axes of the dataset, and its model image shows how far the
model is shifted and turned.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

import autogalaxy as ag
from autoarray.plot.utils import GRID_TRANSFORM_GID
from autogalaxy.galaxy.plot import galaxies_plots
from autogalaxy.imaging.plot import fit_imaging_plots

PIXEL_SCALE = 0.1
SHAPE = (60, 60)

dataset_models = [
    pytest.param(ag.DatasetModel(grid_offset=(0.6, -0.4)), id="offset"),
    pytest.param(ag.DatasetModel(grid_rotation_angle=35.0), id="rotation"),
    pytest.param(
        ag.DatasetModel(grid_offset=(0.6, -0.4), grid_rotation_angle=35.0),
        id="offset_and_rotation",
    ),
    pytest.param(
        ag.DatasetModel(grid_offset=(-0.3, 0.5), grid_rotation_angle=-35.0),
        id="offset_and_negative_rotation",
    ),
]


@pytest.fixture(autouse=True)
def plots(monkeypatch):
    monkeypatch.setenv("PYAUTO_FAST_PLOTS", "0")
    yield
    plt.close("all")


def _imaging():
    return ag.Imaging(
        data=ag.Array2D.ones(shape_native=SHAPE, pixel_scales=PIXEL_SCALE),
        noise_map=ag.Array2D.ones(shape_native=SHAPE, pixel_scales=PIXEL_SCALE),
        psf=ag.Convolver(
            kernel=ag.Array2D.no_mask(
                [[0.0, 0.1, 0.0], [0.1, 0.6, 0.1], [0.0, 0.1, 0.0]],
                pixel_scales=PIXEL_SCALE,
            )
        ),
        over_sample_size_lp=1,
    ).apply_mask(ag.Mask2D.circular(shape_native=SHAPE, pixel_scales=PIXEL_SCALE, radius=2.9))


def _interferometer():
    return ag.Interferometer(
        data=ag.Visibilities(np.ones(20) + 0j),
        noise_map=ag.VisibilitiesNoiseMap(np.ones(20) + 1j),
        uv_wavelengths=np.random.default_rng(1).normal(scale=1.0e5, size=(20, 2)),
        real_space_mask=ag.Mask2D.circular(
            shape_native=SHAPE, pixel_scales=PIXEL_SCALE, radius=2.9
        ),
        transformer_class=ag.TransformerDFT,
    )


def _galaxies(light=ag.lp.Exponential, **kwargs):
    # The major axis points up, at an angle of 90 degrees, in the frame of the model.
    return [
        ag.Galaxy(
            redshift=0.5,
            bulge=light(
                ell_comps=ag.convert.ell_comps_from(axis_ratio=0.5, angle=90.0),
                effective_radius=0.4,
                **kwargs,
            ),
            mass=ag.mp.IsothermalSph(einstein_radius=0.8),
        )
    ]


def _centre_and_angle_from(array):
    """
    The (y, x) centre of an image on its axes, and how far anticlockwise its major axis is from the line which
    points up, from its light.
    """
    y, x = np.array(array.mask.derive_grid.unmasked.array).T
    weights = np.array(array.array) ** 2.0
    weights = weights / np.sum(weights)
    centre = np.array([np.sum(weights * y), np.sum(weights * x)])
    y, x = y - centre[0], x - centre[1]
    angle = 0.5 * np.arctan2(
        2.0 * np.sum(weights * x * y), np.sum(weights * (x**2.0 - y**2.0))
    )
    return centre, np.rad2deg(angle) % 180.0 - 90.0


def _marks_from(ax):
    """The vector of the shift's arrow, and how far anticlockwise the turned line is from the dashed one."""
    marks = [artist for artist in ax.get_children() if artist.get_gid() == GRID_TRANSFORM_GID]
    arrows = [mark for mark in marks if isinstance(mark, matplotlib.text.Annotation)]
    lines = [mark.get_xydata() for mark in marks if isinstance(mark, matplotlib.lines.Line2D)]

    x_centre = np.mean(ax.get_xlim())
    shift = [
        np.array(arrow.xy) - np.array(arrow.xyann)
        for arrow in arrows
        if arrow.xy[0] < x_centre
    ]
    turn = [np.rad2deg(np.arctan2(-(l[-1] - l[0])[0], (l[-1] - l[0])[1])) for l in lines[:2]]
    return (shift[0][::-1] if shift else None), (turn[1] - turn[0] if turn else None)


@pytest.mark.parametrize("dataset_model", dataset_models)
@pytest.mark.parametrize("light", [ag.lp.Exponential, ag.lp_linear.Exponential])
def test__fit_imaging__images_on_axes_of_dataset(dataset_model, light):
    fit = ag.FitImaging(
        dataset=_imaging(), galaxies=_galaxies(light), dataset_model=dataset_model
    )

    images = [fit.model_data, fit.blurred_image]
    images += list(fit.galaxy_image_dict.values())
    images += list(fit.galaxy_model_image_dict.values())
    images += fit.subtracted_images_of_galaxies_list
    if light is ag.lp.Exponential:
        images += [fit.unmasked_blurred_image]
        images += fit.unmasked_blurred_image_of_galaxies_list

    for image in images:
        assert image.mask.origin == fit.data.mask.origin
        assert image.geometry.extent == fit.data.geometry.extent

    # The galaxy has a centre of (0.0, 0.0), so on the axes of the dataset it is at the offset.
    centre, _ = _centre_and_angle_from(fit.model_data)
    assert centre == pytest.approx(np.array(dataset_model.grid_offset), abs=0.03)


@pytest.mark.parametrize("dataset_model", dataset_models)
def test__fit_interferometer__images_on_axes_of_dataset(dataset_model):
    fit = ag.FitInterferometer(
        dataset=_interferometer(), galaxies=_galaxies(), dataset_model=dataset_model
    )

    for image in [fit.profile_image, *fit.galaxy_image_dict.values()]:
        assert image.mask.origin == fit.dirty_image.mask.origin
        centre, _ = _centre_and_angle_from(image)
        assert centre == pytest.approx(np.array(dataset_model.grid_offset), abs=0.03)

    for visibilities in fit.galaxy_model_visibilities_dict.values():
        assert isinstance(visibilities, ag.Visibilities)


@pytest.mark.parametrize("dataset_model", dataset_models)
def test__subplot_fit__marks_show_how_the_model_moved(dataset_model, monkeypatch, tmp_path):
    fit = ag.FitImaging(
        dataset=_imaging(), galaxies=_galaxies(), dataset_model=dataset_model
    )
    figures = []
    monkeypatch.setattr(
        fit_imaging_plots, "_save_subplot", lambda fig, *args, **kwargs: figures.append(fig)
    )
    fit_imaging_plots.subplot_fit(fit, output_path=tmp_path, output_format="png")

    axes = {ax.get_title(): ax for ax in figures[0].axes if ax.get_title()}
    shift, turn = _marks_from(axes.pop("Model Image"))

    # The same image without the dataset model is centred on (0.0, 0.0) and points up.
    centre, angle = _centre_and_angle_from(fit.model_data)

    if any(dataset_model.grid_offset):
        assert shift / np.hypot(*shift) == pytest.approx(centre / np.hypot(*centre), abs=0.05)
    else:
        assert shift is None

    if dataset_model.grid_rotation_angle:
        assert turn == pytest.approx(angle, abs=1.0)
        assert angle == pytest.approx(-dataset_model.grid_rotation_angle, abs=1.0)
    else:
        assert turn is None

    for ax in axes.values():
        assert _marks_from(ax) == (None, None)


@pytest.mark.parametrize("dataset_model", dataset_models)
def test__subplot_galaxies__panels_and_overlays_on_axes_of_dataset(
    dataset_model, monkeypatch, tmp_path
):
    dataset = _imaging()
    galaxies = _galaxies()
    grid = dataset_model.transformed_grid_from(grid=dataset.grids.lp)

    panels = []
    monkeypatch.setattr(
        galaxies_plots,
        "plot_array",
        lambda array, positions=None, lines=None, **kwargs: panels.append(
            (array, positions, lines, kwargs["dataset_model"])
        ),
    )

    galaxies_plots.subplot_galaxies(
        galaxies=galaxies,
        grid=grid,
        output_path=tmp_path,
        positions=ag.Grid2DIrregular([(0.8, 0.0), (0.0, 0.0)]),
        dataset_model=dataset_model,
    )
    galaxies_plots.subplot_galaxy_images(
        galaxies=galaxies, grid=grid, output_path=tmp_path, dataset_model=dataset_model
    )
    assert len(panels) == 6

    for array, positions, lines, _ in panels:
        assert array.mask.origin == pytest.approx((0.0, 0.0))

        for overlay in (positions or []) + (lines or []):
            points = dataset_model.transformed_grid_from(
                grid=ag.Grid2DIrregular(np.array(overlay))
            )
            radii = np.hypot(*np.array(points.array).T)
            # The first position and the critical curve are on the Einstein ring.
            assert radii[0] == pytest.approx(0.8, abs=0.02)

    centre, _ = _centre_and_angle_from(panels[0][0])
    assert centre == pytest.approx(np.array(dataset_model.grid_offset), abs=0.03)
    assert panels[0][1][0][1] == pytest.approx(np.array(dataset_model.grid_offset))

    # Only the first panel of each figure is marked.
    assert [panel[3] is dataset_model for panel in panels] == [
        True, False, False, False, False, True,
    ]


@pytest.mark.usefixtures("one_draw_per_figure")
def test__no_offset_or_rotation__same_file(monkeypatch, tmp_path):
    """The values and mask of the images, and so the figure, are those of a fit without a `dataset_model`."""
    contents = []
    for i, dataset_model in enumerate((None, ag.DatasetModel())):
        fit = ag.FitImaging(
            dataset=_imaging(), galaxies=_galaxies(), dataset_model=dataset_model
        )
        assert fit.model_data.mask is fit.data.mask
        fit_imaging_plots.subplot_fit(fit, output_path=tmp_path / str(i), output_format="png")
        galaxies_plots.subplot_galaxies(
            galaxies=fit.galaxies,
            grid=fit.grids.lp,
            output_path=tmp_path / str(i),
            output_format="png",
            dataset_model=dataset_model,
        )
        files = sorted((tmp_path / str(i)).glob("*.png"))
        assert len(files) == 2
        contents.append([file.read_bytes() for file in files])

    assert contents[0] == contents[1]


@pytest.mark.parametrize("roll", [30.0, -65.0])
@pytest.mark.parametrize("rows_flipped", [False, True])
@pytest.mark.parametrize("grid_rotation_angle", [0.0, 10.0])
def test__from_wcs__marks_show_the_roll(
    roll, rows_flipped, grid_rotation_angle, monkeypatch, tmp_path
):
    """
    `DatasetModel.from_wcs` puts the roll in the `grid_linear_map`, with a flip if the FITS rows were not reversed.
    A fit without a `dataset_model`, whose galaxies are moved the way the marks say, has the same image.
    """
    cos, sin = np.cos(np.deg2rad(roll)), np.sin(np.deg2rad(roll))
    dataset_model = ag.DatasetModel.from_wcs(
        jacobian_arcsec_per_px=PIXEL_SCALE * np.array([[-cos, sin], [sin, cos]]),
        target_pixel=(33.5, 26.0),
        shape_native=SHAPE,
        pixel_scales=PIXEL_SCALE,
        rows_flipped=rows_flipped,
    )
    dataset_model.grid_rotation_angle = grid_rotation_angle

    def galaxies_from(centre, angle):
        # Two galaxies, because a flip cannot be seen in the image of one.
        return [
            ag.Galaxy(
                redshift=0.5,
                bulge=ag.lp.Exponential(
                    centre=centre(*yx),
                    ell_comps=ag.convert.ell_comps_from(axis_ratio=0.5, angle=angle(value)),
                    effective_radius=0.3,
                ),
            )
            for yx, value in (((0.0, 0.0), 20.0), ((0.9, 0.5), 75.0))
        ]

    dataset = _imaging()
    fit = ag.FitImaging(
        dataset=dataset,
        galaxies=galaxies_from(lambda y, x: (y, x), lambda angle: angle),
        dataset_model=dataset_model,
    )

    figures = []
    monkeypatch.setattr(
        fit_imaging_plots, "_save_subplot", lambda fig, *args, **kwargs: figures.append(fig)
    )
    fit_imaging_plots.subplot_fit(fit, output_path=tmp_path, output_format="png")
    ax = next(ax for ax in figures[0].axes if ax.get_title() == "Model Image")

    shift, turn = _marks_from(ax)
    labels = " ".join(text.get_text() for text in ax.texts)
    flip = [-1.0 if "up-down" in labels else 1.0, -1.0 if "left-right" in labels else 1.0]
    assert np.prod(flip) == (1.0 if rows_flipped else -1.0)
    assert "scaled" not in labels and "stretched" not in labels

    cos, sin = np.cos(np.deg2rad(turn)), np.sin(np.deg2rad(turn))

    def moved_centre(y, x):
        y, x = y * flip[0], x * flip[1]
        return shift[0] + y * cos + x * sin, shift[1] + x * cos - y * sin

    moved = ag.FitImaging(
        dataset=dataset,
        galaxies=galaxies_from(
            moved_centre, lambda angle: turn + np.prod(flip) * angle
        ),
    )
    assert fit.model_data.array == pytest.approx(moved.model_data.array, abs=1.0e-6)


@pytest.mark.parametrize("dataset_model", dataset_models)
@pytest.mark.parametrize("is_interferometer", [False, True])
def test__inversion__image_plane_mesh_on_axes_of_dataset(dataset_model, is_interferometer):
    """The mesh is put in the frame of the model by a fit, and is at its pixels again in the figure of the inversion."""
    from autoarray.inversion.plot import inversion_plots

    dataset = _interferometer() if is_interferometer else _imaging()
    mesh_grid = ag.Grid2DIrregular(dataset.mask.derive_grid.unmasked.array[::20])
    galaxy = ag.Galaxy(
        redshift=0.5,
        pixelization=ag.Pixelization(
            mesh=ag.mesh.Delaunay(pixels=len(mesh_grid)),
            regularization=ag.reg.Constant(coefficient=1.0),
        ),
    )
    cls = ag.FitInterferometer if is_interferometer else ag.FitImaging
    fit = cls(
        dataset=dataset,
        galaxies=[galaxy],
        dataset_model=dataset_model,
        adapt_images=ag.AdaptImages(
            galaxy_image_plane_mesh_grid_dict={
                galaxy: dataset_model.transformed_grid_from(mesh_grid)
            }
        ),
    )

    panels = {}
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(
            inversion_plots,
            "plot_array",
            lambda array, title, grid=None, **kwargs: panels.update({title: (array, grid)}),
        )
        monkeypatch.setattr(inversion_plots, "plot_mapper", lambda *args, **kwargs: None)
        monkeypatch.setattr(inversion_plots, "subplot_save", lambda *args, **kwargs: None)
        inversion_plots.subplot_of_mapper(getattr(fit, "inversion_with_data", fit.inversion))

    assert np.array(panels["Mesh Pixel Grid Overlaid"][1]) == pytest.approx(mesh_grid.array)

    count = np.zeros(dataset.mask.pixels_in_mask)
    count[::20] = 1.0
    assert np.array_equal(panels["Mesh Pixels Per Image Pixels"][0].array, count)

    assert len(panels) == 6
    for array, _ in panels.values():
        assert array.mask.origin == (0.0, 0.0)
