"""
Aggregator reloads of adapt images (`agg_util.adapt_images_from`) read back the FITS files
`fits_adapt_images` writes, including fits whose adapt mesh writes no image-plane mesh grids.
"""
from types import SimpleNamespace

from astropy.io import fits

import autofit as af
import autogalaxy as ag

from autogalaxy.aggregator import agg_util
from autogalaxy.galaxy.plot.adapt_plots import fits_adapt_images


def _fake_fit(values, model):
    """A `Fit` stand-in whose `value(name)` returns `values.get(name)` (None for a missing file)."""
    return SimpleNamespace(
        children=[], value=lambda name: values.get(name), model=model
    )


def _rectangular_adapt_model():
    pixelization = af.Model(
        ag.Pixelization,
        mesh=ag.mesh.RectangularBilinearAdaptImage(shape=(5, 5)),
        regularization=ag.reg.Constant,
    )
    source = af.Model(ag.Galaxy, redshift=1.0, pixelization=pixelization)

    return af.Collection(galaxies=af.Collection(source=source))


def _written_values_from(adapt_images, output_path):
    """Write `adapt_images` the way a search does, then load each file it wrote as `Fit.value` would."""
    fits_adapt_images(adapt_images=adapt_images, output_path=output_path)

    values = {}

    for name in ("adapt_images", "adapt_image_plane_mesh_grids"):
        file = output_path / f"{name}.fits"
        if file.exists():
            values[name] = fits.open(file)

    return values


def test__adapt_images_from__rectangular_adapt_mesh__no_mesh_grid_file(
    masked_imaging_7x7, tmp_path
):
    source_image = masked_imaging_7x7.data
    adapt_images = ag.AdaptImages(
        galaxy_name_image_dict={"('galaxies', 'source')": source_image},
    )

    values = _written_values_from(adapt_images=adapt_images, output_path=tmp_path)

    assert "adapt_image_plane_mesh_grids" not in values

    adapt_images_reloaded = agg_util.adapt_images_from(
        fit=_fake_fit(values=values, model=_rectangular_adapt_model())
    )[0]

    assert adapt_images_reloaded.galaxy_name_image_plane_mesh_grid_dict is None
    assert adapt_images_reloaded.galaxy_image_plane_mesh_grid_dict is None
    assert list(adapt_images_reloaded.galaxy_name_image_dict) == [
        "('galaxies', 'source')"
    ]
    assert (
        adapt_images_reloaded.galaxy_name_image_dict["('galaxies', 'source')"].array
        == source_image.array
    ).all()


def test__adapt_images_from__with_mesh_grid_file__reloads_mesh_grids(
    masked_imaging_7x7, tmp_path
):
    mesh_grid = ag.Grid2DIrregular(values=[(0.1, 0.2), (0.3, -0.4), (-0.5, 0.6)])
    adapt_images = ag.AdaptImages(
        galaxy_name_image_dict={"('galaxies', 'source')": masked_imaging_7x7.data},
        galaxy_name_image_plane_mesh_grid_dict={"('galaxies', 'source')": mesh_grid},
    )

    values = _written_values_from(adapt_images=adapt_images, output_path=tmp_path)

    adapt_images_reloaded = agg_util.adapt_images_from(
        fit=_fake_fit(values=values, model=_rectangular_adapt_model())
    )[0]

    reloaded_grid = adapt_images_reloaded.galaxy_name_image_plane_mesh_grid_dict[
        "('galaxies', 'source')"
    ]

    assert reloaded_grid.in_list == mesh_grid.in_list


def test__adapt_images_from__database_child_without_model__uses_parent_model(
    masked_imaging_7x7, tmp_path
):
    """
    A combined fit read from the database holds its adapt images per child, but a child stores no model of its
    own (``child.model`` is ``None``), so each child's adapt images are updated from the parent's model.
    """
    source_image = masked_imaging_7x7.data
    adapt_images = ag.AdaptImages(
        galaxy_name_image_dict={"('galaxies', 'source')": source_image},
    )

    child_values = _written_values_from(adapt_images=adapt_images, output_path=tmp_path)

    children = [_fake_fit(values=child_values, model=None) for _ in range(2)]
    parent = SimpleNamespace(
        children=children,
        value=lambda name: None,
        model=_rectangular_adapt_model(),
    )

    adapt_images_list = agg_util.adapt_images_from(fit=parent)

    assert len(adapt_images_list) == 2
    for adapt_images_reloaded in adapt_images_list:
        assert (
            adapt_images_reloaded.galaxy_name_image_dict["('galaxies', 'source')"].array
            == source_image.array
        ).all()


def test__adapt_images_from__children_of_a_graph__use_the_model_of_their_analysis(
    masked_imaging_7x7, tmp_path
):
    """
    The names of the adapt images are the paths of the galaxies in the model of each analysis, which is one entry
    of the model of the graph, so they are matched to the galaxies of that entry.
    """
    name = "('galaxies', 'source')"

    children = []
    for index in range(2):
        output_path = tmp_path / str(index)
        output_path.mkdir()

        adapt_images = ag.AdaptImages(
            galaxy_name_image_dict={name: (index + 1.0) * masked_imaging_7x7.data},
            galaxy_name_image_plane_mesh_grid_dict={
                name: ag.Grid2DIrregular(values=[(float(index), 0.2), (0.3, -0.4)])
            },
        )
        children.append(
            _fake_fit(
                values=_written_values_from(
                    adapt_images=adapt_images, output_path=output_path
                ),
                model=None,
            )
        )

    factor_graph = af.FactorGraphModel(
        *[
            af.AnalysisFactor(
                prior_model=_rectangular_adapt_model(),
                analysis=ag.AnalysisImaging(dataset=masked_imaging_7x7, use_jax=False),
            )
            for _ in range(2)
        ],
        use_jax=False,
    )

    parent = SimpleNamespace(
        children=children,
        value=lambda name: None,
        model=factor_graph.global_prior_model,
    )

    adapt_images_list = agg_util.adapt_images_from(fit=parent)

    for index, adapt_images in enumerate(adapt_images_list):
        assert adapt_images.galaxy_path_list == [name]

        (image,) = adapt_images.galaxy_image_dict.values()
        (mesh_grid,) = adapt_images.galaxy_image_plane_mesh_grid_dict.values()

        assert (image.array == (index + 1.0) * masked_imaging_7x7.data.array).all()
        assert mesh_grid.in_list[0] == (float(index), 0.2)
