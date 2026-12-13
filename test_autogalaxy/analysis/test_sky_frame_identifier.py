"""
The dataset's sky frame feeds the fit identifier (north-up phase 2b, PyAutoGalaxy#851).

A fit to imaging loaded with ``orientation="north_up"`` (or ``"wcs"``) is tagged ``"sky_frame=north_up"``
(``AnalysisDataset.identifier_tag``): it gets its own identifier, records the tag and a resume of its output with
data in another frame raises. A fit to default-loaded data (frame ``"unknown"``) is untagged and keeps exactly the
identifier it had on main. The aggregator restores the recorded frame, so a refit of a rebuilt dataset reproduces
the identifier.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

import autofit as af
import autoarray as aa
import autogalaxy as ag
from autofit import exc as af_exc
from autofit.aggregator.search_output import SearchOutput

from autogalaxy.aggregator import agg_util
from autogalaxy.aggregator.imaging.imaging import _imaging_from
from autoarray.structures.arrays.orientation import sky_frame_from

from test_autogalaxy.analysis.test_north_up_typed_writers import (  # noqa: F401
    PIXEL_SCALE,
    _StubResult,
    _load,
    make_external_files,
)

PINNED_DEFAULT_IDENTIFIER = "8426725b660c7698a25720dd0bab64d6"
"""
The identifier of ``_fit`` on default-loaded data, computed on origin/main (PyAutoGalaxy bc42f2a8, PyAutoFit
ef0e9b2c7) before the sky frame existed.
"""

NORTH_UP_TAG = "sky_frame=north_up"


def _model():
    return af.Collection(
        galaxies=af.Collection(
            galaxy=af.Model(ag.Galaxy, redshift=0.5, bulge=ag.lp.Sersic)
        )
    )


def _fit(dataset, path_prefix, name="sky_frame_pin", **paths_kwargs):
    search = ag.m.MockSearch(name=name)
    search.paths = af.DirectoryPaths(
        name=name, path_prefix=str(path_prefix), **paths_kwargs
    )
    search.fit(
        model=_model(), analysis=ag.AnalysisImaging(dataset=dataset, use_jax=False)
    )
    return search


def _dataset_hdus(search):
    with fits.open(Path(search.paths.image_path) / "dataset.fits") as hdu_list:
        return [hdu.header.copy() for hdu in hdu_list]


# --- identifier ------------------------------------------------------------------------


def test__default_loaded_fit__identifier_and_output_unchanged(external_files, tmp_path):
    dataset = _load(external_files)
    assert dataset.sky_frame == "unknown"
    assert ag.AnalysisImaging(dataset=dataset).identifier_tag() is None

    search = _fit(dataset, tmp_path)

    assert search.paths.identifier == PINNED_DEFAULT_IDENTIFIER
    assert not (Path(search.paths.output_path) / "files" / "analysis_tag.json").exists()
    assert all("PYFRAME" not in header for header in _dataset_hdus(search))


def test__north_up_fit__distinct_identifier_records_tag_and_frame(external_files, tmp_path):
    dataset = _load(external_files, orientation="north_up")
    assert dataset.sky_frame == "north_up"
    assert ag.AnalysisImaging(dataset=dataset).identifier_tag() == NORTH_UP_TAG

    search = _fit(dataset, tmp_path)

    assert search.paths.identifier != PINNED_DEFAULT_IDENTIFIER
    record = Path(search.paths.output_path) / "files" / "analysis_tag.json"
    assert json.loads(record.read_text()) == {"analysis_tag": NORTH_UP_TAG}

    # mask, data, noise_map, psf, over_sample_size_lp, over_sample_size_pixelization
    assert [header.get("PYFRAME") for header in _dataset_hdus(search)] == ["NORTH_UP"] * 6


@pytest.mark.parametrize(
    "paths_kwargs",
    [{"is_identifier_in_paths": False}, {"identifier": "custom_sky_frame"}],
    ids=["identifier_not_in_paths", "custom_identifier"],
)
@pytest.mark.parametrize(
    "first, second", [("north_up", "native"), ("native", "north_up")]
)
def test__resume_in_another_frame__raises(
    external_files, tmp_path, paths_kwargs, first, second
):
    """
    With the identifier bypassed, the same output is resumed with the data loaded in the other frame: refused
    both ways (a north-up output by its recorded tag; an untagged output holding a fit by PyAutoFit's 2b check).
    """
    _fit(_load(external_files, orientation=first), tmp_path, **paths_kwargs)

    with pytest.raises(af_exc.AnalysisTagMismatch):
        _fit(_load(external_files, orientation=second), tmp_path, **paths_kwargs)

    # The same frame resumes.
    _fit(_load(external_files, orientation=first), tmp_path, **paths_kwargs)


# --- aggregator ------------------------------------------------------------------------


def test__aggregator_rebuild__restores_frame_and_refits_to_same_identifier(
    external_files, tmp_path
):
    search = _fit(_load(external_files, orientation="north_up"), tmp_path)

    (rebuilt,) = _imaging_from(fit=SearchOutput(Path(search.paths.output_path)))

    assert rebuilt.sky_frame == "north_up"
    assert rebuilt.mask.sky_frame == "north_up"
    assert sky_frame_from(rebuilt.noise_map) == "north_up"
    assert sky_frame_from(rebuilt.psf.kernel) == "north_up"

    refit = _fit(rebuilt, tmp_path)
    assert refit.paths.identifier == search.paths.identifier


def test__aggregator_rebuild__default_fit_stays_unknown(external_files, tmp_path):
    search = _fit(_load(external_files), tmp_path)

    (rebuilt,) = _imaging_from(fit=SearchOutput(Path(search.paths.output_path)))

    assert rebuilt.sky_frame == "unknown"
    assert _fit(rebuilt, tmp_path).paths.identifier == PINNED_DEFAULT_IDENTIFIER


def test__aggregator_adapt_images__restore_frame(tmp_path):
    from autogalaxy.galaxy.plot.adapt_plots import fits_adapt_images

    mask = ag.Mask2D(
        mask=np.asarray(
            ag.Mask2D.circular(shape_native=(7, 7), pixel_scales=PIXEL_SCALE, radius=0.3)
        ),
        pixel_scales=PIXEL_SCALE,
        sky_frame="north_up",
    )
    image = ag.Array2D(values=np.arange(mask.pixels_in_mask, dtype=float) + 1.0, mask=mask)

    fits_adapt_images(
        adapt_images=ag.AdaptImages(galaxy_name_image_dict={"('galaxies', 'source')": image}),
        output_path=tmp_path,
    )

    with fits.open(tmp_path / "adapt_images.fits") as hdu_list:
        assert [hdu.header.get("PYFRAME") for hdu in hdu_list] == ["NORTH_UP"] * 2
        hdus = fits.HDUList([hdu.copy() for hdu in hdu_list])

    fit = SimpleNamespace(
        children=[],
        value=lambda name: {"adapt_images": hdus}.get(name),
        model=af.Collection(
            galaxies=af.Collection(source=af.Model(ag.Galaxy, redshift=1.0))
        ),
    )
    (adapt_images,) = agg_util.adapt_images_from(fit=fit)

    assert adapt_images.mask.sky_frame == "north_up"
    assert sky_frame_from(adapt_images.galaxy_name_image_dict["('galaxies', 'source')"]) == "north_up"


# --- adapt images ----------------------------------------------------------------------


def _adapt_images_on(dataset):
    return ag.AdaptImages(galaxy_name_image_dict={"('galaxies', 'galaxy')": dataset.data})


@pytest.mark.parametrize(
    "dataset_orientation, adapt_orientation",
    [("north_up", "native"), ("native", "north_up")],
)
def test__adapt_images_in_another_frame__raise_before_fit(
    external_files, tmp_path, dataset_orientation, adapt_orientation
):
    analysis = ag.AnalysisImaging(
        dataset=_load(external_files, orientation=dataset_orientation),
        adapt_images=_adapt_images_on(_load(external_files, orientation=adapt_orientation)),
        use_jax=False,
    )

    with pytest.raises(ag.exc.AnalysisException, match="sky frame"):
        analysis.check_adapt_images_sky_frame()

    search = ag.m.MockSearch(name="sky_frame_adapt")
    search.paths = af.DirectoryPaths(name="sky_frame_adapt", path_prefix=str(tmp_path))
    with pytest.raises(ag.exc.AnalysisException, match="sky frame"):
        search.fit(model=_model(), analysis=analysis)


@pytest.mark.parametrize("orientation", ["north_up", "native"])
def test__adapt_images_in_the_same_frame__pass(external_files, orientation):
    dataset = _load(external_files, orientation=orientation)

    ag.AnalysisImaging(
        dataset=dataset, adapt_images=_adapt_images_on(dataset), use_jax=False
    ).check_adapt_images_sky_frame()


def test__adapt_mask_in_another_frame__raises(external_files):
    dataset = _load(external_files, orientation="north_up")

    # Images in the dataset's frame (by header), on a mask of unknown frame.
    image = ag.Array2D(
        values=dataset.data.native,
        mask=ag.Mask2D(mask=np.asarray(dataset.mask), pixel_scales=PIXEL_SCALE),
        header=ag.Header(sky_frame="north_up"),
    )
    analysis = ag.AnalysisImaging(
        dataset=dataset,
        adapt_images=ag.AdaptImages(galaxy_name_image_dict={"('galaxies', 'galaxy')": image}),
        use_jax=False,
    )

    with pytest.raises(ag.exc.AnalysisException, match="adapt mask"):
        analysis.check_adapt_images_sky_frame()


def test__adapt_image_cache__frame_stored_restored_and_mismatch_misses(tmp_path):
    from autogalaxy.analysis.adapt_images.adapt_images import (
        galaxy_name_image_dict_via_result_from,
    )

    circular = ag.Mask2D.circular(shape_native=(7, 7), pixel_scales=PIXEL_SCALE, radius=0.3)
    north_up_mask = ag.Mask2D(
        mask=np.asarray(circular), pixel_scales=PIXEL_SCALE, sky_frame="north_up"
    )

    def dataset_on(mask, sky_frame):
        data = ag.Array2D(
            values=np.arange(49.0).reshape(7, 7) + 1.0,
            mask=mask,
            header=ag.Header(sky_frame=sky_frame),
        )
        return SimpleNamespace(data=data, mask=mask, sky_frame=sky_frame)

    north_up = dataset_on(north_up_mask, "north_up")
    unknown = dataset_on(circular, "unknown")

    image = ag.Array2D(values=np.arange(circular.pixels_in_mask, dtype=float) + 1.0, mask=north_up_mask)
    image_dict = {"('galaxies', 'source')": image}

    files_path = tmp_path / "files"
    files_path.mkdir()
    cache_path = files_path / "galaxy_images_snr.fits"

    cold = galaxy_name_image_dict_via_result_from(
        result=_StubResult(files_path, image_dict, dataset=north_up)
    )
    assert sky_frame_from(cold["('galaxies', 'source')"]) == "north_up"

    with fits.open(cache_path) as hdu_list:
        assert [hdu.header.get("PYFRAME") for hdu in hdu_list] == ["NORTH_UP"] * 2

    warm = galaxy_name_image_dict_via_result_from(
        result=_StubResult(files_path, image_dict, dataset=north_up, poisoned=True)
    )
    warm_image = warm["('galaxies', 'source')"]
    assert sky_frame_from(warm_image) == "north_up"
    assert warm_image.mask.sky_frame == "north_up"

    # Equal pixels, data of unknown frame: a miss, so the images are recomputed.
    with pytest.raises(AssertionError, match="recompute path taken"):
        galaxy_name_image_dict_via_result_from(
            result=_StubResult(files_path, image_dict, dataset=unknown, poisoned=True)
        )


# --- factor graphs, ellipse, interferometer --------------------------------------------


def test__factor_graph__north_up_and_native_imaging_raise(external_files):
    """
    Ruling R1: a joint fit mixing a tagged and an untagged analysis is refused.
    """
    graph = af.FactorGraphModel(
        *[
            af.AnalysisFactor(
                _model(),
                ag.AnalysisImaging(dataset=_load(external_files, orientation=o), use_jax=False),
            )
            for o in ("north_up", "native")
        ]
    )

    with pytest.raises(af_exc.SearchException, match="different identifier tags"):
        graph.identifier_tag()


def test__ellipse__tagged_by_frame(external_files):
    assert ag.AnalysisEllipse(
        dataset=_load(external_files, orientation="north_up")
    ).identifier_tag() == NORTH_UP_TAG
    assert ag.AnalysisEllipse(dataset=_load(external_files)).identifier_tag() is None


def test__interferometer_with_north_up_real_space_mask__untagged(interferometer_7):
    real_space_mask = aa.Mask2D(
        mask=np.asarray(interferometer_7.real_space_mask),
        pixel_scales=interferometer_7.real_space_mask.pixel_scales,
        sky_frame="north_up",
    )
    dataset = ag.Interferometer(
        data=interferometer_7.data,
        noise_map=interferometer_7.noise_map,
        uv_wavelengths=interferometer_7.uv_wavelengths,
        real_space_mask=real_space_mask,
        transformer_class=ag.TransformerDFT,
    )

    assert dataset.sky_frame == "unknown"
    assert ag.AnalysisInterferometer(dataset=dataset, use_jax=False).identifier_tag() is None
