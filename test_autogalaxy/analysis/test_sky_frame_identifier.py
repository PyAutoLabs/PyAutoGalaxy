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

# The fits write their figures, which are not what is tested.
pytestmark = pytest.mark.usefixtures("one_draw_per_figure")

PINNED_DEFAULT_IDENTIFIER = "8426725b660c7698a25720dd0bab64d6"
"""
The identifier of ``_fit`` on default-loaded data, computed on origin/main (PyAutoGalaxy bc42f2a8, PyAutoFit
ef0e9b2c7) before the sky frame existed.
"""

NORTH_UP_TAG = "sky_frame=north_up"


@pytest.fixture(autouse=True)
def sky_frame_in_identifier(monkeypatch):
    """
    These tests cover the per-frame identifier, which is off by default (``SKY_FRAME_IN_IDENTIFIER``, human ruling
    2026-12-14) and kept for later: switch it on here. The default is tested in ``test_sky_frame_identifier_off.py``.
    """
    monkeypatch.setattr(
        "autogalaxy.analysis.analysis.dataset.SKY_FRAME_IN_IDENTIFIER", True
    )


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


class _Interrupted(Exception):
    pass


@pytest.mark.parametrize(
    "paths_kwargs",
    [{"is_identifier_in_paths": False}, {"identifier": "custom_interrupted"}],
    ids=["identifier_not_in_paths", "custom_identifier"],
)
def test__untagged_run_interrupted_after_save_attributes__tagged_retry_replaces_dataset(
    external_files, tmp_path, monkeypatch, paths_kwargs
):
    """
    An untagged fit interrupted after ``save_attributes`` (``image/dataset.fits`` written, no samples) leaves a
    metadata-only output, which a north-up retry may start in. Its stale dataset is replaced, so the aggregator
    rebuilds the north-up pixels in their frame, not the old native ones.
    """

    def interrupt(self, model, analysis):
        raise _Interrupted()

    with monkeypatch.context() as m:
        m.setattr(ag.m.MockSearch, "_fit", interrupt)
        with pytest.raises(_Interrupted):
            _fit(_load(external_files), tmp_path, **paths_kwargs)

    native_search = ag.m.MockSearch(name="sky_frame_pin")
    native_search.paths = af.DirectoryPaths(
        name="sky_frame_pin", path_prefix=str(tmp_path), **paths_kwargs
    )
    output = Path(native_search.paths.output_path)
    assert (output / "image" / "dataset.fits").exists()
    assert not native_search.paths.holds_prior_fit()

    north_up = _load(external_files, orientation="north_up")
    search = _fit(north_up, tmp_path, **paths_kwargs)
    assert Path(search.paths.output_path) == output

    assert [header.get("PYFRAME") for header in _dataset_hdus(search)] == ["NORTH_UP"] * 6

    (rebuilt,) = _imaging_from(fit=SearchOutput(output))
    assert rebuilt.sky_frame == "north_up"
    assert np.array_equal(rebuilt.data.array, north_up.data.array)
    assert not np.array_equal(rebuilt.data.array, _load(external_files).data.array)


def test__database_dataset_in_another_frame__replaced(external_files):
    """
    The database store: a ``dataset`` HDU list recorded by a fit to the data in another frame is replaced, one in
    the same frame is kept (a resume).
    """
    import sqlalchemy as sa
    from autofit import database as db

    engine = sa.create_engine("sqlite://")
    session = sa.orm.sessionmaker(bind=engine)()
    db.Base.metadata.create_all(engine)

    paths = af.DatabasePaths(session, name="sky_frame_db")
    paths.model = _model()
    paths.search = ag.m.MockSearch(name="sky_frame_db")
    paths.analysis_tag = NORTH_UP_TAG

    def stored_frames():
        (stored,) = [f for f in paths.fit.fits if f.name == "dataset"]
        return [hdu.header.get("PYFRAME") for hdu in stored.value]

    ag.AnalysisImaging(dataset=_load(external_files), use_jax=False).save_attributes(
        paths=paths
    )
    assert stored_frames() == [None] * 6

    north_up = ag.AnalysisImaging(
        dataset=_load(external_files, orientation="north_up"), use_jax=False
    )
    north_up.save_attributes(paths=paths)
    assert stored_frames() == ["NORTH_UP"] * 6

    (stored,) = [f for f in paths.fit.fits if f.name == "dataset"]
    north_up.save_attributes(paths=paths)
    assert [f for f in paths.fit.fits if f.name == "dataset"] == [stored]

    session.close()
    engine.dispose()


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


def _fit_imaging_of(search):
    from autogalaxy.aggregator.imaging.fit_imaging import _fit_imaging_from

    return _fit_imaging_from(
        fit=SearchOutput(Path(search.paths.output_path)),
        instance=_model().instance_from_prior_medians(),
    )


@pytest.mark.parametrize("orientation", ["north_up", "native"])
def test__aggregator_fit_imaging__rebuilds_in_the_recorded_frame(
    external_files, tmp_path, orientation
):
    search = _fit(_load(external_files, orientation=orientation), tmp_path)

    (fit,) = _fit_imaging_of(search)

    assert fit.dataset.sky_frame == ("north_up" if orientation == "north_up" else "unknown")


def test__aggregator_fit_imaging__dataset_not_in_the_recorded_frame__raises(
    external_files, tmp_path
):
    """
    A tagged fit whose stored dataset rebuilds untagged (here replaced by a default fit's) is refused, not
    silently rebuilt as unknown.
    """
    import shutil

    native = _fit(_load(external_files), tmp_path / "native")
    north_up = _fit(_load(external_files, orientation="north_up"), tmp_path / "north_up")

    shutil.copy(
        Path(native.paths.image_path) / "dataset.fits",
        Path(north_up.paths.image_path) / "dataset.fits",
    )

    with pytest.raises(ag.exc.AnalysisException, match="recorded analysis tag"):
        _fit_imaging_of(north_up)


def test__aggregator_fit_imaging__stale_adapt_images_in_another_frame__raise(
    external_files, tmp_path
):
    """
    A north-up fit beside stale adapt images from a native fit: refused before the ``FitImaging`` is built.
    """
    from autogalaxy.galaxy.plot.adapt_plots import fits_adapt_images

    north_up = _fit(_load(external_files, orientation="north_up"), tmp_path)

    fits_adapt_images(
        adapt_images=ag.AdaptImages(
            galaxy_name_image_dict={"('galaxies', 'galaxy')": _load(external_files).data}
        ),
        output_path=north_up.paths.image_path,
    )

    with pytest.raises(ag.exc.AnalysisException, match="sky frame"):
        _fit_imaging_of(north_up)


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


def test__second_adapt_image_mask_in_another_frame__raises(external_files):
    """
    Every adapt image's mask is checked, not only ``AdaptImages.mask`` (the first image's): two north-up images,
    the first on the dataset's mask, the second on a mask of unknown frame.
    """
    dataset = _load(external_files, orientation="north_up")

    second = ag.Array2D(
        values=dataset.data.native,
        mask=ag.Mask2D(mask=np.asarray(dataset.mask), pixel_scales=PIXEL_SCALE),
        header=ag.Header(sky_frame="north_up"),
    )
    analysis = ag.AnalysisImaging(
        dataset=dataset,
        adapt_images=ag.AdaptImages(
            galaxy_name_image_dict={
                "('galaxies', 'lens')": dataset.data,
                "('galaxies', 'source')": second,
            }
        ),
        use_jax=False,
    )
    assert analysis.adapt_images.mask.sky_frame == "north_up"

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


def test__north_up_imaging_without_explicit_mask__model_data_carries_the_frame(
    external_files,
):
    """
    North-up imaging used without ``apply_mask``: its implicit mask is in the data's frame, so the fit's model
    data and the galaxies' model image (computed by the library on that mask) are north-up too.
    """
    dataset = ag.Imaging.from_fits(
        data_path=external_files / "data.fits",
        noise_map_path=external_files / "noise_map.fits",
        psf_path=external_files / "psf.fits",
        pixel_scales=PIXEL_SCALE,
        orientation="north_up",
    )
    assert dataset.mask.sky_frame == "north_up"

    galaxy = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=1.0))
    fit = ag.FitImaging(dataset=dataset, galaxies=[galaxy])

    assert sky_frame_from(fit.model_data) == "north_up"
    assert sky_frame_from(
        ag.Galaxies(galaxies=[galaxy]).image_2d_from(grid=dataset.grids.lp)
    ) == "north_up"


# --- stale dataset replacement is narrow (re-review) -----------------------------------

from autogalaxy.analysis.analysis.dataset import AnalysisDataset


def _hdu_list(frames):
    """A six-HDU ``dataset.fits`` stand-in whose HDU ``i`` has ``PYFRAME`` ``frames[i]`` (no card for ``None``)."""
    hdus = [fits.PrimaryHDU(data=np.zeros((3, 3)))] + [
        fits.ImageHDU(data=np.full((3, 3), float(i))) for i in range(1, 6)
    ]
    for hdu, frame in zip(hdus, frames):
        if frame is not None:
            hdu.header["PYFRAME"] = frame
    return fits.HDUList(hdus)


NORTH_UP_CARDS = ["NORTH_UP"] * 6


def _stored_bytes(paths):
    return (Path(paths.image_path) / "dataset.fits").read_bytes()


def _directory_paths_with_stale_dataset(tmp_path, name="stale"):
    paths = af.DirectoryPaths(name=name, path_prefix=str(tmp_path), is_identifier_in_paths=False)
    _hdu_list([None] * 6).writeto(Path(paths.image_path) / "dataset.fits")
    return paths


def test__save_dataset_fits__north_up_psf_only__does_not_replace(tmp_path):
    """
    The decision is the dataset's own frame (its data HDU): a north-up PSF beside data of unknown frame does not
    make the stored dataset stale.
    """
    paths = _directory_paths_with_stale_dataset(tmp_path)
    before = _stored_bytes(paths)

    AnalysisDataset._save_dataset_fits(
        paths=paths, hdu_list=_hdu_list([None, None, None, "NORTH_UP", None, None])
    )

    assert _stored_bytes(paths) == before


@pytest.mark.parametrize(
    "fit_marker", ["files/samples.csv", ".completed", "files/search_internal/", "zip"]
)
def test__save_dataset_fits__output_holding_a_fit__not_replaced(tmp_path, fit_marker):
    """
    A stale dataset beside a fit (samples, a completed marker, a search's internal state or a zip) is never
    rewritten, even for a north-up dataset: only a metadata-only output is.
    """
    paths = _directory_paths_with_stale_dataset(tmp_path)
    output = Path(paths.output_path)
    if fit_marker == "zip":
        Path(paths._zip_path).write_bytes(b"")
    elif fit_marker.endswith("/"):
        (output / fit_marker).mkdir(parents=True)
    else:
        (output / fit_marker).parent.mkdir(parents=True, exist_ok=True)
        (output / fit_marker).write_text("")
    before = _stored_bytes(paths)

    AnalysisDataset._save_dataset_fits(paths=paths, hdu_list=_hdu_list(NORTH_UP_CARDS))

    assert _stored_bytes(paths) == before


def test__save_dataset_fits__combined_analysis_of_search_holding_a_fit__not_replaced(tmp_path):
    """
    An analysis of a combined fit keeps its dataset under ``analyses/analysis_<i>``; the samples are the search's.
    """
    from autofit.non_linear.paths.sub_directory_paths import SubDirectoryPaths

    parent = af.DirectoryPaths(name="combined", path_prefix=str(tmp_path), is_identifier_in_paths=False)
    (Path(parent.output_path) / "files").mkdir(parents=True)
    (Path(parent.output_path) / "files" / "samples.csv").write_text("")

    paths = SubDirectoryPaths(parent=parent, analysis_name="analyses/analysis_0")
    _hdu_list([None] * 6).writeto(Path(paths.image_path) / "dataset.fits")
    before = _stored_bytes(paths)

    AnalysisDataset._save_dataset_fits(paths=paths, hdu_list=_hdu_list(NORTH_UP_CARDS))

    assert _stored_bytes(paths) == before


def _database_paths(name):
    import sqlalchemy as sa
    from autofit import database as db

    engine = sa.create_engine("sqlite://")
    session = sa.orm.sessionmaker(bind=engine)()
    db.Base.metadata.create_all(engine)

    paths = af.DatabasePaths(session, name=name, is_identifier_in_paths=False)
    paths.model = _model()
    paths.search = ag.m.MockSearch(name=name)
    return paths, session, engine


def _stored_database_frames(paths):
    (stored,) = [f for f in paths.fit.fits if f.name == "dataset"]
    return [hdu.header.get("PYFRAME") for hdu in stored.value]


def test__save_dataset_fits__database_run__never_rewrites_directory_dataset(tmp_path):
    """
    Database paths replace their own row's dataset, never an existing ``image/dataset.fits``, which may belong to
    a (completed) directory fit sharing the identifier-free output.
    """
    paths, session, engine = _database_paths("db_isolated")
    _hdu_list([None] * 6).writeto(Path(paths.image_path) / "dataset.fits", overwrite=True)
    before = _stored_bytes(paths)

    AnalysisDataset._save_dataset_fits(paths=paths, hdu_list=_hdu_list(NORTH_UP_CARDS))

    assert _stored_bytes(paths) == before
    assert _stored_database_frames(paths) == NORTH_UP_CARDS

    session.close()
    engine.dispose()


def test__save_dataset_fits__database_row_holding_a_fit__not_replaced():
    paths, session, engine = _database_paths("db_complete")
    AnalysisDataset._save_dataset_fits(paths=paths, hdu_list=_hdu_list([None] * 6))
    paths.fit.is_complete = True

    AnalysisDataset._save_dataset_fits(paths=paths, hdu_list=_hdu_list(NORTH_UP_CARDS))

    assert _stored_database_frames(paths) == [None] * 6

    session.close()
    engine.dispose()


def test__save_dataset_fits__database_default_resume__does_not_load_stored_hdus(monkeypatch):
    """
    A default (unknown-frame) resume inspects only the stored names, as before frames existed: the stored HDU data
    is never materialised.
    """
    from autofit.database.model.array import Fits

    paths, session, engine = _database_paths("db_default_resume")
    AnalysisDataset._save_dataset_fits(paths=paths, hdu_list=_hdu_list([None] * 6))

    def _poison(self):
        raise AssertionError("stored dataset HDUs loaded on a default resume")

    monkeypatch.setattr(Fits, "value", property(_poison))
    monkeypatch.setattr(Fits, "hdu_list", property(_poison))

    AnalysisDataset._save_dataset_fits(paths=paths, hdu_list=_hdu_list([None] * 6))

    session.close()
    engine.dispose()


# --- adapt images of a combined fit (re-review) ----------------------------------------


def test__aggregator_adapt_images__per_child_of_combined_fit(external_files, tmp_path):
    """
    A combined fit keeps adapt images under each ``analyses/analysis_<i>/image``, not the parent's: they are loaded
    and checked per child (a child without them gives ``None``), so a stale child set is refused.
    """
    from autogalaxy.galaxy.plot.adapt_plots import fits_adapt_images

    def child_with_adapt_images(data, folder):
        folder.mkdir()
        fits_adapt_images(
            adapt_images=ag.AdaptImages(galaxy_name_image_dict={"('galaxies', 'galaxy')": data}),
            output_path=folder,
        )
        with fits.open(folder / "adapt_images.fits") as hdu_list:
            hdus = fits.HDUList([hdu.copy() for hdu in hdu_list])
        return SimpleNamespace(
            children=[],
            value=lambda name: {"adapt_images": hdus}.get(name),
            model=_model(),
        )

    north_up = _load(external_files, orientation="north_up")
    without = SimpleNamespace(children=[], value=lambda name: None, model=_model())
    parent = SimpleNamespace(
        children=[child_with_adapt_images(north_up.data, tmp_path / "a0"), without],
        value=lambda name: {"analysis_tag": {"analysis_tag": NORTH_UP_TAG}}.get(name),
        model=_model(),
    )

    first, second = agg_util.adapt_images_from(fit=parent)
    assert second is None
    assert sky_frame_from(first.galaxy_name_image_dict["('galaxies', 'galaxy')"]) == "north_up"
    agg_util.check_sky_frames_of_fit(
        fit=parent, dataset_list=[north_up, north_up], adapt_images_list=[first, second]
    )

    parent.children[0] = child_with_adapt_images(_load(external_files).data, tmp_path / "a1")
    with pytest.raises(ag.exc.AnalysisException, match="sky frame"):
        agg_util.check_sky_frames_of_fit(
            fit=parent,
            dataset_list=[north_up, north_up],
            adapt_images_list=agg_util.adapt_images_from(fit=parent),
        )
