"""
The default (``SKY_FRAME_IN_IDENTIFIER`` off, human ruling 2026-12-14): a fit's identifier does not depend on the
sky frame its data loaded in. A north-up fit gets the identifier it had before sky frames existed and records no
analysis tag; its output still records the frame (``PYFRAME``), so the aggregator rebuilds it north-up. A fit that
recorded a tag while the switch was on is still checked on rebuild.
"""
import json
from pathlib import Path

import pytest

import autogalaxy as ag
from autofit.aggregator.search_output import SearchOutput

from autogalaxy.aggregator.imaging.imaging import _imaging_from
from autogalaxy.analysis.analysis import dataset as analysis_dataset

from test_autogalaxy.analysis.test_north_up_typed_writers import (  # noqa: F401
    _load,
    make_external_files,
)
from test_autogalaxy.analysis.test_sky_frame_identifier import (
    NORTH_UP_TAG,
    PINNED_DEFAULT_IDENTIFIER,
    _dataset_hdus,
    _fit,
    _fit_imaging_of,
)


# The fits write their figures, which are not what is tested.
pytestmark = pytest.mark.usefixtures("one_draw_per_figure")


def test__switch_is_off_by_default():
    assert analysis_dataset.SKY_FRAME_IN_IDENTIFIER is False


def test__north_up_fit__identifier_unchanged_and_no_tag(external_files, tmp_path):
    dataset = _load(external_files, orientation="north_up")
    assert dataset.sky_frame == "north_up"
    assert ag.AnalysisImaging(dataset=dataset).identifier_tag() is None
    assert ag.AnalysisEllipse(dataset=dataset).identifier_tag() is None
    assert analysis_dataset.sky_frame_tag_from(dataset) == NORTH_UP_TAG

    search = _fit(dataset, tmp_path)

    assert search.paths.identifier == PINNED_DEFAULT_IDENTIFIER
    assert not (Path(search.paths.output_path) / "files" / "analysis_tag.json").exists()
    assert [header.get("PYFRAME") for header in _dataset_hdus(search)] == ["NORTH_UP"] * 6


def test__north_up_fit__aggregator_rebuilds_north_up(external_files, tmp_path):
    search = _fit(_load(external_files, orientation="north_up"), tmp_path)

    (rebuilt,) = _imaging_from(fit=SearchOutput(Path(search.paths.output_path)))
    assert rebuilt.sky_frame == "north_up"

    (fit,) = _fit_imaging_of(search)
    assert fit.dataset.sky_frame == "north_up"


def test__fit_that_recorded_a_tag__still_rebuilds_and_is_checked(
    external_files, tmp_path, monkeypatch
):
    with monkeypatch.context() as m:
        m.setattr(analysis_dataset, "SKY_FRAME_IN_IDENTIFIER", True)
        search = _fit(_load(external_files, orientation="north_up"), tmp_path)

    record = Path(search.paths.output_path) / "files" / "analysis_tag.json"
    assert json.loads(record.read_text()) == {"analysis_tag": NORTH_UP_TAG}

    (fit,) = _fit_imaging_of(search)
    assert fit.dataset.sky_frame == "north_up"
