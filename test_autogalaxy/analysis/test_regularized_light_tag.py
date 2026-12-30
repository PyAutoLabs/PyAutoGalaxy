"""
Fits of the models whose log evidence was corrected (``regularized_light_tag_from``) have another identifier, so that
a finished one runs again. The identifiers of all other models are as before.
"""
import json
from pathlib import Path

import numpy as np
import pytest

import autofit as af
import autogalaxy as ag
from autofit.aggregator.search_output import SearchOutput

from autogalaxy.aggregator.imaging.imaging import _imaging_from
from autogalaxy.analysis.analysis.dataset import (
    REGULARIZED_LIGHT_TAG,
    regularized_light_tag_from,
)

# The fits write their figures, which are not what is tested.
pytestmark = pytest.mark.usefixtures("one_draw_per_figure")


def _basis(regularization=None, cls=ag.lp_linear.Gaussian):
    kwargs = {} if cls is ag.lp_linear.Gaussian else {"intensity": 1.0}
    return af.Model(
        ag.lp_basis.Basis,
        profile_list=[af.Model(cls, sigma=sigma, **kwargs) for sigma in (0.5, 1.5)],
        regularization=regularization,
    )


def _regularized(**kwargs):
    return _basis(regularization=af.Model(ag.reg.Constant), **kwargs)


def _pixelization():
    return af.Model(
        ag.Pixelization,
        mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
        regularization=af.Model(ag.reg.Constant),
    )


LINEAR, STANDARD = ag.lp_linear.Sersic, ag.lp.Sersic

# The components of one galaxy each, and whether the evidence of the model was wrong.
MODELS = {
    "mge_and_linear": ([_regularized, lambda: LINEAR, _pixelization], True),
    "two_mges": ([_regularized, _basis, _pixelization], True),
    "all_regularized": ([_regularized, _pixelization], False),
    "standard_light": ([_regularized, lambda: STANDARD, _pixelization], False),
    "mge_of_standard_light": (
        [lambda: _regularized(cls=ag.lp.Gaussian), lambda: LINEAR, _pixelization],
        False,
    ),
    "no_regularized_mge": ([_basis, lambda: LINEAR, _pixelization], False),
    "no_pixelization": ([_regularized, lambda: LINEAR], False),
}


def _model(name, in_one_galaxy=False):
    components = [make() for make in MODELS[name][0]]

    if in_one_galaxy:
        kwargs = {f"part_{i}": component for i, component in enumerate(components)}
        galaxies = [af.Model(ag.Galaxy, redshift=0.5, **kwargs)]
    else:
        galaxies = [
            af.Model(ag.Galaxy, redshift=0.5, part=component)
            for component in components
        ]

    return af.Collection(galaxies=af.Collection(galaxies))


@pytest.mark.parametrize("in_one_galaxy", [False, True])
@pytest.mark.parametrize("name", MODELS)
def test__tag__only_if_the_evidence_was_wrong(name, in_one_galaxy, masked_imaging_7x7):
    model = _model(name, in_one_galaxy)
    is_tagged = MODELS[name][1]

    # Up to the correction, the evidence was that of the parameters of the pixelizations if any linear object had no
    # regularization. Without a pixelization there was an error, so there are no finished fits.
    instance = model.instance_from_prior_medians()
    analysis = ag.AnalysisImaging(dataset=masked_imaging_7x7, use_jax=False)
    inversion = analysis.fit_from(instance=instance).inversion
    was_wrong = (
        len(inversion.mapper_indices) > 0
        and not inversion.all_linear_obj_have_regularization
        and not np.array_equal(inversion.mapper_indices, inversion.regularized_indices)
    )
    assert was_wrong == is_tagged

    tag = REGULARIZED_LIGHT_TAG if is_tagged else None

    assert regularized_light_tag_from(model) == tag
    assert regularized_light_tag_from(af.Collection(instance)) == tag
    assert (
        regularized_light_tag_from(af.Collection(galaxies=instance.galaxies))
        == tag
    )


def _fit(model, dataset, path_prefix):
    search = ag.m.MockSearch(name="regularized_light")
    search.paths = af.DirectoryPaths(
        name="regularized_light", path_prefix=str(path_prefix)
    )
    search.fit(model=model, analysis=ag.AnalysisImaging(dataset=dataset, use_jax=False))
    return search


def test__fit__identifier_changes_for_this_model_only(
    masked_imaging_7x7, tmp_path, monkeypatch
):
    def identifiers():
        return {
            name: _fit(_model(name), masked_imaging_7x7, tmp_path).paths.identifier
            for name in ("mge_and_linear", "no_regularized_mge")
        }

    tagged = identifiers()

    with monkeypatch.context() as m:
        m.setattr(
            ag.AnalysisImaging, "identifier_tag_for_model", lambda self, model: None
        )
        untagged = identifiers()

    assert tagged["mge_and_linear"] != untagged["mge_and_linear"]
    assert tagged["no_regularized_mge"] == untagged["no_regularized_mge"]


def test__aggregator__rebuilds_a_tagged_fit(masked_imaging_7x7, tmp_path):
    search = _fit(_model("mge_and_linear"), masked_imaging_7x7, tmp_path)
    output_path = Path(search.paths.output_path)

    record = output_path / "files" / "analysis_tag.json"
    assert json.loads(record.read_text()) == {"analysis_tag": REGULARIZED_LIGHT_TAG}

    (dataset,) = _imaging_from(fit=SearchOutput(output_path))
    assert dataset.data.shape_slim == masked_imaging_7x7.data.shape_slim


class Top:
    """
    A class of a user which holds the galaxies.
    """

    def __init__(self, galaxies):
        self.galaxies = galaxies


@pytest.mark.parametrize("name", ["mge_and_linear", "standard_light"])
def test__tag__any_kind_of_model(name):
    tag = REGULARIZED_LIGHT_TAG if MODELS[name][1] else None
    model = _model(name)

    assert regularized_light_tag_from(model.instance_from_prior_medians()) == tag
    assert regularized_light_tag_from(af.Model(Top, galaxies=model.galaxies)) == tag


def _joint_model(*galaxies_list, **kwargs):
    return af.Collection(
        datasets=af.Collection(
            [
                af.Collection(
                    galaxies=af.Collection(
                        **{
                            name: af.Model(ag.Galaxy, redshift=0.5, part=component)
                            for name, component in components.items()
                        }
                    )
                )
                for components in galaxies_list
            ]
        ),
        **kwargs,
    )


def test__joint_fit__tag_of_the_datasets_which_are_solved_together(masked_imaging_7x7):
    source = _pixelization()
    regularized = {"lens": _regularized(), "source": source}
    linear = {"star": LINEAR, "source": source}

    def tag_of(model, band_list=None):
        analysis = ag.AnalysisImagingJoint(
            dataset_list=[masked_imaging_7x7, masked_imaging_7x7],
            band_list=band_list,
            use_jax=False,
        )
        return analysis.identifier_tag_for_model(model=model)

    both = _joint_model({**regularized, **linear}, linear)
    neither = _joint_model(regularized, regularized)
    split = _joint_model(regularized, linear)

    assert tag_of(both) == tag_of(both, ["g", "r"]) == REGULARIZED_LIGHT_TAG
    assert tag_of(neither) is None

    # The light with and that without a regularization are in different datasets.
    assert tag_of(split) == REGULARIZED_LIGHT_TAG
    assert tag_of(split, ["g", "r"]) is None

    coupled = _joint_model(
        regularized,
        linear,
        cross_regularization=ag.reg.ColourDifference(flux_scale_list=[1.0, 1.0]),
    )
    assert tag_of(coupled, ["g", "r"]) == REGULARIZED_LIGHT_TAG

    # A dataset whose model is an instance.
    split.datasets[0] = split.datasets[0].instance_from_prior_medians()
    assert tag_of(split) == REGULARIZED_LIGHT_TAG
    assert tag_of(split, ["g", "r"]) is None


@pytest.mark.parametrize("band_list", [None, ["g", "r"]])
def test__joint_fit__tag_only_if_the_evidence_was_wrong(
    band_list, masked_imaging_7x7, monkeypatch
):
    from autoarray.inversion.inversion.abstract import AbstractInversion

    source = _pixelization()
    model = _joint_model(
        {"lens": _regularized(), "source": source}, {"star": LINEAR, "source": source}
    )
    instance = model.instance_from_prior_medians()

    analysis = ag.AnalysisImagingJoint(
        dataset_list=[masked_imaging_7x7, masked_imaging_7x7],
        band_list=band_list,
        use_jax=False,
    )
    evidence = analysis.fit_from(instance=instance).figure_of_merit

    # What the evidence was computed from before the correction.
    monkeypatch.setattr(
        AbstractInversion, "regularized_indices", AbstractInversion.mapper_indices
    )
    before = analysis.fit_from(instance=instance).figure_of_merit

    is_tagged = analysis.identifier_tag_for_model(model=model) is not None
    assert is_tagged == (evidence != pytest.approx(before, rel=1.0e-8))
    assert is_tagged == (band_list is None)
