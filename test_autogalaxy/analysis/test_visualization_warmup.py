"""
The visualization warm-up of a JAX fit (`Fitness._warmup_visualization`) builds the fit the figures are made from and
reads its `model_data`. It must complete for every analysis: a fit without `model_data` only logs a warning, and its
first quick update is slow.
"""

import logging

import pytest

import autofit as af
import autogalaxy as ag

from autofit.non_linear.fitness import Fitness


def _galaxies_model():
    return af.Collection(
        galaxies=af.Collection(
            galaxy=af.Model(ag.Galaxy, redshift=0.5, bulge=ag.lp.Sersic)
        )
    )


def _ellipse_model():
    return af.Collection(
        ellipses=af.Collection(
            *[af.Model(ag.Ellipse, major_axis=major_axis) for major_axis in (0.5, 1.0)]
        ),
        multipoles=af.Collection(
            *[af.Collection(af.Model(ag.EllipseMultipole, m=4)) for _ in range(2)]
        ),
    )


def _analysis_and_model_from(name, imaging, interferometer):
    if name == "imaging":
        return ag.AnalysisImaging(dataset=imaging, use_jax=True), _galaxies_model()
    if name == "interferometer":
        return (
            ag.AnalysisInterferometer(dataset=interferometer, use_jax=True),
            _galaxies_model(),
        )
    if name == "ellipse":
        return ag.AnalysisEllipse(dataset=imaging, use_jax=True), _ellipse_model()

    return (
        ag.AnalysisImagingJoint(dataset_list=[imaging, imaging], use_jax=True),
        af.Collection(datasets=af.Collection(_galaxies_model(), _galaxies_model())),
    )


@pytest.mark.parametrize("name", ["imaging", "interferometer", "ellipse", "joint"])
def test__warmup_visualization__completes(
    name, masked_imaging_7x7, interferometer_7, caplog
):
    pytest.importorskip("jax")

    analysis, model = _analysis_and_model_from(
        name, imaging=masked_imaging_7x7, interferometer=interferometer_7
    )

    fitness = Fitness(model=model, analysis=analysis, paths=None)

    with caplog.at_level(logging.INFO, logger="autofit.non_linear.fitness"):
        fitness._warmup_visualization()

    assert "Visualization warm-up failed" not in caplog.text
    assert "Visualization warm-up complete." in caplog.text


def test__fit_ellipse_summed__model_data__one_entry_per_ellipse(masked_imaging_7x7):
    analysis = ag.AnalysisEllipse(dataset=masked_imaging_7x7, use_jax=False)
    instance = _ellipse_model().instance_from_prior_medians()

    fit = analysis.fit_for_visualization(instance=instance)

    assert fit.log_likelihood == analysis.fit_from(instance=instance).log_likelihood
    assert [model_data.shape for model_data in fit.model_data] == [
        single_fit.model_data.shape for single_fit in fit.fit_list
    ]
    assert len(fit.model_data) == 2


def test__fit_imaging_joint__model_data__one_entry_per_dataset(masked_imaging_7x7):
    analysis, model = _analysis_and_model_from(
        "joint", imaging=masked_imaging_7x7, interferometer=None
    )
    analysis = ag.AnalysisImagingJoint(
        dataset_list=analysis.dataset_list, use_jax=False
    )

    fit = analysis.fit_from(instance=model.instance_from_prior_medians())

    assert len(fit.model_data) == 2

    for model_data, single_fit in zip(fit.model_data, fit.fit_list):
        assert model_data.array == pytest.approx(single_fit.model_data.array)
