import numpy as np
import pytest

import autofit as af
import autogalaxy as ag
from autofit.non_linear.fitness import Fitness
from autogalaxy.analysis.exceptions import raise_fit_exception


class _Sentinel(Exception):
    """A distinctive error standing in for a real numpy-path fit failure."""


def test__wraps_as_fit_exception_and_preserves_cause():
    sentinel = _Sentinel("non-PD inversion")

    with pytest.raises(af.exc.FitException) as exc_info:
        raise_fit_exception(sentinel)

    # The search resamples on FitException, but the true failure must remain
    # visible in the traceback via __cause__ rather than being masked.
    assert exc_info.value.__cause__ is sentinel


def test__env_flag_reraises_original_unwrapped(monkeypatch):
    monkeypatch.setenv("PYAUTO_RAISE_ANALYSIS_EXCEPTIONS", "1")
    sentinel = _Sentinel("non-PD inversion")

    with pytest.raises(_Sentinel) as exc_info:
        raise_fit_exception(sentinel)

    assert exc_info.value is sentinel


def test__env_flag_zero_still_wraps(monkeypatch):
    # Only "1" enables raise-through; "0" must keep wrapping (guards against the
    # "0"-is-a-truthy-string trap).
    monkeypatch.setenv("PYAUTO_RAISE_ANALYSIS_EXCEPTIONS", "0")

    with pytest.raises(af.exc.FitException):
        raise_fit_exception(_Sentinel())


def _analysis_from(name, imaging, interferometer, **kwargs):
    if name == "imaging":
        return ag.AnalysisImaging(dataset=imaging, **kwargs)
    if name == "imaging_joint":
        return ag.AnalysisImagingJoint(dataset_list=[imaging, imaging], **kwargs)
    if name == "interferometer":
        return ag.AnalysisInterferometer(dataset=interferometer, **kwargs)
    return ag.AnalysisEllipse(dataset=imaging, **kwargs)


ANALYSES = ["imaging", "imaging_joint", "interferometer", "ellipse"]


@pytest.mark.parametrize("name", ANALYSES)
@pytest.mark.parametrize(
    "exception", [np.linalg.LinAlgError("singular"), ag.exc.InversionException()]
)
def test__failed_fit__search_draws_another_sample(
    name, exception, masked_imaging_7x7, interferometer_7, monkeypatch
):
    analysis = _analysis_from(
        name, masked_imaging_7x7, interferometer_7, use_jax=False
    )

    def fit_from(*args, **kwargs):
        raise exception

    monkeypatch.setattr(analysis, "fit_from", fit_from)

    with pytest.raises(af.exc.FitException) as error:
        analysis.log_likelihood_function(instance=None)

    assert error.value.__cause__ is exception

    fitness = Fitness(
        model=af.Model(ag.lp.Sersic), analysis=analysis, resample_figure_of_merit=-1e99
    )

    assert fitness([0.0, 0.0, 0.1, 0.1, 1.0, 1.0, 3.0]) == -1e99


@pytest.mark.parametrize("name", ANALYSES)
def test__other_errors_still_stop_the_search(
    name, masked_imaging_7x7, interferometer_7, monkeypatch
):
    analysis = _analysis_from(
        name, masked_imaging_7x7, interferometer_7, use_jax=False
    )

    def fit_from(*args, **kwargs):
        raise TypeError("a mistake in the code")

    monkeypatch.setattr(analysis, "fit_from", fit_from)

    with pytest.raises(TypeError):
        analysis.log_likelihood_function(instance=None)


def test__two_pixelizations_with_one_grid__small_coefficient_is_resampled(
    masked_imaging_7x7,
):
    def galaxy(coefficient):
        return ag.Galaxy(
            redshift=0.5,
            pixelization=ag.Pixelization(
                mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
                regularization=ag.reg.Constant(coefficient=coefficient),
            ),
        )

    analysis = ag.AnalysisImaging(dataset=masked_imaging_7x7, use_jax=False)

    instance = af.ModelInstance({"galaxies": [galaxy(1e-15), galaxy(1e-15)]})

    with pytest.raises((np.linalg.LinAlgError, ag.exc.InversionException)):
        analysis.fit_from(instance=instance).figure_of_merit

    with pytest.raises(af.exc.FitException):
        analysis.log_likelihood_function(instance=instance)
