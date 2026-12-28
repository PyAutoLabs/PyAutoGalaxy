"""
The visualization warm-up of a JAX fit (`Fitness._warmup_visualization`) builds the fit the figures are made from and
reads its `model_data`. It must complete for every analysis: a fit without `model_data` only logs a warning, and its
first quick update is slow.

The warm-ups run in a subprocess, deliberately. Building a JAX `Fitness` registers the classes of its model (`Galaxy`
included) as JAX pytrees, with the attributes of that model, and JAX cannot unregister them. A `Galaxy` with another
attribute then loses it, so in the pytest process a test which runs later and traces a `Galaxy` through JAX could fail.
"""

import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

import autofit as af
import autogalaxy as ag

from autofit.non_linear.fitness import Fitness

TEST_DIR = Path(__file__).resolve().parents[1]

ANALYSES = ("imaging", "interferometer", "ellipse", "joint")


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


def _check_warmup_visualization(name):
    """
    Build the JAX `Fitness` of one analysis, warm its visualization up and check what it logged. Only call this in a
    process of its own (see the module docstring).
    """
    from autogalaxy import fixtures

    analysis, model = _analysis_and_model_from(
        name,
        imaging=fixtures.make_masked_imaging_7x7(),
        interferometer=fixtures.make_interferometer_7(),
    )

    fitness = Fitness(model=model, analysis=analysis, paths=None)

    messages = []
    handler = logging.Handler()
    handler.emit = lambda record: messages.append(record.getMessage())

    logger = logging.getLogger("autofit.non_linear.fitness")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        fitness._warmup_visualization()
    finally:
        logger.removeHandler(handler)

    log = "\n".join(messages)
    assert "Visualization warm-up failed" not in log, f"{name}: {log}"
    assert "Visualization warm-up complete." in log, f"{name}: {log}"


def test__warmup_visualization__completes(tmp_path):
    """One fresh interpreter runs every analysis, so JAX is imported and warmed up once."""
    pytest.importorskip("jax")

    process = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(tmp_path), *ANALYSES],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(TEST_DIR.parent), *filter(None, sys.path)]),
            "PYAUTO_SKIP_WORKSPACE_VERSION_CHECK": "1",
            "JAX_PLATFORMS": os.environ.get("JAX_PLATFORMS", "cpu"),
            # Compiling is most of the time, and nothing here is timed.
            "JAX_DISABLE_MOST_OPTIMIZATIONS": "1",
        },
    )

    output = f"{process.stdout[-4000:]}\n{process.stderr[-4000:]}"
    assert process.returncode == 0, output
    assert [
        line.split()[-1]
        for line in process.stdout.splitlines()
        if line.startswith("WARMED UP")
    ] == list(ANALYSES), output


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


if __name__ == "__main__":
    from autonerves import conf

    # The suite's config, as `conftest.py` pushes it for the tests which run in the pytest process.
    conf.instance.push(new_path=TEST_DIR / "config", output_path=Path(sys.argv[1]))

    for analysis_name in sys.argv[2:]:
        _check_warmup_visualization(analysis_name)
        print("WARMED UP", analysis_name)
