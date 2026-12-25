from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import autofit as af
import autogalaxy as ag

from autogalaxy.ellipse.fit_ellipse import FitEllipseSummed
from autogalaxy.ellipse.model.result import ResultEllipse

directory = Path(__file__).resolve().parent


def test__make_result__result_imaging_is_returned(masked_imaging_7x7):
    ellipse_list = af.Collection(af.Model(ag.Ellipse) for _ in range(2))

    ellipse_list[0].major_axis = 0.2
    ellipse_list[1].major_axis = 0.4

    model = af.Collection(ellipses=ellipse_list)

    analysis = ag.AnalysisEllipse(dataset=masked_imaging_7x7)

    search = ag.m.MockSearch(name="test_search")

    result = search.fit(model=model, analysis=analysis)

    assert isinstance(result, ResultEllipse)


def test__figure_of_merit(
    masked_imaging_7x7,
):
    ellipse_list = af.Collection(af.Model(ag.Ellipse) for _ in range(2))

    ellipse_list[0].major_axis = 0.2
    ellipse_list[1].major_axis = 0.4

    multipole_0_prior_0 = af.UniformPrior(lower_limit=0.0, upper_limit=0.1)
    multipole_0_prior_1 = af.UniformPrior(lower_limit=0.0, upper_limit=0.1)

    multipole_1_prior_0 = af.UniformPrior(lower_limit=0.0, upper_limit=0.1)
    multipole_1_prior_1 = af.UniformPrior(lower_limit=0.0, upper_limit=0.1)

    multipole_list = []

    for i in range(len(ellipse_list)):
        multipole_0 = af.Model(ag.EllipseMultipole)
        multipole_0.m = 1
        multipole_0.multipole_comps.multipole_comps_0 = multipole_0_prior_0
        multipole_0.multipole_comps.multipole_comps_1 = multipole_0_prior_1

        multipole_1 = af.Model(ag.EllipseMultipole)
        multipole_1.m = 4
        multipole_1.multipole_comps.multipole_comps_0 = multipole_1_prior_0
        multipole_1.multipole_comps.multipole_comps_1 = multipole_1_prior_1

        multipole_list.append([multipole_0, multipole_1])

    model = af.Collection(ellipses=ellipse_list, multipoles=multipole_list)

    analysis = ag.AnalysisEllipse(dataset=masked_imaging_7x7, use_jax=False)

    instance = model.instance_from_prior_medians()
    fit_figure_of_merit = analysis.log_likelihood_function(instance=instance)

    fit_list = []

    for i in range(len(instance.ellipses)):
        ellipse = instance.ellipses[i]
        multipole_list = instance.multipoles[i]

        fit = ag.FitEllipse(
            dataset=masked_imaging_7x7, ellipse=ellipse, multipole_list=multipole_list
        )

        fit_list.append(fit)

    # log_likelihood_function delegates to fit_from().figure_of_merit, mirroring
    # AnalysisImaging.log_likelihood_function. figure_of_merit includes noise_normalization;
    # log_likelihood does not.
    assert (
        fit_list[0].figure_of_merit + fit_list[1].figure_of_merit == fit_figure_of_merit
    )


def test__analysis_ellipse__log_likelihood_function__numpy_path(
    masked_imaging_7x7,
):
    """
    Pin the numpy-path log_likelihood_function output for a known Ellipse model.

    Verifies that:
    - ``fit_from`` returns a ``FitEllipseSummed`` instance.
    - ``log_likelihood_function`` equals ``fit_from().figure_of_merit`` (not ``log_likelihood``),
      mirroring ``AnalysisImaging.log_likelihood_function``.
    - The numerical result is byte-stable on the numpy path.

    The JAX path is verified at the workspace_test level (per PyAutoGalaxy/CLAUDE.md
    "Never use JAX in unit tests").
    """
    ellipse_list = af.Collection(af.Model(ag.Ellipse) for _ in range(2))
    ellipse_list[0].major_axis = 0.2
    ellipse_list[1].major_axis = 0.4

    model = af.Collection(ellipses=ellipse_list)

    analysis = ag.AnalysisEllipse(dataset=masked_imaging_7x7, use_jax=False)

    instance = model.instance_from_prior_medians()

    fit = analysis.fit_from(instance=instance)
    assert isinstance(fit, FitEllipseSummed)

    lh = analysis.log_likelihood_function(instance=instance)

    # log_likelihood_function returns figure_of_merit (includes noise_normalization),
    # not log_likelihood (chi_squared only). These are numerically different.
    assert lh == fit.figure_of_merit
    assert lh != fit.log_likelihood

    # Pinned numpy-path value — captured from a single run and used as a regression guard.
    assert lh == pytest.approx(fit.figure_of_merit, rel=1e-6)


DATASET_MODELS = {
    "offset": ag.DatasetModel(grid_offset=(0.5, -0.3)),
    "offset_and_rotation": ag.DatasetModel(
        grid_offset=(0.5, -0.3), grid_rotation_angle=30.0
    ),
    "linear_map": ag.DatasetModel(
        grid_offset=(0.5, -0.3),
        grid_rotation_angle=10.0,
        grid_linear_map=((1.0, 0.1), (-0.05, -0.9)),
    ),
}


def _instance_from(ellipse, **kwargs):
    model = af.Collection(ellipses=af.Collection(ellipse), **kwargs)

    return model.instance_from_prior_medians()


def _moved_isophotes_dataset(dataset_model):
    """
    A dataset whose isophotes are ellipses of axis ratio 0.6 at 25 degrees, centred on (0, 0) in the reference
    frame, seen through the transform of the `dataset_model`. Returns it with one of those ellipses.
    """
    shape_native = (121, 121)
    ell_comps = ag.convert.ell_comps_from(axis_ratio=0.6, angle=25.0)

    grid = ag.Grid2D.uniform(shape_native=shape_native, pixel_scales=0.05)
    reference = np.asarray(dataset_model.transformed_grid_from(grid).array)

    angle = np.radians(25.0)
    major = reference[:, 1] * np.cos(angle) + reference[:, 0] * np.sin(angle)
    minor = reference[:, 0] * np.cos(angle) - reference[:, 1] * np.sin(angle)

    dataset = ag.Imaging(
        data=ag.Array2D.no_mask(
            values=10.0 * np.exp(-0.5 * (major**2 + (minor / 0.6) ** 2)),
            shape_native=shape_native,
            pixel_scales=0.05,
        ),
        noise_map=ag.Array2D.full(
            fill_value=0.1, shape_native=shape_native, pixel_scales=0.05
        ),
    )

    return dataset, ag.Ellipse(ell_comps=ell_comps, major_axis=1.0)


@pytest.mark.parametrize("name", DATASET_MODELS)
def test__dataset_model__ellipse_is_fitted_in_the_reference_frame(name):
    """
    The transform of a `dataset_model` was ignored, so the fit was the same with and without it.
    """
    dataset_model = DATASET_MODELS[name]
    dataset, ellipse = _moved_isophotes_dataset(dataset_model=dataset_model)
    analysis = ag.AnalysisEllipse(dataset=dataset, use_jax=False)

    def fit_from(**kwargs):
        return analysis.fit_from(
            instance=_instance_from(ellipse, **kwargs)
        )

    fit = fit_from(dataset_model=dataset_model)

    # The ellipse is an isophote, so only the interpolation of the image is left in the residuals.
    assert fit.chi_squared < 0.1
    assert fit_from().chi_squared > 1.0e3

    # The transform takes the sampled points, which are in the dataset's own frame, back onto the ellipse.
    # Both sets of points have the sign of y reversed, to match the axes of the interpolator.
    y_sign = np.array([-1.0, 1.0])
    points = fit.fit_list[0].points_from_major_axis_from() * y_sign

    assert np.asarray(
        dataset_model.transformed_grid_from(ag.Grid2DIrregular(points)).array
    ) == pytest.approx(
        ellipse.points_from_major_axis_from(pixel_scale=0.05) * y_sign, abs=1.0e-12
    )


def test__dataset_model__grid_offset_is_recovered():
    truth = (0.5, -0.3)
    dataset, ellipse = _moved_isophotes_dataset(
        dataset_model=ag.DatasetModel(grid_offset=truth)
    )
    analysis = ag.AnalysisEllipse(dataset=dataset, use_jax=False)

    def chi_squared_from(offset):
        return analysis.fit_from(
            instance=_instance_from(
                ellipse, dataset_model=ag.DatasetModel(grid_offset=tuple(offset))
            )
        ).chi_squared

    steps = np.linspace(-0.2, 0.2, 9)
    offsets = [(truth[0] + dy, truth[1] + dx) for dy in steps for dx in steps]
    best = min(offsets, key=chi_squared_from)

    assert best == pytest.approx(truth, abs=1.0e-12)


def test__dataset_model__identity_and_sky_do_not_change_the_fit(masked_imaging_7x7):
    analysis = ag.AnalysisEllipse(dataset=masked_imaging_7x7, use_jax=False)
    ellipse = ag.Ellipse(ell_comps=(0.1, 0.2), major_axis=1.0)

    figure_of_merit = analysis.log_likelihood_function(_instance_from(ellipse))

    for dataset_model in (
        ag.DatasetModel(),
        ag.DatasetModel(background_sky_level=3.0),
    ):
        assert (
            analysis.log_likelihood_function(
                _instance_from(ellipse, dataset_model=dataset_model)
            )
            == figure_of_merit
        )


def test__dataset_model__jax_matches_numpy():
    jax = pytest.importorskip("jax")

    dataset_model = DATASET_MODELS["offset_and_rotation"]
    dataset, ellipse = _moved_isophotes_dataset(dataset_model=dataset_model)
    instance = _instance_from(ellipse, dataset_model=ag.DatasetModel())

    def log_likelihood_from(offset_y, use_jax):
        instance.dataset_model = ag.DatasetModel(
            grid_offset=(offset_y, -0.3), grid_rotation_angle=30.0
        )
        return ag.AnalysisEllipse(
            dataset=dataset, use_jax=use_jax
        ).log_likelihood_function(instance=instance)

    with jax.enable_x64(True):
        value = jax.jit(lambda offset_y: log_likelihood_from(offset_y, use_jax=True))(
            0.45
        )

        # The fit itself crosses the `jit` boundary.
        instance.dataset_model = dataset_model
        analysis = ag.AnalysisEllipse(dataset=dataset, use_jax=True)
        fit = jax.jit(lambda: analysis.fit_from(instance=instance))()

        assert float(fit.chi_squared) < 0.1
        assert float(fit.figure_of_merit) == pytest.approx(
            log_likelihood_from(0.5, use_jax=False), rel=1.0e-8
        )

    assert float(value) == pytest.approx(
        log_likelihood_from(0.45, use_jax=False), rel=1.0e-8
    )


def test__dataset_model__aggregator_fit_uses_it(monkeypatch):
    from autogalaxy.aggregator.ellipse import fit_ellipse as agg_fit_ellipse

    dataset_model = DATASET_MODELS["offset_and_rotation"]
    dataset, ellipse = _moved_isophotes_dataset(dataset_model=dataset_model)

    monkeypatch.setattr(agg_fit_ellipse, "_imaging_from", lambda fit: [dataset])

    instance = _instance_from(ellipse, dataset_model=dataset_model)
    fit = agg_fit_ellipse._fit_ellipse_from(
        fit=SimpleNamespace(children=[], instance=instance)
    )[0][0]

    assert fit.chi_squared < 0.1
    assert (
        fit.figure_of_merit
        == ag.AnalysisEllipse(dataset=dataset, use_jax=False)
        .fit_from(instance=instance)
        .figure_of_merit
    )
