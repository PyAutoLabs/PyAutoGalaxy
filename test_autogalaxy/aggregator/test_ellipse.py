from copy import copy
from types import SimpleNamespace

import pytest

import autofit as af
import autogalaxy as ag
from autogalaxy.aggregator.ellipse import fit_ellipse
from autogalaxy.aggregator.ellipse.ellipses import _ellipses_from
from autogalaxy.aggregator.ellipse.fit_ellipse import _fit_ellipse_from
from autogalaxy.aggregator.ellipse.multipoles import _multipoles_from


def _model_from(major_axis_list, multipole=None, grid_offset=None):
    model = af.Collection(
        ellipses=af.Collection(
            *[af.Model(ag.Ellipse, major_axis=value) for value in major_axis_list]
        )
    )
    if multipole is not None:
        model.multipoles = af.Collection(
            *[
                af.Collection(
                    af.Model(
                        ag.EllipseMultipole, m=4, multipole_comps=(multipole, 0.0)
                    )
                )
                for _ in major_axis_list
            ]
        )
    if grid_offset is not None:
        model.dataset_model = af.Model(ag.DatasetModel, grid_offset=grid_offset)
    return model


@pytest.fixture(name="graph_instance")
def make_graph_instance():
    """
    The instance of a graph of two ellipse analyses, of which only the second has multipoles and a dataset model.
    """
    graph = af.FactorGraphModel(
        *[
            af.AnalysisFactor(prior_model=model, analysis=af.Analysis())
            for model in (
                _model_from((0.5, 1.0)),
                _model_from((0.6, 1.1, 1.6), multipole=0.1, grid_offset=(0.2, 0.0)),
            )
        ],
        use_jax=False,
    )

    return graph.global_prior_model.instance_from_prior_medians()


def _major_axes_from(ellipse_list_list):
    return [
        [ellipse.major_axis for ellipse in ellipse_list]
        for ellipse_list in ellipse_list_list
    ]


@pytest.mark.parametrize("is_input", [False, True])
def test__graph__one_entry_per_dataset(
    graph_instance, masked_imaging_7x7, monkeypatch, is_input
):
    fit = SimpleNamespace(children=[None, None], instance=graph_instance)
    instance = graph_instance if is_input else None

    assert _major_axes_from(_ellipses_from(fit=fit, instance=instance)) == [
        [0.5, 1.0],
        [0.6, 1.1, 1.6],
    ]

    dataset_list = [masked_imaging_7x7, copy(masked_imaging_7x7)]
    monkeypatch.setattr(fit_ellipse, "_imaging_from", lambda fit: dataset_list)

    fit_list_list = _fit_ellipse_from(fit=fit, instance=instance)

    assert _major_axes_from(
        [[fit.ellipse for fit in fit_list] for fit_list in fit_list_list]
    ) == [[0.5, 1.0], [0.6, 1.1, 1.6]]

    for fit_list, dataset in zip(fit_list_list, dataset_list):
        assert all(fit.dataset is dataset for fit in fit_list)

    assert [fit.multipole_list for fit in fit_list_list[0]] == [None, None]
    assert [
        fit.multipole_list[0].multipole_comps for fit in fit_list_list[1]
    ] == 3 * [(0.1, 0.0)]

    assert not any(fit.has_dataset_model for fit in fit_list_list[0])
    assert [fit.dataset_model.grid_offset for fit in fit_list_list[1]] == 3 * [
        (0.2, 0.0)
    ]


def test__multipoles_from__graph__one_entry_per_dataset():
    graph = af.FactorGraphModel(
        *[
            af.AnalysisFactor(
                prior_model=_model_from((0.5, 1.0), multipole=value),
                analysis=af.Analysis(),
            )
            for value in (0.1, 0.2)
        ],
        use_jax=False,
    )
    fit = SimpleNamespace(
        children=[None, None],
        instance=graph.global_prior_model.instance_from_prior_medians(),
    )

    assert [
        [multipole_list[0].multipole_comps[0] for multipole_list in multipole_lists]
        for multipole_lists in _multipoles_from(fit=fit, instance=None)
    ] == [[0.1, 0.1], [0.2, 0.2]]


def test__multipoles_from__dataset_without_multipoles__is_none(graph_instance):
    fit = SimpleNamespace(children=[None, None], instance=graph_instance)

    without, with_multipoles = _multipoles_from(fit=fit, instance=None)

    assert without is None
    assert with_multipoles[0][0].multipole_comps[0] == 0.1


@pytest.mark.parametrize("multipole", [None, 0.1])
def test__one_dataset(masked_imaging_7x7, monkeypatch, multipole):
    instance = _model_from(
        (0.5, 1.0), multipole=multipole
    ).instance_from_prior_medians()
    fit = SimpleNamespace(children=[], instance=instance)

    monkeypatch.setattr(fit_ellipse, "_imaging_from", lambda fit: [masked_imaging_7x7])

    assert _major_axes_from(_ellipses_from(fit=fit, instance=None)) == [[0.5, 1.0]]

    (fit_list,) = _fit_ellipse_from(fit=fit)

    assert [fit.ellipse.major_axis for fit in fit_list] == [0.5, 1.0]
    assert [fit.multipole_list is None for fit in fit_list] == 2 * [multipole is None]
