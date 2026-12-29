from types import SimpleNamespace

import pytest

import autofit as af
import autogalaxy as ag
from autofit import graphical
from autogalaxy.aggregator import agg_util


def _graph_instance_from(factors_from, redshifts=(0.1, 0.2, 0.3)):
    """
    The instance of a graph of one analysis per redshift and the factors which `factors_from` makes of the list of
    analysis factors and the list of their free priors.
    """
    priors = []
    analysis_factors = []

    for redshift in redshifts:
        bulge = af.Model(ag.lp.ExponentialSph)
        bulge.intensity = af.GaussianPrior(mean=1.0, sigma=0.5)
        priors.append(bulge.intensity)

        analysis_factors.append(
            af.AnalysisFactor(
                prior_model=af.Collection(
                    galaxies=af.Collection(
                        galaxy=af.Model(ag.Galaxy, redshift=redshift, bulge=bulge)
                    )
                ),
                analysis=af.Analysis(),
            )
        )

    graph = af.FactorGraphModel(*factors_from(analysis_factors, priors), use_jax=False)

    return graph.global_prior_model.instance_from_prior_medians()


def _hierarchical_factor_from(priors):
    factor = af.HierarchicalFactor(
        af.GaussianPrior,
        mean=af.UniformPrior(lower_limit=0.0, upper_limit=2.0),
        sigma=af.UniformPrior(lower_limit=0.1, upper_limit=2.0),
    )
    for prior in priors:
        factor.add_drawn_variable(prior)
    return factor


@pytest.mark.parametrize(
    "factors_from",
    [
        lambda factors, priors: factors,
        lambda factors, priors: [*factors, _hierarchical_factor_from(priors)],
        lambda factors, priors: [_hierarchical_factor_from(priors), *factors],
        lambda factors, priors: [
            factors[0],
            _hierarchical_factor_from(priors),
            *factors[1:],
            _hierarchical_factor_from(priors),
        ],
        lambda factors, priors: [
            *factors,
            graphical.LinearGaussianFactor(priors[0], priors[1], sigma=0.1),
        ],
    ],
    ids=["no_other", "hierarchical_last", "first", "two", "closed_form"],
)
@pytest.mark.parametrize("is_input", [False, True])
def test__instance_list_from__graph__one_instance_per_analysis(factors_from, is_input):
    instance = _graph_instance_from(factors_from)

    # As for a real fit, only the analyses are its children.
    fit = SimpleNamespace(children=[None] * 3, instance=instance)

    instance_list = agg_util.instance_list_from(
        fit=fit, instance=instance if is_input else None
    )

    assert [entry.galaxies.galaxy.redshift for entry in instance_list] == [
        0.1,
        0.2,
        0.3,
    ]


def test__instance_list_from__one_analysis():
    instance = af.ModelInstance({"galaxies": [ag.Galaxy(redshift=0.5)]})
    fit = SimpleNamespace(children=[], instance=instance)

    assert agg_util.instance_list_from(fit=fit) == [instance]
    assert agg_util.instance_list_from(fit=fit, instance=instance) == [instance]
