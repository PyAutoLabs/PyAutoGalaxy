"""
Aggregator interface for loading ``EllipseMultipole`` objects from ellipse model-fit results.

``EllipseMultipole`` objects represent higher-order harmonic perturbations (e.g. m=3, m=4
boxy/disky distortions) on top of the base ellipse isophotes.  This module reconstructs
the nested list of multipole objects from a stored ``PyAutoFit`` ``Fit`` entry so that
multipole-enhanced isophote fits can be inspected offline.

Two public objects are provided:

- ``_multipoles_from`` — a free function that accepts a single ``PyAutoFit`` ``Fit``
  entry and returns the nested list of ``EllipseMultipole`` objects for the requested
  model instance.
- ``MultipolesAgg`` — a ``PyAutoFit`` ``AggBase`` subclass wrapping an ``Aggregator``
  that exposes a generator of multipole lists, one per stored model-fit.
"""
from __future__ import annotations
from typing import TYPE_CHECKING, Optional, List

if TYPE_CHECKING:
    from autogalaxy.ellipse.ellipse.ellipse_multipole import EllipseMultipole

import autofit as af

from autogalaxy.aggregator import agg_util


def _multipoles_from(
    fit: af.Fit, instance: af.ModelInstance
) -> List[List[List[EllipseMultipole]]]:
    """
    Returns a list of `EllipseMultipole` objects from a `PyAutoFit` loaded directory `Fit` or sqlite database `Fit` object.

    The results of a model-fit can be loaded from hard-disk or stored in a sqlite database, including the following
    attributes of the fit:

    - The model and its best fit parameters (e.g. `model.json`).

    Each individual attribute can be loaded from the database via the `fit.value()` method.

    This method combines all of these attributes and returns a list of `EllipseMultipole` object for a given non-linear search
    sample (e.g. the maximum likelihood model).

    If multiple datasets were fitted simultaneously via a `FactorGraphModel`, the list has one entry per dataset, with
    the multipoles of the model of that dataset, or `None` if it has no multipoles.

    Parameters
    ----------
    fit
        A `PyAutoFit` `Fit` object which contains the results of a model-fit as an entry which has been loaded from
        an output directory or from an sqlite database..
    instance
        A manual instance that overwrites the max log likelihood instance in fit (e.g. for drawing the instance
        randomly from the PDF).
    """

    return [
        getattr(instance, "multipoles", None)
        for instance in agg_util.instance_list_from(fit=fit, instance=instance)
    ]


class MultipolesAgg(af.AggBase):
    """
    Interfaces with an `PyAutoFit` aggregator object to create instances of `EllipseMultipole` objects from the results
    of a model-fit.

    The results of a model-fit can be loaded from hard-disk or stored in a sqlite database, including the following
    attributes of the fit:

    - The model and its best fit parameters (e.g. `model.json`).

    The `aggregator` contains the path to each of these files, and they can be loaded individually. This class
    can load them all at once and create lists of `EllipseMultipole` objects via the `_multipoles_from` method.

    This class's methods returns generators which create the instances of the `EllipseMultipole` objects. This ensures
    that large sets of results can be efficiently loaded from the hard-disk and do not require storing all
    `EllipseMultipole` instances in the memory at once.

    For example, if the `aggregator` contains 3 model-fits, this class can be used to create a generator which
    creates instances of the corresponding 3 `EllipseMultipole` objects.

    If multiple datasets were fitted simultaneously via a `FactorGraphModel`, the list has one entry per dataset, with
    the multipoles of the model of that dataset, or `None` if it has no multipoles.

    This can be done manually, but this object provides a more concise API.

    Parameters
    ----------
    aggregator
        A `PyAutoFit` aggregator object which can load the results of model-fits.
    """

    def object_via_gen_from(
        self, fit, instance: Optional[af.ModelInstance] = None
    ) -> List[List[List[EllipseMultipole]]]:
        """
        Returns a generator of `EllipseMultipole` objects from an input aggregator.

        See `__init__` for a description of how the `EllipseMultipole` objects are created by this method.

        Parameters
        ----------
        fit
            A `PyAutoFit` `Fit` object which contains the results of a model-fit as an entry which has been loaded from
        an output directory or from an sqlite database..
        instance
            A manual instance that overwrites the max log likelihood instance in fit (e.g. for drawing the instance
            randomly from the PDF).
        """
        return _multipoles_from(fit=fit, instance=instance)
