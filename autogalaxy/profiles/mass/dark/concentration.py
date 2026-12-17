"""
Mass-concentration relations of dark matter halos.

A relation gives the concentration of a halo from its mass and redshift. It is passed as the `c200`
of a halo set by its mass (for example :class:`~autogalaxy.profiles.mass.NFWM200`), so one class per
halo shape works with every relation::

    halo = ag.mp.NFWM200Sph(mass_at_200=1e13, c200=ag.mp.Ludlow16())

A new relation is a subclass of `ConcentrationRelation` with a `concentration_from` method.
"""

from abc import ABC, abstractmethod

import numpy as np


class ConcentrationRelation(ABC):
    """
    The base class of the mass-concentration relations.
    """

    @abstractmethod
    def concentration_from(self, mass_at_200, redshift_object, xp=np):
        """
        The concentration `c200` of a halo: the radius which encloses 200 times the critical density
        of the Universe, in units of the scale radius.

        Parameters
        ----------
        mass_at_200
            The mass inside that radius, in solar masses.
        redshift_object
            The redshift of the halo.
        xp
            The array module (`numpy` or `jax.numpy`).
        """


class Ludlow16(ConcentrationRelation):
    def __init__(self, scatter_sigma: float = 0.0):
        """
        The mass-concentration relation of Ludlow et al. (2016).

        Parameters
        ----------
        scatter_sigma
            The offset of the concentration from the relation, in units of its scatter (0.15 dex):
            the log10 concentration is shifted by `0.15 * scatter_sigma`.
        """
        self.scatter_sigma = scatter_sigma

    def concentration_from(self, mass_at_200, redshift_object, xp=np):
        from autogalaxy.profiles.mass.dark.ludlow16 import (
            PLANCK15_COSMOLOGY,
            ludlow16_concentration,
        )

        # The relation takes masses in solar masses / h.
        concentration = ludlow16_concentration(
            mass_at_200 * PLANCK15_COSMOLOGY["h"],
            redshift_object,
            xp=xp,
            **PLANCK15_COSMOLOGY,
        )

        return 10.0 ** (xp.log10(concentration) + self.scatter_sigma * 0.15)


class Duffy08(ConcentrationRelation):
    """
    The mass-concentration relation of Duffy et al. (2008), for all halos with masses and radii
    defined by 200 times the critical density.
    """

    def concentration_from(self, mass_at_200, redshift_object, xp=np):
        coefficient = 5.71 * (1.0 + redshift_object) ** (-0.47)

        # The pivot mass is 2e12 solar masses / h.
        return coefficient * (mass_at_200 / 2.952465309e12) ** (-0.084)
