from typing import Union

from autogalaxy.profiles.mass.abstract.backend import xp_from
from autogalaxy.profiles.mass.dark import mcr_util
from autogalaxy.profiles.mass.dark.concentration import ConcentrationRelation, Ludlow16
from autogalaxy.profiles.mass.dark.gnfw import gNFW, gNFWSph
from autogalaxy.profiles.mass.dark.nfw import NFW, NFWSph


def concentration_and_xp_from(mass_at_200, c200, redshift_object, *values):
    """
    The concentration of a halo whose `c200` is a number, a mass-concentration relation or None (the
    `Ludlow16` relation without scatter), and the array module to compute the halo with.

    Parameters
    ----------
    mass_at_200
        The mass of the halo, in solar masses.
    c200
        The concentration or the relation which gives it.
    redshift_object
        The redshift of the halo.
    values
        The other parameters of the halo, any of which can be the one that JAX traces.
    """
    if c200 is None:
        c200 = Ludlow16()

    if not isinstance(c200, ConcentrationRelation):
        return c200, xp_from(mass_at_200, c200, redshift_object, *values)

    xp = xp_from(mass_at_200, redshift_object, *vars(c200).values(), *values)

    return (
        c200.concentration_from(
            mass_at_200=mass_at_200, redshift_object=redshift_object, xp=xp
        ),
        xp,
    )


def _nfw_native_from(
    mass_at_200: float = 1e13,
    c200: Union[float, ConcentrationRelation, None] = None,
    redshift_object: float = 0.5,
    redshift_source: float = 1.0,
):
    """
    The NFW `kappa_s` and `scale_radius` of a halo of mass `mass_at_200` and concentration `c200`.

    Parameters
    ----------
    mass_at_200
        The mass of the halo inside r200, the radius within which its mean density is 200 times the
        critical density of the Universe at its redshift, in solar masses.
    c200
        The concentration, r200 divided by the scale radius: a number, or a mass-concentration
        relation such as `Ludlow16` or `Duffy08`. The default is `Ludlow16` without scatter.
    redshift_object
        The redshift of the halo, used to convert its physical mass and radii to arc-seconds.
    redshift_source
        The redshift of the source, used to compute the critical surface density.
    """
    concentration, xp = concentration_and_xp_from(
        mass_at_200, c200, redshift_object, redshift_source
    )

    kappa_s, scale_radius, _ = mcr_util.kappa_s_and_scale_radius_for_concentration(
        mass_at_200=mass_at_200,
        concentration=concentration,
        lensing_units=mcr_util.lensing_units_from(
            redshift_object=redshift_object, redshift_source=redshift_source, xp=xp
        ),
        xp=xp,
    )

    return {"kappa_s": kappa_s, "scale_radius": scale_radius}


def _gnfw_native_from(
    mass_at_200: float = 1e13,
    c200: Union[float, ConcentrationRelation, None] = None,
    inner_slope: float = 1.0,
    redshift_object: float = 0.5,
    redshift_source: float = 1.0,
):
    """
    The gNFW `kappa_s`, `inner_slope` and `scale_radius` of a halo of mass `mass_at_200` and
    concentration `c200`.

    Parameters
    ----------
    mass_at_200
        The mass of the halo inside r200, the radius within which its mean density is 200 times the
        critical density of the Universe at its redshift, in solar masses.
    c200
        The concentration, r200 divided by the scale radius: a number, or a mass-concentration
        relation such as `Ludlow16` or `Duffy08`. The default is `Ludlow16` without scatter.
    inner_slope
        The inner logarithmic density slope gamma of the gNFW profile (gamma < 3).
    redshift_object
        The redshift of the halo, used to convert its physical mass and radii to arc-seconds.
    redshift_source
        The redshift of the source, used to compute the critical surface density.
    """
    concentration, xp = concentration_and_xp_from(
        mass_at_200, c200, redshift_object, redshift_source, inner_slope
    )

    kappa_s, scale_radius, _ = mcr_util.kappa_s_and_scale_radius_for_concentration(
        mass_at_200=mass_at_200,
        concentration=concentration,
        lensing_units=mcr_util.lensing_units_from(
            redshift_object=redshift_object, redshift_source=redshift_source, xp=xp
        ),
        inner_slope=inner_slope,
        xp=xp,
    )

    return {
        "kappa_s": kappa_s,
        "inner_slope": inner_slope,
        "scale_radius": scale_radius,
    }


class NFWM200(NFW, native_from=_nfw_native_from):
    """
    The elliptical NFW profile set by its mass M200 and its concentration.

    The concentration `c200` is a number, or a mass-concentration relation which gives it from the
    mass and the redshift::

        ag.mp.NFWM200(mass_at_200=1e13, c200=5.0)
        ag.mp.NFWM200(mass_at_200=1e13, c200=ag.mp.Ludlow16(scatter_sigma=1.0))

    In a model, give `c200` a prior, or make the relation a model to fit its scatter::

        halo = af.Model(ag.mp.NFWM200)
        halo.c200 = af.UniformPrior(lower_limit=2.0, upper_limit=20.0)
        halo.c200 = af.Model(ag.mp.Ludlow16)
    """


class NFWM200Sph(NFWSph, native_from=_nfw_native_from):
    """
    The spherical NFW profile set by its mass M200 and its concentration, which is a number or a
    mass-concentration relation (see :class:`NFWM200`).
    """


class gNFWM200(gNFW, native_from=_gnfw_native_from):
    """
    The elliptical gNFW profile set by its mass M200, its concentration and its inner slope.

    The concentration `c200` is a number or a mass-concentration relation (see :class:`NFWM200`).
    It is r200 divided by the scale radius for every `inner_slope`. The relations were measured for
    NFW halos, whose density has a logarithmic slope of -2 at the scale radius. A gNFW reaches that
    slope at `2 - inner_slope` scale radii, so its `c200` is not r200 divided by that radius.

    The mass inside r200 is `mass_at_200` for every `inner_slope`.

    Strong lensing measures the mass near the Einstein radius, far inside r200. A fit which samples
    `mass_at_200` beside a stellar mass, both with log-uniform priors, therefore has a strong prior on
    the dark matter fraction and on `inner_slope`. To measure either, fit a
    :class:`MassSheetFrame` and convert the result (see its `physical_profile_list`).
    """


class gNFWM200Sph(gNFWSph, native_from=_gnfw_native_from):
    """
    The spherical gNFW profile set by its mass M200, its concentration and its inner slope. See
    :class:`gNFWM200` for the definition of the concentration and for the choice of priors.
    """
