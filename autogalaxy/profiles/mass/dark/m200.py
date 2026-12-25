import inspect
from typing import Tuple, Union

from autogalaxy.cosmology.model import LensingCosmology
from autogalaxy.profiles.mass.abstract.backend import xp_from
from autogalaxy.profiles.mass.dark import mcr_util
from autogalaxy.profiles.mass.dark.cnfw import cNFW, cNFWSph
from autogalaxy.profiles.mass.dark.concentration import ConcentrationRelation, Ludlow16
from autogalaxy.profiles.mass.dark.gnfw import gNFW, gNFWSph
from autogalaxy.profiles.mass.dark.kaplinghat import KaplinghatCoredNFWSph
from autogalaxy.profiles.mass.dark.kaplinghat_mcr import sidm_native_from
from autogalaxy.profiles.mass.dark.nfw import NFW, NFWSph
from autogalaxy.profiles.mass.dark.nfw_truncated import NFWTruncatedSph
from autogalaxy.profiles.mass.dark.yang24 import YangSIDMSph
from autogalaxy.profiles.mass.dark.yang24_mcr import sidm_native_and_diagnostics_from


def concentration_and_xp_from(
    mass_at_200, c200, redshift_object, *values, cosmology=None
):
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
    cosmology
        The cosmology of the relation.
    """
    if c200 is None:
        c200 = Ludlow16()

    if not isinstance(c200, ConcentrationRelation):
        return c200, xp_from(mass_at_200, c200, redshift_object, *values, cosmology)

    xp = xp_from(mass_at_200, redshift_object, *vars(c200).values(), *values, cosmology)

    # A relation defined outside PyAutoGalaxy may not depend on the cosmology.
    if "cosmology" in inspect.signature(c200.concentration_from).parameters:
        kwargs = {"cosmology": cosmology}
    else:
        kwargs = {}

    return (
        c200.concentration_from(
            mass_at_200=mass_at_200, redshift_object=redshift_object, xp=xp, **kwargs
        ),
        xp,
    )


def _nfw_native_from(
    mass_at_200: float = 1e13,
    c200: Union[float, ConcentrationRelation, None] = None,
    redshift_object: float = 0.5,
    redshift_source: float = 1.0,
    cosmology: LensingCosmology = None,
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
    cosmology
        The cosmology used to convert the halo's physical units to lensing units. If it is not input, that of the
        `Tracer` the profile is in is used (see `profiles.mass.abstract.cosmology`).
    """
    concentration, xp = concentration_and_xp_from(
        mass_at_200,
        c200,
        redshift_object,
        redshift_source,
        cosmology=cosmology,
    )

    kappa_s, scale_radius, _ = mcr_util.kappa_s_and_scale_radius_for_concentration(
        mass_at_200=mass_at_200,
        concentration=concentration,
        lensing_units=mcr_util.lensing_units_from(
            redshift_object=redshift_object,
            redshift_source=redshift_source,
            cosmology=cosmology,
            xp=xp,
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
    cosmology: LensingCosmology = None,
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
    cosmology
        The cosmology used to convert the halo's physical units to lensing units. If it is not input, that of the
        `Tracer` the profile is in is used (see `profiles.mass.abstract.cosmology`).
    """
    concentration, xp = concentration_and_xp_from(
        mass_at_200,
        c200,
        redshift_object,
        redshift_source,
        inner_slope,
        cosmology=cosmology,
    )

    kappa_s, scale_radius, _ = mcr_util.kappa_s_and_scale_radius_for_concentration(
        mass_at_200=mass_at_200,
        concentration=concentration,
        lensing_units=mcr_util.lensing_units_from(
            redshift_object=redshift_object,
            redshift_source=redshift_source,
            cosmology=cosmology,
            xp=xp,
        ),
        inner_slope=inner_slope,
        xp=xp,
    )

    return {
        "kappa_s": kappa_s,
        "inner_slope": inner_slope,
        "scale_radius": scale_radius,
    }


def _cnfw_native_from(
    mass_at_200: float = 1e13,
    c200: Union[float, ConcentrationRelation, None] = None,
    f_c: float = 0.01,
    redshift_object: float = 0.5,
    redshift_source: float = 1.0,
    cosmology: LensingCosmology = None,
):
    """
    The cored NFW `kappa_s`, `scale_radius` and `core_radius` of a halo of mass `mass_at_200` and
    concentration `c200`.

    Parameters
    ----------
    mass_at_200
        The mass of the halo inside r200, the radius within which its mean density is 200 times the
        critical density of the Universe at its redshift, in solar masses.
    c200
        The concentration, r200 divided by the scale radius: a number, or a mass-concentration
        relation such as `Ludlow16` or `Duffy08`. The default is `Ludlow16` without scatter.
    f_c
        The core radius as a fraction of the scale radius.
    redshift_object
        The redshift of the halo, used to convert its physical mass and radii to arc-seconds.
    redshift_source
        The redshift of the source, used to compute the critical surface density.
    cosmology
        The cosmology used to convert the halo's physical units to lensing units. If it is not input, that of the
        `Tracer` the profile is in is used (see `profiles.mass.abstract.cosmology`).
    """
    concentration, xp = concentration_and_xp_from(
        mass_at_200,
        c200,
        redshift_object,
        redshift_source,
        f_c,
        cosmology=cosmology,
    )

    kappa_s, scale_radius, _ = mcr_util.kappa_s_and_scale_radius_for_concentration(
        mass_at_200=mass_at_200,
        concentration=concentration,
        lensing_units=mcr_util.lensing_units_from(
            redshift_object=redshift_object,
            redshift_source=redshift_source,
            cosmology=cosmology,
            xp=xp,
        ),
        f_c=f_c,
        xp=xp,
    )

    return {
        "kappa_s": kappa_s,
        "scale_radius": scale_radius,
        "core_radius": f_c * scale_radius,
    }


def _nfw_truncated_native_from(
    mass_at_200: float = 1e9,
    c200: Union[float, ConcentrationRelation, None] = None,
    truncation_factor: float = 2.0,
    redshift_object: float = 0.5,
    redshift_source: float = 1.0,
    cosmology: LensingCosmology = None,
):
    """
    The truncated NFW `kappa_s`, `scale_radius` and `truncation_radius` of a halo which had the mass
    `mass_at_200` and concentration `c200` before its truncation.

    Parameters
    ----------
    mass_at_200
        The mass inside r200 of the NFW halo before its truncation, in solar masses, where r200 is the
        radius within which the mean density is 200 times the critical density of the Universe.
    c200
        The concentration, r200 divided by the scale radius: a number, or a mass-concentration
        relation such as `Ludlow16` or `Duffy08`. The default is `Ludlow16` without scatter.
    truncation_factor
        The truncation radius, in units of r200.
    redshift_object
        The redshift of the halo, used to convert its physical mass and radii to arc-seconds.
    redshift_source
        The redshift of the source, used to compute the critical surface density.
    cosmology
        The cosmology used to convert the halo's physical units to lensing units. If it is not input, that of the
        `Tracer` the profile is in is used (see `profiles.mass.abstract.cosmology`).
    """
    concentration, xp = concentration_and_xp_from(
        mass_at_200,
        c200,
        redshift_object,
        redshift_source,
        truncation_factor,
        cosmology=cosmology,
    )
    lensing_units = mcr_util.lensing_units_from(
        redshift_object=redshift_object,
        redshift_source=redshift_source,
        cosmology=cosmology,
        xp=xp,
    )

    kappa_s, scale_radius, radius_at_200 = (
        mcr_util.kappa_s_and_scale_radius_for_concentration(
            mass_at_200=mass_at_200,
            concentration=concentration,
            lensing_units=lensing_units,
            xp=xp,
        )
    )
    _, _, kpc_per_arcsec = lensing_units

    return {
        "kappa_s": kappa_s,
        "scale_radius": scale_radius,
        "truncation_radius": truncation_factor * (radius_at_200 / kpc_per_arcsec),
    }


def _kaplinghat_native_from(
    mass_at_200: float = 1e9,
    c200: Union[float, ConcentrationRelation, None] = None,
    sigma_over_m: float = 1.0,
    t_age: float = 10.0,
    redshift_object: float = 0.5,
    redshift_source: float = 1.0,
    cosmology: LensingCosmology = None,
):
    """
    The parameters of a `KaplinghatCoredNFWSph` halo of mass `mass_at_200` and concentration `c200`.

    Parameters
    ----------
    mass_at_200
        The mass of the halo inside r200, the radius within which its mean density is 200 times the
        critical density of the Universe at its redshift, in solar masses.
    c200
        The concentration, r200 divided by the scale radius: a number, or a mass-concentration
        relation such as `Ludlow16` or `Duffy08`. The default is `Ludlow16` without scatter.
    sigma_over_m
        The self-interaction cross section per unit mass, in cm^2 / g.
    t_age
        The age of the halo, in Gyr.
    redshift_object
        The redshift of the halo, used to convert its physical mass and radii to arc-seconds.
    redshift_source
        The redshift of the source, used to compute the critical surface density.
    cosmology
        The cosmology used to convert the halo's physical units to lensing units. If it is not input, that of the
        `Tracer` the profile is in is used (see `profiles.mass.abstract.cosmology`).
    """
    concentration, xp = concentration_and_xp_from(
        mass_at_200,
        c200,
        redshift_object,
        redshift_source,
        sigma_over_m,
        t_age,
        cosmology=cosmology,
    )

    return sidm_native_from(
        mass_at_200=mass_at_200,
        concentration=concentration,
        sigma_over_m=sigma_over_m,
        t_age=t_age,
        lensing_units=mcr_util.lensing_units_from(
            redshift_object=redshift_object,
            redshift_source=redshift_source,
            cosmology=cosmology,
            xp=xp,
        ),
        xp=xp,
    )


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


class cNFWM200(cNFW, native_from=_cnfw_native_from):
    """
    The elliptical cored NFW profile set by its mass M200, its concentration and the size of its core.

    The concentration `c200` is a number or a mass-concentration relation (see :class:`NFWM200`). The
    mass inside r200 is `mass_at_200` for every core size.
    """


class cNFWM200Sph(cNFWSph, native_from=_cnfw_native_from):
    """
    The spherical cored NFW profile set by its mass M200, its concentration and the size of its core
    (see :class:`cNFWM200`).
    """


class NFWTruncatedM200Sph(NFWTruncatedSph, native_from=_nfw_truncated_native_from):
    """
    The spherical truncated NFW profile set by the mass M200 and concentration it had before its
    truncation, and by its truncation radius in units of r200.

    The concentration `c200` is a number or a mass-concentration relation (see :class:`NFWM200`).
    """


class KaplinghatCoredNFWM200Sph(
    KaplinghatCoredNFWSph, native_from=_kaplinghat_native_from
):
    """
    The spherical self-interacting dark matter halo of :class:`KaplinghatCoredNFWSph`, set by its mass
    M200, its concentration before any scattering, the cross section and its age.

    The concentration `c200` is a number or a mass-concentration relation (see :class:`NFWM200`).
    """


class YangSIDMM200Sph(YangSIDMSph):
    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        mass_at_200: float = 1e9,
        c200: Union[float, ConcentrationRelation, None] = None,
        sigma_over_m: float = 1.0,
        velocity_exponent: float = 0.0,
        velocity_ref: float = 10.0,
        t_age: float = 10.0,
        redshift_object: float = 0.5,
        redshift_source: float = 1.0,
        cosmology: LensingCosmology = None,
    ):
        """
        The spherical self-interacting dark matter halo of :class:`YangSIDMSph`, set by its mass M200,
        its concentration before any scattering, the cross section and its age.

        The gravothermal time `tau` is computed as in :class:`YangSIDMMCRLudlowSph`.

        Parameters
        ----------
        centre
            The (y,x) arc-second coordinates of the profile centre.
        mass_at_200
            The mass of the halo inside r200, the radius within which its mean density is 200 times the
            critical density of the Universe at its redshift, in solar masses.
        c200
            The concentration, r200 divided by the scale radius: a number, or a mass-concentration
            relation such as `Ludlow16` or `Duffy08`. The default is `Ludlow16` without scatter.
        sigma_over_m
            The self-interaction cross section per unit mass at `velocity_ref`, in cm^2 / g.
        velocity_exponent
            The power-law index of the fall of the cross section with velocity (less than 8). Zero
            gives a cross section which does not depend on velocity.
        velocity_ref
            The velocity at which `sigma_over_m` is quoted, in km/s.
        t_age
            The age of the halo, in Gyr.
        redshift_object
            The redshift of the halo, used to convert its physical mass and radii to arc-seconds.
        redshift_source
            The redshift of the source, used to compute the critical surface density.
        cosmology
            The cosmology used to convert the halo's physical units to lensing units. If it is not input, that of the
            `Tracer` the profile is in is used (see `profiles.mass.abstract.cosmology`).
        """
        self.mass_at_200 = mass_at_200
        self.c200 = c200
        self.sigma_over_m = sigma_over_m
        self.velocity_exponent = velocity_exponent
        self.velocity_ref = velocity_ref
        self.t_age = t_age
        self.redshift_object = redshift_object
        self.redshift_source = redshift_source
        self.cosmology = cosmology

        concentration, xp = concentration_and_xp_from(
            mass_at_200,
            c200,
            redshift_object,
            redshift_source,
            sigma_over_m,
            velocity_exponent,
            velocity_ref,
            t_age,
            cosmology=cosmology,
        )

        native, diagnostics = sidm_native_and_diagnostics_from(
            mass_at_200=mass_at_200,
            concentration=concentration,
            sigma_over_m=sigma_over_m,
            velocity_exponent=velocity_exponent,
            velocity_ref=velocity_ref,
            t_age=t_age,
            lensing_units=mcr_util.lensing_units_from(
                redshift_object=redshift_object,
                redshift_source=redshift_source,
                cosmology=cosmology,
                xp=xp,
            ),
            xp=xp,
        )

        self.nu_eff = diagnostics["nu_eff"]
        self.sigma_eff_over_m = diagnostics["sigma_eff_over_m"]
        self.tau_physical = diagnostics["tau_physical"]

        super().__init__(centre=centre, **native)
