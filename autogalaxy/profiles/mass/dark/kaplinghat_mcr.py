from typing import Tuple

import numpy as np

from autogalaxy.cosmology.model import LensingCosmology
from autogalaxy.profiles.mass.abstract.backend import xp_from
from autogalaxy.profiles.mass.dark import mcr_util
from autogalaxy.profiles.mass.dark.kaplinghat import (
    KaplinghatCoredNFWSph,
    _bisected_root_from,
    _scalar_from,
)

MSUN_G = 1.98847e33
KPC_CM = 3.0856775814913673e21
GYR_S = 3.15576e16
G_KPC_KM2_S2_MSUN = 4.30091727003628e-6


def _nfw_physical_density_from(radius_kpc, rho_s, scale_radius_kpc, xp=np):
    x = xp.maximum(radius_kpc / scale_radius_kpc, 1.0e-12)
    return rho_s / (x * (1.0 + x) ** 2)


def _nfw_physical_mass_from(radius_kpc, rho_s, scale_radius_kpc, xp=np):
    x = xp.maximum(radius_kpc / scale_radius_kpc, 1.0e-12)
    x_series = xp.minimum(x, 1.0e-4)
    x_closed = xp.maximum(x, 1.0e-4)
    mass_factor = xp.where(
        x < 1.0e-4,
        0.5 * x_series**2 - (2.0 / 3.0) * x_series**3,
        xp.log1p(x_closed) - x_closed / (1.0 + x_closed),
    )
    return 4.0 * np.pi * rho_s * scale_radius_kpc**3 * mass_factor


def _interaction_radius_kpc_from(
    sigma_over_m,
    t_age,
    rho_s,
    scale_radius_kpc,
    radius_at_200,
    xp=np,
):
    """
    The radius (kpc) inside which a dark-matter particle has scattered once on average over the
    halo age, rate(r) * t_age = 1 with rate = (sigma / m) rho_NFW(r) v_circ(r): 0 for no scattering
    (or when even the innermost radius scatters less than once) and r_200 when the whole halo has.

    The rate decreases monotonically with radius, so the root is bisected in ln r
    (``_bisected_root_from``), which traces under JAX. A zero cross section or age is replaced by
    a safe value before the bisection and then selected away (a double-``where``).
    """
    is_active = (sigma_over_m > 0.0) & (t_age > 0.0)
    sigma_over_m = xp.where(is_active, sigma_over_m, 1.0)
    t_seconds = xp.where(is_active, t_age, 1.0) * GYR_S

    def rate_times_age(radius_kpc):
        density = _nfw_physical_density_from(
            radius_kpc=radius_kpc,
            rho_s=rho_s,
            scale_radius_kpc=scale_radius_kpc,
            xp=xp,
        )
        mass = _nfw_physical_mass_from(
            radius_kpc=radius_kpc,
            rho_s=rho_s,
            scale_radius_kpc=scale_radius_kpc,
            xp=xp,
        )
        velocity_km_s = xp.sqrt(
            G_KPC_KM2_S2_MSUN * mass / xp.maximum(radius_kpc, 1.0e-12)
        )
        density_g_cm3 = density * MSUN_G / KPC_CM**3
        velocity_cm_s = velocity_km_s * 1.0e5

        return sigma_over_m * density_g_cm3 * velocity_cm_s * t_seconds

    r_min = xp.minimum(scale_radius_kpc * 1.0e-8, radius_at_200 * 1.0e-10)
    r_max = radius_at_200

    log_radius = _bisected_root_from(
        func=lambda log_r: -xp.log(rate_times_age(xp.exp(log_r))),
        lower=xp.log(r_min),
        upper=xp.log(r_max),
        xp=xp,
    )

    radius = xp.where(
        rate_times_age(r_min) < 1.0,
        0.0,
        xp.where(rate_times_age(r_max) > 1.0, r_max, xp.exp(log_radius)),
    )

    return _scalar_from(xp.where(is_active, radius, 0.0))


def sidm_native_from(
    mass_at_200, concentration, sigma_over_m, t_age, lensing_units, xp=np
):
    """
    The parameters of a `KaplinghatCoredNFWSph` halo of mass `mass_at_200` and concentration
    `concentration`, whose `interaction_radius` is where a particle has scattered once in its age.

    Parameters
    ----------
    mass_at_200
        The mass of the halo inside r200, in solar masses.
    concentration
        The concentration r200 / scale radius of the NFW halo before any scattering.
    sigma_over_m
        The self-interaction cross section per unit mass, in cm^2 / g.
    t_age
        The age of the halo, in Gyr.
    lensing_units
        The three quantities of `mcr_util.lensing_units_from`.
    xp
        The array module (`numpy` or `jax.numpy`).
    """
    critical_density, critical_surface_density, kpc_per_arcsec = lensing_units

    rho_s, scale_radius_kpc, radius_at_200 = mcr_util.halo_in_kpc_from(
        mass_at_200=mass_at_200,
        concentration=concentration,
        critical_density=critical_density,
        xp=xp,
    )

    interaction_radius_kpc = _interaction_radius_kpc_from(
        sigma_over_m=sigma_over_m,
        t_age=t_age,
        rho_s=rho_s,
        scale_radius_kpc=scale_radius_kpc,
        radius_at_200=radius_at_200,
        xp=xp,
    )

    return {
        "kappa_s": rho_s * scale_radius_kpc / critical_surface_density,
        "scale_radius": scale_radius_kpc / kpc_per_arcsec,
        "sigma_over_m": sigma_over_m,
        "t_age": t_age,
        "interaction_radius": interaction_radius_kpc / kpc_per_arcsec,
    }


class KaplinghatCoredNFWMCRLudlowSph(KaplinghatCoredNFWSph):
    """
    The spherical self-interacting dark matter halo of :class:`KaplinghatCoredNFWSph`, parameterised by its
    mass at 200 times the critical density, with its concentration before any scattering given by the
    Ludlow mass-concentration relation.

    In new models use :class:`KaplinghatCoredNFWM200Sph`, which gives the same halo.
    """

    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        mass_at_200: float = 1e9,
        sigma_over_m: float = 1.0,
        t_age: float = 10.0,
        redshift_object: float = 0.5,
        redshift_source: float = 1.0,
        cosmology: LensingCosmology = None,
    ):
        self.mass_at_200 = mass_at_200
        self.sigma_over_m = sigma_over_m
        self.t_age = t_age
        self.redshift_object = redshift_object
        self.redshift_source = redshift_source
        self.cosmology = cosmology

        xp = xp_from(
            mass_at_200,
            sigma_over_m,
            t_age,
            redshift_object,
            redshift_source,
            cosmology,
        )

        concentration, *lensing_units = mcr_util.ludlow16_cosmology(
            mass_at_200=mass_at_200,
            redshift_object=redshift_object,
            redshift_source=redshift_source,
            xp=xp,
            cosmology=cosmology,
        )

        super().__init__(
            centre=centre,
            **sidm_native_from(
                mass_at_200=mass_at_200,
                concentration=concentration,
                sigma_over_m=sigma_over_m,
                t_age=t_age,
                lensing_units=lensing_units,
                xp=xp,
            ),
        )
