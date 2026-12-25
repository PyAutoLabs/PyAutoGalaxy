from typing import Tuple

from autogalaxy.profiles.mass.abstract.backend import xp_from
from autogalaxy.profiles.mass.dark.gnfw import gNFWSph
from autogalaxy.cosmology.model import LensingCosmology, default_cosmology
from autogalaxy.profiles.mass.dark import mcr_util


def kappa_s_and_scale_radius(
    cosmology,
    virial_mass,
    c_2,
    overdens,
    redshift_object,
    redshift_source,
    inner_slope,
):
    """
    Compute the characteristic convergence and scale radius of a spherical gNFW halo
    parameterised by virial mass and concentration.

    This routine converts a halo defined by its virial mass and concentration into
    the equivalent gNFW parameters (`kappa_s`, `scale_radius`) used in lensing
    calculations. The normalization is computed analytically using the closed-form
    hypergeometric expression for the enclosed mass integral, ensuring compatibility
    with both NumPy and JAX backends (e.g. within `jax.jit`).

    The virial radius is defined via:

        M_vir = (4/3) π Δ ρ_crit(z_lens) r_vir^3

    where Δ is the overdensity with respect to the critical density. If `overdens`
    is set to zero, the Bryan & Norman (1998) redshift-dependent overdensity is used.

    The gNFW normalization constant is computed as:

        d_e = (Δ / 3) (3 − γ) c^γ /
              ₂F₁(3 − γ, 3 − γ; 4 − γ; −c)

    where γ is the inner slope and c is the gNFW concentration. The ₂F₁ term is
    evaluated by `mcr_util.hyp2f1_enclosed_mass_from`.

    Parameters
    ----------
    cosmology
        Cosmology object providing critical density, angular diameter distance
        conversions, and surface mass density calculations. Must support an `xp`
        argument for NumPy/JAX interoperability.
    virial_mass
        Virial mass of the halo in units of solar masses.
    c_2
        Concentration-like parameter, converted internally to the gNFW
        concentration via `(2 - inner_slope) * c_2`.
    overdens
        Overdensity with respect to the critical density. If zero, the
        Bryan & Norman (1998) redshift-dependent overdensity is used.
    redshift_object
        Redshift of the lens (halo).
    redshift_source
        Redshift of the background source.
    inner_slope
        Inner logarithmic density slope γ of the gNFW profile.

    Returns
    -------
    kappa_s
        Dimensionless characteristic convergence of the gNFW profile.
    scale_radius
        Angular scale radius in arcseconds.
    virial_radius
        Virial radius in kiloparsecs.
    overdens
        Final overdensity value used in the calculation.

    Notes
    -----
    - The computation uses `jax.numpy` if any input is a JAX array or tracer, and
      NumPy otherwise, so it is JIT-compatible whichever of the inputs is traced.
    - No Python-side branching depends on traced values; conditional logic
      is implemented via backend array operations.
    - The analytic normalization avoids numerical quadrature, improving
      both performance and differentiability.
    """
    xp = xp_from(
        virial_mass,
        c_2,
        overdens,
        redshift_object,
        redshift_source,
        inner_slope,
        cosmology,
    )

    gamma = inner_slope
    concentration = (2.0 - gamma) * c_2  # gNFW concentration (your definition)

    # Msun / kpc^3, Msun / kpc^2, kpc / arcsec
    critical_density, critical_surface_density, kpc_per_arcsec = (
        mcr_util.lensing_units_from(
            redshift_object=redshift_object,
            redshift_source=redshift_source,
            cosmology=cosmology,
            xp=xp,
        )
    )

    # Bryan & Norman (1998) overdensity if overdens == 0
    x = cosmology.Om(redshift_object, xp=xp) - 1.0
    overdens_bn98 = 18.0 * xp.pi**2 + 82.0 * x - 39.0 * x**2
    overdens = xp.where(overdens == 0, overdens_bn98, overdens)

    # r_vir in kpc
    virial_radius = (
        virial_mass / (overdens * critical_density * (4.0 * xp.pi / 3.0))
    ) ** (1.0 / 3.0)

    # scale radius in kpc
    scale_radius_kpc = virial_radius / concentration

    # c = rvir/rs is exactly "concentration" by definition
    c = concentration

    # Analytic normalization.
    a = 3.0 - gamma
    hyp = mcr_util.hyp2f1_enclosed_mass_from(a=a, concentration=c, xp=xp)
    de_c = (overdens / 3.0) * a * (c**gamma) / hyp

    rho_s = critical_density * de_c  # Msun / kpc^3
    kappa_s = rho_s * scale_radius_kpc / critical_surface_density  # dimensionless
    scale_radius = scale_radius_kpc / kpc_per_arcsec  # arcsec

    return kappa_s, scale_radius, virial_radius, overdens


class gNFWVirialMassConcSph(gNFWSph):
    """
    The spherical gNFW profile parameterised by its virial mass and by `c_2`, the virial radius divided by the
    radius at which the density has a logarithmic slope of -2.

    For an overdensity of 200, use :class:`gNFWM200Sph` in new models: with
    `c200=(2 - inner_slope) * c_2` it gives the same halo.
    """

    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        log10m_vir: float = 12.0,
        c_2: float = 10.0,
        overdens: float = 0.0,
        redshift_object: float = 0.5,
        redshift_source: float = 1.0,
        inner_slope: float = 1.0,
        cosmology: LensingCosmology = None,
    ):
        """
        Spherical gNFW profile initialized with the virial mass and c_2 concentration of the halo.

        The virial radius of the halo is defined as the radius at which the density of the halo
        equals overdens * the critical density of the Universe. r_vir = (3*m_vir/4*pi*overdens*critical_density)^1/3.

        If the overdens parameter is set to 0, the virial overdensity of Bryan & Norman (1998) will be used.

        Parameters
        ----------
        centre
            The (y,x) arc-second coordinates of the profile centre.
        log10m_vir
            The log10(virial mass) of the dark matter halo.
        c_2
            The c_2 concentration of the dark matter halo, which equals r_vir/r_2, where r_2 is the
            radius at which the logarithmic density slope equals -2.
        overdens
            The spherical overdensity used to define the virial radius of the dark matter
            halo: r_vir = (3*m_vir/4*pi*overdens*critical_density)^1/3. If this parameter is set to 0, the virial
            overdensity of Bryan & Norman (1998) will be used.
        redshift_object
            Lens redshift.
        redshift_source
            Source redshift.
        inner_slope
            The inner slope of the dark matter halo's gNFW density profile.
        cosmology
            The cosmology used to convert the halo's physical units to lensing units. If it is not input, that of the
            `Tracer` the profile is in is used (see `profiles.mass.abstract.cosmology`).
        """

        self.log10m_vir = log10m_vir
        self.c_2 = c_2
        self.redshift_object = redshift_object
        self.redshift_source = redshift_source
        self.inner_slope = inner_slope
        self.cosmology = cosmology
        self.overdens = overdens

        (
            kappa_s,
            scale_radius,
            virial_radius,
            overdens_in_use,
        ) = kappa_s_and_scale_radius(
            cosmology=cosmology or default_cosmology(),
            virial_mass=10**log10m_vir,
            c_2=c_2,
            overdens=overdens,
            redshift_object=redshift_object,
            redshift_source=redshift_source,
            inner_slope=inner_slope,
        )

        self.virial_radius = virial_radius
        # That of Bryan & Norman (1998) for an input of 0, which depends on the cosmology.
        self.overdens_in_use = overdens_in_use

        super().__init__(
            centre=centre,
            kappa_s=kappa_s,
            inner_slope=inner_slope,
            scale_radius=scale_radius,
        )
