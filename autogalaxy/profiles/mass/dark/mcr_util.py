import numpy as np

from autogalaxy.profiles.mass.dark.concentration import Duffy08, Ludlow16


def lensing_units_from(redshift_object, redshift_source, cosmology=None, xp=np):
    """
    The cosmological quantities that convert a halo's physical parameters into lensing
    units, for a halo at `redshift_object` lensing a source at `redshift_source`.

    Parameters
    ----------
    redshift_object
        The redshift of the halo.
    redshift_source
        The redshift of the source.
    cosmology
        The cosmology; `Planck15` if not given.
    xp
        The array module (`numpy` or `jax.numpy`).

    Returns
    -------
    critical_density
        The critical density of the Universe at `redshift_object`, in solar masses per kpc^3.
    critical_surface_density
        The critical surface density for lensing between the two redshifts, in solar masses per kpc^2.
    kpc_per_arcsec
        The proper kpc per arcsecond at `redshift_object`.
    """
    if cosmology is None:
        from autogalaxy.cosmology.model import Planck15

        cosmology = Planck15()

    critical_density = cosmology.critical_density(redshift_object, xp=xp)
    critical_surface_density = (
        cosmology.critical_surface_density_between_redshifts_solar_mass_per_kpc2_from(
            redshift_0=redshift_object,
            redshift_1=redshift_source,
            xp=xp,
        )
    )
    kpc_per_arcsec = cosmology.kpc_per_arcsec_from(redshift=redshift_object, xp=xp)

    return critical_density, critical_surface_density, kpc_per_arcsec


def critical_surface_density_arcsec2_from(
    redshift_object, redshift_source, cosmology=None, xp=np
):
    """
    The critical surface density for lensing in solar masses per arcsec^2, which converts a mass in
    angular units (arcsec^2) to solar masses.

    Parameters
    ----------
    redshift_object
        The redshift of the lens.
    redshift_source
        The redshift of the source.
    cosmology
        The cosmology; `Planck15` if not given.
    xp
        The array module (`numpy` or `jax.numpy`).
    """
    _, critical_surface_density, kpc_per_arcsec = lensing_units_from(
        redshift_object=redshift_object,
        redshift_source=redshift_source,
        cosmology=cosmology,
        xp=xp,
    )

    return critical_surface_density * kpc_per_arcsec**2


def radius_at_200_arcsec_from(radius_at_200, redshift_object):
    """
    Converts ``radius_at_200`` as returned by the ``kappa_s_and_scale_radius_for_*`` helpers (kpc)
    into arcseconds, the unit of the ``scale_radius`` they return beside it, using the same
    ``Planck15`` cosmology.
    """
    from autogalaxy.cosmology.model import Planck15

    if isinstance(radius_at_200, (float, int, np.ndarray, np.floating)):
        xp = np
    else:
        import jax.numpy as jnp

        xp = jnp

    kpc_per_arcsec = Planck15().kpc_per_arcsec_from(redshift=redshift_object, xp=xp)

    return radius_at_200 / kpc_per_arcsec


def hyp2f1_enclosed_mass_from(a, concentration, xp=np):
    """
    The hypergeometric function 2F1(a, a; a + 1; -c) for c > 0, which sets the 3D mass a gNFW
    halo of inner slope gamma = 3 - a encloses inside c scale radii:

        M(< c r_s) = 4 pi rho_s r_s^3 c^a 2F1(a, a; a + 1; -c) / a

    `jax.scipy.special.hyp2f1` is wrong for arguments below -1 (it returns inf or ~1e167 at
    jax 0.12), so the JAX path uses Pfaff's transformation, whose argument is in (0, 1):

        2F1(a, a; a + 1; -c) = (1 + c)^-a 2F1(1, a; a + 1; c / (1 + c))

    SciPy is accurate at -c directly, and less accurate than that as the transformed argument
    tends to 1 (c above a few hundred), so the NumPy path keeps the direct form.

    Parameters
    ----------
    a
        Three minus the inner slope of the gNFW.
    concentration
        The radius c in units of the scale radius.
    xp
        The array module (`numpy` or `jax.numpy`).
    """
    if xp is np:
        from scipy.special import hyp2f1

        return hyp2f1(a, a, a + 1.0, -concentration)

    from jax.scipy.special import hyp2f1

    return (1.0 + concentration) ** (-a) * hyp2f1(
        1.0, a, a + 1.0, concentration / (1.0 + concentration)
    )


def halo_in_kpc_from(
    mass_at_200, concentration, critical_density, inner_slope=None, f_c=None, xp=np
):
    r"""
    The characteristic density, scale radius and r200 of a halo of mass `mass_at_200` and concentration
    `concentration`, which encloses that mass inside r200.

    With :math:`c = r_{200} / r_{\rm s}`, the characteristic density is

    .. math::

        \rho_{\rm s} = \frac{200}{3} \, \rho_{\rm crit} \, \frac{c^3}{m(c)},

    where :math:`m(c) = \int_0^c x^2 \rho(x) / \rho_{\rm s} \, {\rm d}x` is, for an NFW,
    :math:`\ln(1 + c) - c / (1 + c)`; for a gNFW of inner slope :math:`\gamma`,
    :math:`c^{3 - \gamma} \, {}_2F_1(3 - \gamma, 3 - \gamma; 4 - \gamma; -c) / (3 - \gamma)` (see
    `hyp2f1_enclosed_mass_from`); and for a cored NFW whose core radius is :math:`f` scale radii,

    .. math::

        m(c) = \frac{f^2 \ln(1 + c / f) + (1 - 2 f) \ln(1 + c)}{(1 - f)^2} - \frac{c}{(1 + c)(1 - f)}.

    Parameters
    ----------
    mass_at_200
        The mass inside r200, the radius within which the mean density is 200 times the critical
        density of the Universe, in solar masses.
    concentration
        The concentration r200 / scale radius.
    critical_density
        The critical density of the Universe at the redshift of the halo, in solar masses per kpc^3.
    inner_slope
        The inner slope of a gNFW (less than 3); None for the other shapes.
    f_c
        The core radius of a cored NFW in units of its scale radius (less than 1); None for the other
        shapes.
    xp
        The array module (`numpy` or `jax.numpy`).

    Returns
    -------
    rho_s
        The characteristic density, in solar masses per kpc^3.
    scale_radius_kpc
        The scale radius, in kpc.
    radius_at_200
        The radius r200, in kpc.
    """
    radius_at_200 = (
        mass_at_200 / (200.0 * critical_density * (4.0 * xp.pi / 3.0))
    ) ** (1.0 / 3.0)

    if inner_slope is not None:
        a = 3.0 - inner_slope
        hyp = hyp2f1_enclosed_mass_from(a=a, concentration=concentration, xp=xp)
        de_c = (200.0 / 3.0) * a * concentration**inner_slope / hyp
    else:
        if f_c is not None:
            mass_integral = (
                f_c**2 * xp.log(1.0 + concentration / f_c)
                + (1.0 - 2.0 * f_c) * xp.log(1.0 + concentration)
            ) / (1.0 - f_c) ** 2 - concentration / ((1.0 + concentration) * (1.0 - f_c))
        else:
            mass_integral = xp.log(1.0 + concentration) - concentration / (
                1.0 + concentration
            )
        de_c = 200.0 / 3.0 * (concentration**3 / mass_integral)

    return critical_density * de_c, radius_at_200 / concentration, radius_at_200


def kappa_s_and_scale_radius_for_concentration(
    mass_at_200, concentration, lensing_units, inner_slope=None, f_c=None, xp=np
):
    """
    The `kappa_s` and `scale_radius` of an NFW, gNFW or cored NFW halo of mass `mass_at_200` and
    concentration `concentration` (see `halo_in_kpc_from`).

    Parameters
    ----------
    mass_at_200
        The mass inside r200, the radius within which the mean density is 200 times the critical
        density of the Universe, in solar masses.
    concentration
        The concentration r200 / scale radius.
    lensing_units
        The three quantities of `lensing_units_from`, for the redshifts of the halo and the source.
    inner_slope
        The inner slope of a gNFW (less than 3); None for the other shapes.
    f_c
        The core radius of a cored NFW in units of its scale radius (less than 1); None for the other
        shapes.
    xp
        The array module (`numpy` or `jax.numpy`).

    Returns
    -------
    kappa_s
        The characteristic convergence of the halo.
    scale_radius
        The scale radius, in arcseconds.
    radius_at_200
        The radius r200, in kpc.
    """
    critical_density, critical_surface_density, kpc_per_arcsec = lensing_units

    rho_s, scale_radius_kpc, radius_at_200 = halo_in_kpc_from(
        mass_at_200=mass_at_200,
        concentration=concentration,
        critical_density=critical_density,
        inner_slope=inner_slope,
        f_c=f_c,
        xp=xp,
    )

    kappa_s = rho_s * scale_radius_kpc / critical_surface_density

    return kappa_s, scale_radius_kpc / kpc_per_arcsec, radius_at_200


def kappa_s_and_scale_radius_for_duffy(mass_at_200, redshift_object, redshift_source):
    """
    Computes the AutoGalaxy NFW parameters (kappa_s, scale_radius) for an NFW halo of the given
    mass, enforcing the Duffy '08 mass-concentration relation.

    Interprets mass as *`M_{200c}`*, not `M_{200m}`.

    Returns ``(kappa_s, scale_radius, radius_at_200)`` with ``scale_radius`` in arcseconds and
    ``radius_at_200`` in kpc.
    """
    return kappa_s_and_scale_radius_for_concentration(
        mass_at_200=mass_at_200,
        concentration=Duffy08().concentration_from(
            mass_at_200=mass_at_200, redshift_object=redshift_object
        ),
        lensing_units=lensing_units_from(
            redshift_object=redshift_object, redshift_source=redshift_source
        ),
    )


def ludlow16_cosmology(mass_at_200, redshift_object, redshift_source, xp=np):
    """
    Ludlow et al. 2016 concentration plus the three cosmological quantities
    needed to convert it into AutoGalaxy NFW parameters
    (``kappa_s``, ``scale_radius``).

    The concentration is computed via ``ludlow16.ludlow16_concentration``
    (a JAX-native port of ``colossus.halo.concentration.modelLudlow16``).
    The cosmology quantities flow through the autogalaxy ``Planck15``
    cosmology, which already supports both numpy and JAX via its own
    ``xp`` parameter.

    Mass is in Msun (physical) — colossus internally works in Msun/h, so
    the conversion is applied here.

    Returns
    -------
    concentration : scalar xp array
    cosmic_average_density : scalar xp array
        Critical density at ``redshift_object``, in Msun / kpc^3.
    critical_surface_density : scalar xp array
        Sigma_crit between the lens and source planes, in Msun / kpc^2.
    kpc_per_arcsec : scalar xp array
        Angular-diameter scale at ``redshift_object``, in kpc / arcsec.
    """
    from autogalaxy.cosmology.model import Planck15
    from autogalaxy.profiles.mass.dark.ludlow16 import (
        ludlow16_concentration,
        PLANCK15_COSMOLOGY,
    )

    cosmology = Planck15()
    h = PLANCK15_COSMOLOGY["h"]

    concentration = ludlow16_concentration(
        mass_at_200 * h,
        redshift_object,
        xp=xp,
        **PLANCK15_COSMOLOGY,
    )

    cosmic_average_density, critical_surface_density, kpc_per_arcsec = (
        lensing_units_from(
            redshift_object=redshift_object,
            redshift_source=redshift_source,
            cosmology=cosmology,
            xp=xp,
        )
    )

    return (
        concentration,
        cosmic_average_density,
        critical_surface_density,
        kpc_per_arcsec,
    )


def kappa_s_and_scale_radius_for_ludlow(
    mass_at_200,
    scatter_sigma,
    redshift_object,
    redshift_source,
):

    if isinstance(mass_at_200, (float, np.ndarray, np.float64)):
        xp = np
    else:
        import jax.numpy as jnp

        xp = jnp

    return kappa_s_and_scale_radius_for_concentration(
        mass_at_200=mass_at_200,
        concentration=Ludlow16(scatter_sigma=scatter_sigma).concentration_from(
            mass_at_200=mass_at_200, redshift_object=redshift_object, xp=xp
        ),
        lensing_units=lensing_units_from(
            redshift_object=redshift_object, redshift_source=redshift_source, xp=xp
        ),
        xp=xp,
    )


def kappa_s_and_scale_radius_for_ludlow_gnfw(
    mass_at_200,
    scatter_sigma,
    redshift_object,
    redshift_source,
    inner_slope,
):
    """
    Computes the AutoGalaxy gNFW parameters (kappa_s, scale_radius) for a gNFW halo of the given
    mass and inner slope, enforcing the Ludlow et al. 2016 mass-concentration relation.

    Interprets mass as *`M_{200c}`*, not `M_{200m}`.

    The Ludlow concentration is used as c = r200 / r_s, so the scale radius is the same as for the
    NFW halo of the same mass whatever the inner slope (an inner slope of 1 gives exactly the NFW
    halo of `kappa_s_and_scale_radius_for_ludlow`). Ludlow et al. define c through r_-2, the radius
    where the logarithmic density slope is -2, which for a gNFW is (2 - inner_slope) r_s; that
    choice is not used because r_s diverges as the inner slope tends to 2.

    `kappa_s` is normalised with the gNFW mass integral, so the 3D mass inside r200 equals
    `mass_at_200` for any inner slope gamma < 3:

        rho_s = rho_crit (200 / 3) (3 - gamma) c^gamma / 2F1(3 - gamma, 3 - gamma; 4 - gamma; -c)

    The 2F1 term is evaluated by `hyp2f1_enclosed_mass_from`.
    """

    numpy_types = (float, int, np.ndarray, np.floating)

    if isinstance(mass_at_200, numpy_types) and isinstance(inner_slope, numpy_types):
        xp = np
    else:
        import jax.numpy as jnp

        xp = jnp

    return kappa_s_and_scale_radius_for_concentration(
        mass_at_200=mass_at_200,
        concentration=Ludlow16(scatter_sigma=scatter_sigma).concentration_from(
            mass_at_200=mass_at_200, redshift_object=redshift_object, xp=xp
        ),
        lensing_units=lensing_units_from(
            redshift_object=redshift_object, redshift_source=redshift_source, xp=xp
        ),
        inner_slope=inner_slope,
        xp=xp,
    )


def kappa_s_scale_radius_and_core_radius_for_ludlow(
    mass_at_200, scatter_sigma, f_c, redshift_object, redshift_source
):
    """
    Computes the AutoGalaxy cNFW parameters (kappa_s, scale_radius, core_radius) for a cored NFW halo of the given
    mass, enforcing the Penarrubia '12 mass-concentration relation.

    Interprets mass as *`M_{200c}`*, not `M_{200m}`.

    f_c = core_radius / scale radius
    """

    if isinstance(mass_at_200, (float, np.ndarray, np.float64)):
        xp = np
    else:
        import jax.numpy as jnp

        xp = jnp

    (
        concentration,
        cosmic_average_density,
        critical_surface_density,
        kpc_per_arcsec,
    ) = ludlow16_cosmology(
        mass_at_200,
        redshift_object,
        redshift_source,
        xp=xp,
    )

    # Apply scatter (JAX-safe)
    concentration = 10.0 ** (xp.log10(concentration) + scatter_sigma * 0.15)

    radius_at_200 = (
        mass_at_200 / (200.0 * cosmic_average_density * (4.0 * xp.pi / 3.0))
    ) ** (
        1.0 / 3.0
    )  # r200

    mcr_penarrubia = (
        f_c**2 * xp.log(1 + concentration / f_c)
        + (1 - 2 * f_c) * xp.log(1 + concentration)
    ) / (1 + f_c) ** 2 - concentration / (
        (1 + concentration) * (1 - f_c)
    )  # mass concentration relation (Penarrubia+2012)

    if xp is np and mcr_penarrubia <= 0:
        import warnings

        warnings.warn(
            f"cNFW Penarrubia MCR integral factor is non-positive "
            f"({mcr_penarrubia:.4e}) for f_c={f_c:.4f}, "
            f"concentration={concentration:.2f}. This produces an unphysical "
            f"negative kappa_s. The cored NFW parameterisation is not valid "
            f"for core fractions this large (f_c > ~0.18 for typical "
            f"concentrations). Clamping to a small positive value.",
            stacklevel=3,
        )
        mcr_penarrubia = 1e-10

    scale_radius_kpc = radius_at_200 / concentration  # scale radius in kpc
    rho_0 = mass_at_200 / (4 * xp.pi * scale_radius_kpc**3 * mcr_penarrubia)
    kappa_s = rho_0 * scale_radius_kpc / critical_surface_density  # kappa_s
    scale_radius = scale_radius_kpc / kpc_per_arcsec  # scale radius in arcsec
    core_radius = f_c * scale_radius  # core radius in arcsec

    return kappa_s, scale_radius, core_radius, radius_at_200
