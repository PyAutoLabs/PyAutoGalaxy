"""
JAX-compatible cosmology models for gravitational lensing calculations.

This module provides `LensingCosmology`, an abstract mixin that adds lensing-specific convenience methods
(arcsec/kpc conversions, critical surface densities, scaling factors) on top of any flat ΛCDM cosmology, and
`FlatLambdaCDM`, a concrete JAX-compatible implementation of a flat Lambda-CDM cosmology. `FlatwCDM` also has a dark
energy equation of state, and `Planck18` and `Planck15` are `FlatLambdaCDM` with the parameters of those papers.

Every object which needs a cosmology and is not given one uses that of `default_cosmology`, which is `Planck18`. It is
the one place the default is set.

All methods accept an `xp` keyword argument (defaulting to `numpy`) so they can be traced by JAX when
automatic differentiation or GPU acceleration is required.
"""
from functools import lru_cache
from typing import Union

import numpy as np

# The type of the parameters of the named cosmologies (e.g. `Planck18`). An `af.Model` reads the default of a `float`
# argument from the prior configs, where a subclass without an entry inherits that of its parent, so the parameters of
# `Planck15` would silently become those of `FlatLambdaCDM`. For any other type it uses the default of the constructor.
_Preset = Union[float, int]


class LensingCosmology:
    """
    Mixin class providing gravitational lensing cosmology calculations on top of a flat ΛCDM cosmology.

    All methods are JAX-compatible: pass `xp=jax.numpy` to any method to trace it through JAX for automatic
    differentiation or GPU/TPU acceleration.  The default is `xp=numpy` so there is no JAX dependency at
    import time.

    The methods cover:

    - Unit conversions: arcseconds ↔ kpc at a given redshift.
    - Physical distances: luminosity distance, angular diameter distances.
    - Lensing-specific quantities: critical surface density Σ_cr, multi-plane scaling factors, velocity
      dispersion from Einstein radius.
    - Background cosmology: cosmic average density, critical density.

    This class is inherited by `FlatLambdaCDM` (and therefore `Planck18`).  It does not define the background
    expansion function `E(z)` or `angular_diameter_distance_kpc_z1z2` — those are implemented by the concrete
    subclass.
    """

    def arcsec_per_kpc_proper(self, z: float, xp=np) -> float:
        """
        Angular separation in arcsec corresponding to 1 proper kpc at redshift z.

        This matches astropy.cosmology.arcsec_per_kpc_proper.

        Proper transverse distance uses the angular diameter distance D_A(z):

            arcsec_per_kpc_proper = 206264.806247 / D_A(z)

        where D_A(z) is in kpc.
        """

        angular_diameter_distance_kpc = self.angular_diameter_distance_kpc_z1z2(
            0.0, z, xp=xp
        )

        return xp.asarray(206264.806247) / angular_diameter_distance_kpc

    def kpc_proper_per_arcsec(self, z: float, xp=np) -> float:
        """
        Proper transverse separation in kpc corresponding to 1 arcsec at redshift z.

        This matches the inverse of astropy.cosmology.arcsec_per_kpc_proper:

            kpc_proper_per_arcsec = D_A(z) / 206264.806247
        """

        angular_diameter_distance_kpc = self.angular_diameter_distance_kpc_z1z2(
            0.0, z, xp=xp
        )

        return angular_diameter_distance_kpc / xp.asarray(206264.806247)

    def arcsec_per_kpc_from(self, redshift: float, xp=np) -> float:
        """
        Angular separation in arcsec corresponding to a proper kpc at redshift `z`.

        For simplicity, **PyAutoLens** internally uses only certain units to perform lensing cosmology calculations.

        This is a thin convenience wrapper around `arcsec_per_kpc_proper`.
        """
        return self.arcsec_per_kpc_proper(z=redshift, xp=xp)

    def kpc_per_arcsec_from(self, redshift: float, xp=np) -> float:
        """
        Separation in transverse proper kpc corresponding to an arcsec at redshift `z`.

        For simplicity, **PyAutoLens** internally uses only certain units to perform lensing cosmology calculations.

        This is a thin convenience wrapper around `kpc_proper_per_arcsec`.
        """
        return self.kpc_proper_per_arcsec(z=redshift, xp=xp)

    def luminosity_distance(self, z: float, xp=np) -> float:
        """
        Luminosity distance to redshift z in Mpc.

        For a flat universe:

            D_L(z) = (1 + z)^2 * D_A(0, z)

        where D_A(0, z) is the angular diameter distance from Earth.

        Returns Mpc, matching the convention of astropy.cosmology.FlatLambdaCDM.luminosity_distance(z).value.

        Parameters
        ----------
        z
            Redshift at which the luminosity distance is calculated.
        """
        D_A_kpc = self.angular_diameter_distance_to_earth_in_kpc_from(redshift=z, xp=xp)
        D_A_Mpc = D_A_kpc / xp.asarray(1.0e3)
        return (xp.asarray(1.0) + xp.asarray(z)) ** 2 * D_A_Mpc

    def angular_diameter_distance_to_earth_in_kpc_from(
        self, redshift: float, xp=np
    ) -> float:
        """
        Angular diameter distance from the input `redshift` to redshift zero (e.g. us, the observer on earth) in
        kiloparsecs.

        This gives the proper (sometimes called 'physical') transverse distance corresponding to an angle of 1 radian
        for an object at redshift `z`.

        Weinberg, 1972, pp 421-424; Weedman, 1986, pp 65-67; Peebles, 1993, pp 325-327.

        For simplicity, **PyAutoLens** internally uses only certain units to perform lensing cosmology calculations.
        This function therefore returns a plain value in kpc, with no units instance attached.

        Parameters
        ----------
        redshift
            Input redshift from which the angular diameter distance to Earth is calculated.
        """
        return self.angular_diameter_distance_kpc_z1z2(0.0, redshift, xp=xp)

    def angular_diameter_distance_between_redshifts_in_kpc_from(
        self, redshift_0: float, redshift_1: float, xp=np
    ) -> float:
        """
        Angular diameter distance from an input `redshift_0` to another input `redshift_1`.

        For simplicity, **PyAutoLens** internally uses only certain units to perform lensing cosmology calculations.
        This function therefore returns a plain value in kpc, with no units instance attached.

        Parameters
        ----------
        redshift_0
            Redshift from which the angular diameter distance to the other redshift is calculated.
        redshift_1
            Redshift from which the angular diameter distance to the other redshift is calculated.
        """
        return self.angular_diameter_distance_kpc_z1z2(redshift_0, redshift_1, xp=xp)

    def cosmic_average_density_from(self, redshift: float, xp=np):
        """
        Critical density of the Universe at redshift z in units of solar masses,
        scaled into arcsec-based internal lensing units.

        Parameters
        ----------
        redshift
            Redshift at which the critiical density in solMass of the Universe is calculated.
        """

        rho_kpc3 = self.cosmic_average_density_solar_mass_per_kpc3_from(redshift, xp=xp)
        kpc_per_arcsec = self.kpc_per_arcsec_from(redshift, xp=xp)
        return rho_kpc3 * kpc_per_arcsec**3

    def cosmic_average_density_solar_mass_per_kpc3_from(
        self,
        redshift: float,
        xp=np,
    ):
        """
        Critical density of the Universe at redshift z in units of Msun / kpc^3.

        JAX / NumPy compatible via `xp`.

        Computes:

            rho_c(z) = 3 H(z)^2 / (8 pi G)

        Returns physical density (not scaled into arcsec units).
        """

        # -----------------------------
        # Physical constants
        # -----------------------------

        # Gravitational constant in kpc^3 / (Msun s^2)
        G = xp.asarray(4.30091e-6)  # kpc (km/s)^2 / Msun
        G = G / xp.asarray((3.085677581e16) ** 2)

        # H0 in km/s/Mpc → convert to 1/s
        H0_km_s_Mpc = xp.asarray(self.H0)
        H0_s = H0_km_s_Mpc / xp.asarray(3.085677581e19)

        # Dimensionless expansion factor
        Ez = self.E(redshift, xp=xp)

        # H(z) in 1/s
        Hz = H0_s * Ez

        # -----------------------------
        # Critical density in Msun/kpc^3
        # -----------------------------

        rho_crit = (3.0 * Hz**2) / (8.0 * xp.pi * G)

        return rho_crit

    def critical_density(self, z: float, xp=np):
        """
        Critical density of the Universe at redshift z, returned in Msun / kpc^3.

        A native xp (NumPy / JAX) implementation whose value matches the astropy method
        astropy.cosmology.FLRW.critical_density(z) after converting its g / cm^3 result
        to Msun / kpc^3 — the units lensing calculations use directly.

        Requires:
            self.H0  (km/s/Mpc)
            self.E(z, xp=xp)  where E(z) = H(z)/H0
        """

        z = xp.asarray(z)

        # H0 in km/s/Mpc -> 1/s
        # 1 Mpc = 3.085677581e19 km
        H0_s = xp.asarray(self.H0) / xp.asarray(3.085677581e19)

        # H(z) in 1/s
        Hz = H0_s * self.E(z, xp=xp)

        # Gravitational constant G in kpc^3 / (Msun s^2)
        # Start from: G = 4.30091e-6 kpc (km/s)^2 / Msun
        # Convert (km/s)^2 -> (kpc/s)^2 by dividing by (km per kpc)^2
        km_per_kpc = xp.asarray(3.085677581e16)
        G = xp.asarray(4.30091e-6) / (km_per_kpc**2)

        # rho_c = 3 H(z)^2 / (8 pi G)  [Msun / kpc^3]
        return (xp.asarray(3.0) * Hz**2) / (xp.asarray(8.0) * xp.pi * G)

    def critical_surface_density_between_redshifts_from(
        self,
        redshift_0: float,
        redshift_1: float,
        xp=np,
    ):
        """
        Critical surface density scaled into AutoLens angular units (Msun / arcsec^2).

        This is:
            Sigma_crit_arcsec2 = Sigma_crit_kpc2 * (kpc_per_arcsec(z_l))^2
        """
        sigma_crit_kpc2 = (
            self.critical_surface_density_between_redshifts_solar_mass_per_kpc2_from(
                redshift_0=redshift_0, redshift_1=redshift_1, xp=xp
            )
        )

        kpc_per_arcsec = self.kpc_per_arcsec_from(redshift=redshift_0, xp=xp)

        return sigma_crit_kpc2 * kpc_per_arcsec**2.0

    def critical_surface_density_between_redshifts_solar_mass_per_kpc2_from(
        self,
        redshift_0: float,
        redshift_1: float,
        xp=np,
    ):
        """
        Critical surface density in physical units (Msun / kpc^2):

            Sigma_crit = (c^2 / (4*pi*G)) * D_s / (D_l * D_ls)

        Distances must be angular diameter distances in kpc.

        JAX/NumPy compatible via `xp` (pass `jax.numpy` as xp).
        """

        # Distances in kpc
        D_l_kpc = self.angular_diameter_distance_to_earth_in_kpc_from(
            redshift=redshift_0, xp=xp
        )
        D_s_kpc = self.angular_diameter_distance_to_earth_in_kpc_from(
            redshift=redshift_1, xp=xp
        )
        D_ls_kpc = self.angular_diameter_distance_between_redshifts_in_kpc_from(
            redshift_0=redshift_0, redshift_1=redshift_1, xp=xp
        )

        # c^2 / (4 pi G) in Msun / kpc. The constants are combined as Python floats, because in SI units the
        # intermediate values overflow single precision.
        kpc_to_m = 3.085677581491367e19
        c = 299792458.0  # m/s
        G = 6.67430e-11  # m^3/(kg s^2)
        Msun = 1.98847e30  # kg

        prefactor = xp.asarray((c * c) / (4.0 * np.pi * G) * kpc_to_m / Msun)

        sigma = prefactor * D_s_kpc / (D_l_kpc * D_ls_kpc)

        return xp.where(D_ls_kpc == xp.asarray(0.0), xp.asarray(np.inf), sigma)

    def scaling_factor_between_redshifts_from(
        self,
        redshift_0: float,
        redshift_1: float,
        redshift_final: float,
        xp=np,
    ):
        """
        For strong lens systems with more than 2 planes, the deflection angles between different planes must be scaled
        by the angular diameter distances between the planes in order to properly perform multi-plane ray-tracing. This
        function computes the factor to scale deflections between `redshift_0` and `reshift_final`, to deflections between
        `redshift_0` and `redshift_1`.

        The second redshift should be strictly larger than the first. The scaling factor is unity when `redshift_1`
        is `redshift_final`, and 0 when `redshift_0` is equal to `redshift_1`.

        For a system with a first lens galaxy l0 at `redshift_0`, second lens galaxy l1 at `redshift_1` and final
        source galaxy at `redshift_final` this scaling factor is given by:

        (D_l0l1 * D_s) / (D_l1* D_l0s)

        The critical surface density for lensing, often written as $\\sigma_{cr}$, is given by:

        critical_surface_density = (c^2 * D_s) / (4 * pi * G * D_ls * D_l)

        D_l0l1 = Angular diameter distance of first lens redshift to second lens redshift.
        D_s = Angular diameter distance of source redshift to earth
        D_l1 = Angular diameter distance of second lens redshift to Earth.
        D_l0s = Angular diameter distance of first lens redshift to source redshift

        For systems with more planes this scaling factor is computed multiple times for the different redshift
        combinations and applied recursively when scaling the deflection angles.

        Parameters
        ----------
        redshift_0
            The redshift of the first strong lens galaxy (the first lens plane).
        redshift_1
            The redshift of the second strong lens galaxy (the second lens plane).
        redshift_final
            The redshift of the final source galaxy (the final source plane).
        """

        # D_l0l1 : between lens plane 0 and lens plane 1
        D_l0l1 = self.angular_diameter_distance_between_redshifts_in_kpc_from(
            redshift_0=redshift_0,
            redshift_1=redshift_1,
            xp=xp,
        )

        # D_s : observer to final source plane
        D_s = self.angular_diameter_distance_to_earth_in_kpc_from(
            redshift=redshift_final,
            xp=xp,
        )

        # D_l1 : observer to lens plane 1
        D_l1 = self.angular_diameter_distance_to_earth_in_kpc_from(
            redshift=redshift_1,
            xp=xp,
        )

        # D_l0s : between lens plane 0 and final source plane
        D_l0s = self.angular_diameter_distance_between_redshifts_in_kpc_from(
            redshift_0=redshift_0,
            redshift_1=redshift_final,
            xp=xp,
        )

        return (D_l0l1 * D_s) / (D_l1 * D_l0s)

    def velocity_dispersion_from(
        self, redshift_0: float, redshift_1: float, einstein_radius: float, xp=np
    ) -> float:
        """
        For a strong lens galaxy with an Einstein radius in arcseconds, the corresponding velocity dispersion of the
        lens galaxy can be computed (assuming an isothermal mass distribution).

        The velocity dispersion is given by:

        sigma_v = c * sqrt((R_Ein * D_s) / (4 * pi * D_l * D_ls))

        c = speed of light
        D_s = Angular diameter distance of source redshift to earth
        D_ls = Angular diameter distance of lens redshift to source redshift
        D_l = Angular diameter distance of lens redshift to earth

        Parameters
        ----------
        redshift_0
            The redshift of the first strong lens galaxy (the lens).
        redshift_1
            The redshift of the second strong lens galaxy (the source).
        """

        # Speed of light in km / s
        c_km_s = xp.asarray(299792.458)

        # Angular diameter distances in kpc
        D_l = self.angular_diameter_distance_to_earth_in_kpc_from(
            redshift=redshift_0, xp=xp
        )

        D_s = self.angular_diameter_distance_to_earth_in_kpc_from(
            redshift=redshift_1, xp=xp
        )

        D_ls = self.angular_diameter_distance_between_redshifts_in_kpc_from(
            redshift_0=redshift_0, redshift_1=redshift_1, xp=xp
        )

        # Convert Einstein radius to kpc
        kpc_per_arcsec = self.kpc_per_arcsec_from(redshift=redshift_0, xp=xp)
        R_ein_kpc = xp.asarray(einstein_radius) * kpc_per_arcsec

        # Velocity dispersion (km/s)
        sigma_v = c_km_s * xp.sqrt(
            (R_ein_kpc * D_s) / (xp.asarray(4.0) * xp.pi * D_l * D_ls)
        )

        return sigma_v


def _simpson_1d(y, x):
    """
    Composite Simpson's rule on an evenly spaced 1D grid of an odd number of samples.
    """
    h = (x[-1] - x[0]) / (x.shape[0] - 1)

    return (h / 3.0) * (y[0] + y[-1] + 4.0 * y[1:-1:2].sum() + 2.0 * y[2:-1:2].sum())


def _expansion_from(z, densities, xp=np):
    """
    The dimensionless Hubble parameter E(z) = H(z) / H0 of a flat universe.

    Parameters
    ----------
    z
        The redshift.
    densities
        The `(Om_total, Or0, Ode0, w0)` of `FlatLambdaCDM._densities_from`.
    """
    Om_total, Or0, Ode0, w0 = densities
    zp1 = 1.0 + z

    return xp.sqrt(
        Om_total * zp1**3 + Or0 * zp1**4 + Ode0 * zp1 ** (3.0 * (1.0 + w0))
    )


def _angular_diameter_distance_kpc_from(z1, z2, n_steps, H0, densities, xp=np):
    z1 = xp.asarray(z1)
    z2 = xp.asarray(z2)

    z_grid = xp.linspace(z1, z2, n_steps)
    integral = _simpson_1d(1.0 / _expansion_from(z_grid, densities, xp=xp), z_grid)

    comoving_distance_mpc = (299792.458 / H0) * integral
    distance_kpc = comoving_distance_mpc / (1.0 + z2) * 1.0e3

    return xp.where(z1 == z2, 0.0, distance_kpc)


@lru_cache(maxsize=4096)
def _angular_diameter_distance_kpc_cached_from(z1, z2, n_steps, H0, densities):
    """
    The NumPy distance, cached by the redshifts and by every parameter which sets it. A cosmology whose parameters are
    changed after it is made therefore never reads a distance of its old parameters, and separate cosmologies of equal
    parameters share their distances.
    """
    return float(
        _angular_diameter_distance_kpc_from(z1, z2, n_steps, H0, densities)
    )


class FlatLambdaCDM(LensingCosmology):
    def __init__(
        self,
        H0: float = 67.66,
        Om0: float = 0.30966,
        Tcmb0: float = 2.7255,
        Neff: float = 3.046,
        m_nu: float = 0.06,
        Ob0: float = 0.04897,
        sigma8: float = 0.8102,
        ns: float = 0.9665,
    ):
        """
        A JAX-compatible implementation of the FlatLambdaCDM cosmology model, which allows it to be used for
        modeling such that the cosmological parameters are free parameters which can be fitted for.

        This is a custom implementation designed to work with both NumPy and JAX backends, enabling automatic
        differentiation and GPU acceleration when needed. The interface and parameter naming conventions follow
        the astropy `FlatLambdaCDM` class for compatibility.

        The class inherits from `LensingCosmology`, which provides additional functionality for calculating
        lensing specific quantities in the cosmology.

        Every parameter which is not input has its `Planck18` value, including the neutrino mass: input `m_nu=0.0` for
        a universe without massive neutrinos.

        Parameters
        ----------
        H0
            The Hubble constant at z=0.
        Om0
            The density of baryons and cold dark matter at z=0, which does not include that of the massive neutrinos.
        Tcmb0
            The CMB temperature at z=0.
        Neff
            The effective number of neutrinos.
        m_nu
            The sum of the neutrino masses in eV, all of which is in one massive species. A list gives the mass of each
            species instead. This differs from astropy, where a single value is the mass of every species.
        Ob0
            The baryon density at z=0. Only the mass-concentration relations and halo mass functions depend on it.
        sigma8
            The amplitude of the matter power spectrum on scales of 8 Mpc/h at z=0. As `Ob0`, distances do not depend
            on it.
        ns
            The spectral index of the primordial power spectrum. As `Ob0`, distances do not depend on it.
        """
        self.H0 = H0
        self.Om0 = Om0
        self.Tcmb0 = Tcmb0
        self.Neff = Neff
        self.m_nu = m_nu
        self.Ob0 = Ob0
        self.sigma8 = sigma8
        self.ns = ns

        # Make ΛCDM a special case of wCDM
        self.w0 = -1.0

    @property
    def h(self) -> float:
        """
        The Hubble constant in units of 100 km/s/Mpc.
        """
        return self.H0 / 100.0

    def _neutrino_mass_and_massive_species_from(self, xp=np):
        """
        The sum of the neutrino masses in eV and the number of species which have mass.
        """
        if isinstance(self.m_nu, (list, tuple, np.ndarray)):
            m_nu = xp.asarray(self.m_nu)
            return xp.sum(m_nu), xp.sum(m_nu > 0.0)

        return self.m_nu, xp.where(xp.asarray(self.m_nu) > 0.0, 1.0, 0.0)

    def Om0_total_from(self, xp=np):
        """
        The total matter density at z=0, including the massive neutrinos.

        This is the matter density of the halo mass functions and mass-concentration relations, and of packages (e.g.
        colossus) which do not separate the neutrinos.
        """
        m_nu, _ = self._neutrino_mass_and_massive_species_from(xp=xp)

        return self.Om0 + m_nu / 93.14 / self.h**2

    def _densities_from(self, xp=np):
        """
        The densities at z=0 which set the expansion of the universe, and the dark energy equation of state:
        `(Om_total, Or0, Ode0, w0)`.

        The massive neutrinos are approximated as matter. Their species are removed from `Neff`, the rest of which is
        radiation. The dark energy density follows from the universe being flat.
        """
        _, massive_species = self._neutrino_mass_and_massive_species_from(xp=xp)

        Om_total = self.Om0_total_from(xp=xp)

        Ogamma0 = 2.469e-5 * (self.Tcmb0 / 2.7255) ** 4 / self.h**2
        Neff_massless = xp.maximum(xp.asarray(self.Neff) - massive_species, 0.0)
        Or0 = Ogamma0 * (1.0 + 0.2271 * Neff_massless)

        return Om_total, Or0, 1.0 - Om_total - Or0, self.w0

    def angular_diameter_distance_kpc_z1z2(
        self,
        z1: float,
        z2: float,
        n_steps: int = 8193,  # odd by default
        xp=np,
    ):
        """
        D_A(z1,z2) in kpc for flat wCDM using Simpson's rule.

        Includes:
        - photons via Tcmb0
        - neutrinos split into:
            * massive part from m_nu (approx matter-like today)
            * massless part from Neff, with the number of massive species subtracted to avoid double-counting

        Notes:
        - Flat universe: Omega_k = 0
        - Dark energy equation of state constant w0

        The NumPy values are cached (see `_angular_diameter_distance_kpc_cached_from`). The JAX path uses the same
        cached value if the redshifts and the cosmology are plain numbers, as they are in most lens models. The
        integral would otherwise be a part of the compiled likelihood and evaluated again on every call, because
        `autonerves` switches off XLA's constant folding. Traced redshifts or parameters are integrated in JAX.
        """
        # Ensure odd number of samples for Simpson (safe: n_steps is a Python int)
        if (n_steps % 2) == 0:
            n_steps += 1

        if xp is np or self._is_concrete(z1, z2):
            return xp.asarray(
                _angular_diameter_distance_kpc_cached_from(
                    float(z1),
                    float(z2),
                    n_steps,
                    float(self.H0),
                    tuple(float(density) for density in self._densities_from(xp=np)),
                )
            )[()]

        return _angular_diameter_distance_kpc_from(
            z1, z2, n_steps, self.H0, self._densities_from(xp=xp), xp=xp
        )

    def _is_concrete(self, *redshifts) -> bool:
        """
        Whether the redshifts and every parameter which sets a distance are plain numbers, not JAX arrays.
        """
        m_nu = (
            self.m_nu
            if isinstance(self.m_nu, (list, tuple, np.ndarray))
            else (self.m_nu,)
        )

        return all(
            isinstance(value, (int, float, np.number))
            for value in (
                *redshifts,
                self.H0,
                self.Om0,
                self.Tcmb0,
                self.Neff,
                self.w0,
                *m_nu,
            )
        )

    def E(self, z: float, xp=np):
        """
        Dimensionless Hubble parameter E(z) = H(z) / H0.

        JAX/NumPy compatible via `xp` (pass `jax.numpy` as xp).

        Its photons, neutrinos and dark energy are described in `_densities_from`.
        """
        return _expansion_from(xp.asarray(z), self._densities_from(xp=xp), xp=xp)

    def Om(self, z: float, xp=np):
        """
        Matter density parameter at redshift z: Omega_m(z).

        JAX / NumPy compatible via `xp`.

        For flat models using your E(z):
            Om(z) = Om0 (1+z)^3 / E(z)^2
        """
        z = xp.asarray(z)
        zp1 = xp.asarray(1.0) + z

        Ez = self.E(z, xp=xp)
        return xp.asarray(self.Om0) * zp1**3 / (Ez * Ez)


class FlatwCDM(FlatLambdaCDM):
    def __init__(
        self,
        H0: float = 67.66,
        Om0: float = 0.30966,
        w0: float = -1.0,
        Tcmb0: float = 2.7255,
        Neff: float = 3.046,
        m_nu: float = 0.06,
        Ob0: float = 0.04897,
        sigma8: float = 0.8102,
        ns: float = 0.9665,
    ):
        """
        A flat universe whose dark energy has the constant equation of state `w0`, which is `FlatLambdaCDM` for -1.

        The mass-concentration relation `Ludlow16` assumes a cosmological constant, so it does not depend on `w0`.

        Parameters
        ----------
        H0
            The Hubble constant at z=0.
        Om0
            The density of baryons and cold dark matter at z=0, which does not include that of the massive neutrinos.
        w0
            The ratio of the pressure of the dark energy to its density.
        Tcmb0
            The CMB temperature at z=0.
        Neff
            The effective number of neutrinos.
        m_nu
            The sum of the neutrino masses in eV (see `FlatLambdaCDM`).
        Ob0
            The baryon density at z=0.
        sigma8
            The amplitude of the matter power spectrum on scales of 8 Mpc/h at z=0.
        ns
            The spectral index of the primordial power spectrum.
        """
        super().__init__(
            H0=H0,
            Om0=Om0,
            Tcmb0=Tcmb0,
            Neff=Neff,
            m_nu=m_nu,
            Ob0=Ob0,
            sigma8=sigma8,
            ns=ns,
        )

        self.w0 = w0


class Planck18(FlatLambdaCDM):
    def __init__(
        self,
        H0: _Preset = 67.66,
        Om0: _Preset = 0.30966,
        Tcmb0: _Preset = 2.7255,
        Neff: _Preset = 3.046,
        m_nu: _Preset = 0.06,
        Ob0: _Preset = 0.04897,
        sigma8: _Preset = 0.8102,
        ns: _Preset = 0.9665,
    ):
        """
        The Planck 2018 flat ΛCDM cosmology, the default of **PyAutoGalaxy** and **PyAutoLens**.

        The parameters are those of Planck Collaboration VI (2020), Table 2 (TT, TE, EE + lowE + lensing + BAO), and
        match the `astropy.cosmology.Planck18` cosmology object. Any of them can be replaced, or made a free parameter
        of a model. They are described in `FlatLambdaCDM`.
        """
        super().__init__(
            H0=H0,
            Om0=Om0,
            Tcmb0=Tcmb0,
            Neff=Neff,
            m_nu=m_nu,
            Ob0=Ob0,
            sigma8=sigma8,
            ns=ns,
        )


class Planck15(FlatLambdaCDM):
    def __init__(
        self,
        H0: _Preset = 67.74,
        Om0: _Preset = 0.3075,
        Tcmb0: _Preset = 2.7255,
        Neff: _Preset = 3.046,
        m_nu: _Preset = 0.06,
        Ob0: _Preset = 0.0486,
        sigma8: _Preset = 0.8159,
        ns: _Preset = 0.9667,
    ):
        """
        The Planck 2015 flat ΛCDM cosmology, the default of **PyAutoGalaxy** and **PyAutoLens** before `Planck18`.

        The parameters are those of Planck Collaboration XIII (2016), Table 4 (TT, TE, EE + lowP + lensing + ext), and
        match the `astropy.cosmology.Planck15` cosmology object. Any of them can be replaced, or made a free parameter
        of a model. They are described in `FlatLambdaCDM`.
        """
        super().__init__(
            H0=H0,
            Om0=Om0,
            Tcmb0=Tcmb0,
            Neff=Neff,
            m_nu=m_nu,
            Ob0=Ob0,
            sigma8=sigma8,
            ns=ns,
        )


def default_cosmology() -> LensingCosmology:
    """
    The cosmology of every object which needs one and is not given one.

    It is made anew on every call, so changing the parameters of one object's cosmology does not change another's.
    """
    return Planck18()


@lru_cache(maxsize=None)
def _has_same_methods(cls_0, cls_1) -> bool:
    """
    Whether neither of two cosmology classes overrides a method of the other. `Planck18` does not differ from
    `FlatLambdaCDM`.
    """

    def methods_from(cls):
        attributes = {
            name: getattr(cls, name) for name in dir(cls) if not name.startswith("__")
        }
        return {
            name: value
            for name, value in attributes.items()
            if callable(value) or isinstance(value, property)
        }

    methods_0 = methods_from(cls_0)
    methods_1 = methods_from(cls_1)

    return all(
        methods_0[name] is methods_1[name] for name in methods_0.keys() & methods_1
    )


def is_same_cosmology(cosmology_0: LensingCosmology, cosmology_1: LensingCosmology):
    """
    Whether two cosmologies give the same distances and densities: they have equal parameters and compute them with
    the same methods, whatever their classes are called.

    It is False if a parameter is traced by JAX, whose value is not known, unless they are the same object.
    """
    if cosmology_0 is cosmology_1:
        return True

    def parameters_from(cosmology):
        return {
            name: value
            for name, value in vars(cosmology).items()
            if not name.startswith("_") and name not in ("id", "label", "cls")
        }

    parameters_0 = parameters_from(cosmology_0)
    parameters_1 = parameters_from(cosmology_1)

    if parameters_0.keys() != parameters_1.keys() or is_traced(
        cosmology_0, cosmology_1
    ):
        return False

    return _has_same_methods(type(cosmology_0), type(cosmology_1)) and all(
        np.array_equal(value, parameters_1[name])
        for name, value in parameters_0.items()
    )


def is_traced(*cosmologies) -> bool:
    """
    Whether any parameter of the cosmologies is being traced by JAX, for example because it is free in a model.
    """
    import sys

    jax = sys.modules.get("jax")

    return jax is not None and any(
        isinstance(value, jax.core.Tracer)
        for cosmology in cosmologies
        for value in vars(cosmology).values()
    )
