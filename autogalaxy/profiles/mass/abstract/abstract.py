"""
Abstract base class for all mass profiles in **PyAutoGalaxy** and **PyAutoLens**.

A mass profile describes the projected mass distribution of a galaxy and exposes three fundamental lensing
quantities:

- `deflections_yx_2d_from` — the deflection angles α(θ) that describe how light rays are bent.
- `convergence_2d_from` — the dimensionless surface mass density κ(θ) = Σ(θ) / Σ_cr.
- `potential_2d_from` — the lensing (Shapiro) potential ψ(θ).

Every other lensing observable (shear, magnification, critical curves, Einstein radius, Fermat potential) can
be derived from these three quantities. See the `autogalaxy.operate.lens_calc` module for the `LensCalc` class
that derives these secondary quantities.
"""

import numpy as np
from typing import Tuple

import autoarray as aa

from autogalaxy.cosmology.model import LensingCosmology
from autogalaxy.profiles.geometry_profiles import EllProfile


class MassProfile(EllProfile):
    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        ell_comps: Tuple[float, float] = (0.0, 0.0),
    ):
        """
        Abstract class for elliptical mass profiles.

        Parameters
        ----------
        centre
            The (y,x) arc-second coordinates of the profile centre.
        ell_comps
            The first and second ellipticity components of the elliptical coordinate system.
        """
        super().__init__(centre=centre, ell_comps=ell_comps)

    @property
    def cosmology_in_use(self) -> LensingCosmology:
        """
        The cosmology of this profile: the one it was given, or that of the `Tracer` it is in, or that of
        `default_cosmology` (see `profiles.mass.abstract.cosmology`).
        """
        from autogalaxy.profiles.mass.abstract.cosmology import cosmology_in_use_from

        return cosmology_in_use_from(self)

    def mge_spec(self, quantity: str, xp=np):
        """
        How this profile's `quantity` is computed via a multi-Gaussian expansion (MGE): an
        `MGESpec` giving the Gaussian widths, their ellipticity convention and whether the
        3D density is decomposed.

        A profile that computes a quantity via the MGE overrides this method, and its
        public method (for example `potential_2d_from`) calls `_potential_2d_via_mge_from`.

        Parameters
        ----------
        quantity
            `"deflections"`, `"convergence"` or `"potential"`.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not compute its {quantity} via an MGE decomposition."
        )

    def _mge_decomposer(self):
        from autogalaxy.profiles.mass.abstract.mge import MGEDecomposer

        return MGEDecomposer(mass_profile=self)

    def deflections_2d_via_mge_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        The deflection angles of this profile via its MGE decomposition (see `mge_spec`).
        """
        spec = self.mge_spec("deflections", xp=xp)

        return self._mge_decomposer().deflections_2d_via_mge_from(
            grid=grid,
            xp=xp,
            sigma_log_list=spec.sigmas_from(xp=xp),
            ellipticity_convention=spec.ellipticity_convention,
            three_D=spec.three_D,
        )

    def _convergence_2d_via_mge_from(self, grid: aa.type.Grid2DLike, xp=np):
        """
        The convergence of this profile via its MGE decomposition (see `mge_spec`).

        Undecorated: the profile's public `convergence_2d_from` carries the decorators.
        """
        spec = self.mge_spec("convergence", xp=xp)

        return self._mge_decomposer().convergence_2d_via_mge_from(
            grid=grid,
            xp=xp,
            sigma_log_list=spec.sigmas_from(xp=xp),
            ellipticity_convention=spec.ellipticity_convention,
            three_D=spec.three_D,
        )

    def _potential_2d_via_mge_from(self, grid: aa.type.Grid2DLike, xp=np):
        """
        The lensing potential of this profile via its MGE decomposition (see `mge_spec`).

        Undecorated: the profile's public `potential_2d_from` carries the decorators.
        """
        spec = self.mge_spec("potential", xp=xp)

        return self._mge_decomposer().potential_2d_via_mge_from(
            grid=grid,
            xp=xp,
            sigma_log_list=spec.sigmas_from(xp=xp),
            ellipticity_convention=spec.ellipticity_convention,
            three_D=spec.three_D,
        )

    @staticmethod
    def radial_deflection_from(r, params, xp):
        raise NotImplementedError(
            "vmapped_deflections_from is not yet supported for this profile. "
            "Only spherical profiles with a radial_deflection_from "
            "implementation are currently supported. If you need this for "
            "your profile, please contact James "
            "(jnightingale2211@gmail.com) or open a GitHub issue."
        )

    # The radial parameters (everything after the centre) put into a masked-out slot of
    # `vmapped_deflections_from` before it is evaluated. They must lie inside the domain of
    # `radial_deflection_from`, so that a masked slot's deflection and its gradient are both
    # finite (and then exactly zero). `None` uses ones; a profile for which ones are not a
    # valid parameter set overrides this.
    vmapped_padding_params = None

    @classmethod
    def vmapped_deflections_from(cls, grid, params_batch, mask, xp=None):
        """
        Returns the summed deflections of a batch of spherical profiles of this class, for the
        JAX ray-tracing scan of the line-of-sight and subhalo substructure code.

        Parameters
        ----------
        grid
            The (y,x) coordinates, shape ``(n_grid, 2)``.
        params_batch
            The parameters of each slot, shape ``(n_slots, 2 + n_radial)``: the centre followed
            by the parameters ``radial_deflection_from`` takes.
        mask
            Which slots hold a real profile, shape ``(n_slots,)``. A masked-out slot contributes
            exactly zero to the deflections and to their gradients, whatever its parameters
            (callers pad such slots with zeros). Its parameters are swapped for
            ``vmapped_padding_params`` before evaluation, because a zero scale radius would give a
            NaN gradient that ``where`` alone does not stop: the masked branch's cotangent is zero,
            but zero times an infinite partial derivative is NaN.
        """
        import jax
        import jax.numpy as jnp

        if xp is None:
            xp = jnp

        n_radial = params_batch.shape[-1] - 2
        padding_radial = (
            xp.ones(n_radial)
            if cls.vmapped_padding_params is None
            else xp.asarray(cls.vmapped_padding_params, dtype=params_batch.dtype)
        )
        padding = xp.concatenate(
            [xp.zeros(2, dtype=params_batch.dtype), padding_radial.astype(params_batch.dtype)]
        )
        params_batch = xp.where(mask[:, None], params_batch, padding[None, :])

        def single(params):
            centred = grid - params[:2]
            r_squared = centred[:, 0] ** 2 + centred[:, 1] ** 2
            # A grid point exactly on a halo centre (r = 0): `sqrt` and `arctan2`
            # both have NaN gradients there. Evaluate them on a safe value and
            # take the direction from `centred / r`, which is zero at the centre,
            # so the deflection and its gradient stay finite.
            is_centre = r_squared == 0.0
            r_safe = xp.sqrt(xp.where(is_centre, 1.0, r_squared))
            r = xp.where(is_centre, 0.0, r_safe)
            defl_r = cls.radial_deflection_from(r, params[2:], xp)
            return defl_r[:, None] * (centred / r_safe[:, None])

        all_defl = jax.vmap(single)(params_batch)
        return xp.sum(xp.where(mask[:, None, None], all_defl, 0.0), axis=0)

    def deflections_yx_2d_from(self, grid):
        """
        Returns the 2D deflection angles of the mass profile from a 2D grid of Cartesian (y,x) coordinates.

        The deflection angle α(θ) at image-plane position θ describes how a light ray is bent by the
        gravitational field of the lens. The source-plane position β is then:

            β = θ − α(θ)

        Deflection angles are the single most important output of a mass profile — every other lensing quantity
        (convergence, shear, magnification, critical curves, caustics) can be derived from them.

        Parameters
        ----------
        grid
            The 2D (y, x) coordinates where the deflection angles are evaluated.

        Returns
        -------
        aa.VectorYX2D
            The (y, x) deflection angles at every coordinate on the input grid.
        """
        raise NotImplementedError

    def deflections_2d_via_potential_2d_from(self, grid):
        """
        Returns the 2D deflection angles of the mass profile by numerically differentiating the lensing
        potential on the input grid.

        This is a fallback implementation that computes deflection angles as the gradient of the potential via
        finite differences:

            α_y = ∂ψ/∂y,  α_x = ∂ψ/∂x

        Most concrete mass profiles override `deflections_yx_2d_from` with an analytic expression. This
        method is provided for cross-checking and for profiles where only the potential is known analytically.

        Parameters
        ----------
        grid
            The 2D (y, x) coordinates where the deflection angles are evaluated.

        Returns
        -------
        aa.Grid2D
            The (y, x) deflection angles at every coordinate on the input grid, computed via finite differences
            of the lensing potential.
        """
        potential = self.potential_2d_from(grid=grid)

        deflections_y_2d = np.gradient(
            potential.native.array, grid.native.array[:, 0, 0], axis=0
        )
        deflections_x_2d = np.gradient(
            potential.native.array, grid.native.array[0, :, 1], axis=1
        )

        return aa.Grid2D(
            values=np.stack((deflections_y_2d, deflections_x_2d), axis=-1),
            mask=grid.mask,
        )

    def convergence_2d_from(self, grid, xp=np):
        """
        Returns the 2D convergence of the mass profile from a 2D grid of Cartesian (y,x) coordinates.

        The convergence κ(θ) is the dimensionless surface mass density of the lens, defined as the projected
        surface mass density Σ(θ) divided by the critical surface mass density Σ_cr:

            κ(θ) = Σ(θ) / Σ_cr

        Physically, κ = 1 on the Einstein ring. Regions with κ > 1 produce multiple images.

        Parameters
        ----------
        grid
            The 2D (y, x) coordinates where the convergence is evaluated.

        Returns
        -------
        aa.Array2D
            The convergence κ(θ) at every coordinate on the input grid.
        """
        raise NotImplementedError

    def convergence_func(self, grid_radius: float, xp=np) -> float:
        """
        Returns the convergence of the mass profile as a function of the radial coordinate.

        This is used to integrate the convergence profile to compute enclosed masses and the Einstein radius.

        Parameters
        ----------
        grid_radius
            The radial distance from the profile centre at which the convergence is evaluated.

        Returns
        -------
        float
            The convergence at the input radial distance.
        """
        raise NotImplementedError

    def potential_2d_from(self, grid, xp=np, **kwargs):
        """
        Returns the 2D lensing potential of the mass profile from a 2D grid of Cartesian (y,x) coordinates.

        The lensing potential ψ(θ) is the gravitational (Shapiro) time-delay term. It quantifies how much the
        passage of light through the gravitational field delays its arrival relative to a straight-line path in
        empty space.

        The potential enters directly into the Fermat potential:

            φ(θ) = ½ |θ − β|²  −  ψ(θ)

        which governs time delays between multiple lensed images of the same source.

        Parameters
        ----------
        grid
            The 2D (y, x) coordinates where the lensing potential is evaluated.

        Returns
        -------
        aa.Array2D
            The lensing potential ψ(θ) at every coordinate on the input grid.
        """
        raise NotImplementedError

    def potential_func(self, u, y, x):
        """
        Returns the integrand of the lensing potential at a single point, used in numerical integration schemes
        for computing the potential from the mass profile's convergence.

        Parameters
        ----------
        u
            The integration variable.
        y
            The y-coordinate of the point at which the potential is evaluated.
        x
            The x-coordinate of the point at which the potential is evaluated.
        """
        raise NotImplementedError

    def mass_integral(self, x, xp=np):
        """
        Integrand used by `mass_angular_within_circle_from` to compute the total projected mass within a circle.

        This integrates 2π r κ(r) to give the enclosed convergence (dimensionless mass) at radius `x`.

        Parameters
        ----------
        x
            The radial coordinate at which the integrand is evaluated.
        """
        # `scipy.integrate.quad` feeds a Python float, but every `convergence_func` is written
        # for the 1D array of radii `convergence_2d_from` passes, and a 0-d radius breaks many of
        # them (NFW promotes it to a length-1 complex64 array, gNFW indexes `.shape[0]`,
        # Sersic / cored / dPIE trip autoarray's copy of a bare float). Feed a length-1 array and
        # coerce the single convergence value back to a float for `quad`.
        grid_radius = aa.ArrayIrregular(xp.asarray([x], dtype=float))
        convergence = self.convergence_func(grid_radius=grid_radius, xp=xp)
        return 2 * xp.pi * x * float(xp.asarray(convergence).reshape(-1)[0])

    @property
    def ellipticity_rescale(self):
        """
        A rescaling factor applied to account for the ellipticity of the mass profile when computing the
        Einstein radius from the average convergence equals unity criterion.

        For a spherical profile this is 1.0. Elliptical profiles return a factor that maps the elliptical
        enclosed mass to an equivalent circular Einstein radius.
        """
        return NotImplementedError()

    def mass_angular_within_circle_from(self, radius: float):
        """
        Integrate the mass profiles's convergence profile to compute the total mass within a circle of
        specified radius. This is centred on the mass profile.

        Parameters
        ----------
        radius : dim.Length
            The radius of the circle to compute the dimensionless mass within.
        """
        from scipy.integrate import quad

        return quad(self.mass_integral, a=0.0, b=radius)[0]

    def density_between_circular_annuli(
        self, inner_annuli_radius: float, outer_annuli_radius: float
    ):
        """
        Calculate the mass between two circular annuli and compute the density by dividing by the annuli surface
        area.

        The value returned by the mass integral is dimensionless, therefore the density between annuli is returned in \
        unit_label of inverse radius squared. A conversion factor can be specified to convert this to a physical value \
        (e.g. the critical surface mass density).

        Parameters
        ----------
        inner_annuli_radius
            The radius of the inner annulus outside of which the density are estimated.
        outer_annuli_radius
            The radius of the outer annulus inside of which the density is estimated.
        """
        annuli_area = (np.pi * outer_annuli_radius**2.0) - (
            np.pi * inner_annuli_radius**2.0
        )

        outer_mass = self.mass_angular_within_circle_from(radius=outer_annuli_radius)

        inner_mass = self.mass_angular_within_circle_from(radius=inner_annuli_radius)

        return (outer_mass - inner_mass) / annuli_area

    @property
    def average_convergence_of_1_radius(self):
        """
        The radius a critical curve forms for this mass profile, e.g. where the mean convergence is equal to 1.0.

        In case of ellipitical mass profiles, the 'average' critical curve is used, whereby the convergence is \
        rescaled into a circle using the axis ratio.

        This radius corresponds to the Einstein radius of the mass profile, and is a property of a number of \
        mass profiles below.
        """
        from scipy.optimize import root_scalar

        def func(radius):
            return (
                self.mass_angular_within_circle_from(radius=radius)
                - np.pi * radius**2.0
            )

        return self.ellipticity_rescale() * root_scalar(func, bracket=[1e-4, 1e4]).root

    def extract_attribute(self, cls, attr_name):
        """
        Returns an attribute of a class and its children profiles in the galaxy as a `ValueIrregular`
        or `Grid2DIrregular` object.

        For example, if a galaxy has two light profiles and we want the `LightProfile` axis-ratios, the following:

        `galaxy.extract_attribute(cls=LightProfile, name="axis_ratio"`

        would return:

        ArrayIrregular(values=[axis_ratio_0, axis_ratio_1])

        If a galaxy has three mass profiles and we want the `MassProfile` centres, the following:

        `galaxy.extract_attribute(cls=MassProfile, name="centres"`

         would return:

        GridIrregular2D(grid=[(centre_y_0, centre_x_0), (centre_y_1, centre_x_1), (centre_y_2, centre_x_2)])

        This is used for visualization, for example plotting the centres of all light profiles colored by their profile.
        """

        if isinstance(self, cls):
            if hasattr(self, attr_name):
                attribute = getattr(self, attr_name)

                if isinstance(attribute, float):
                    return aa.ArrayIrregular(values=[attribute])
                if isinstance(attribute, tuple):
                    return aa.Grid2DIrregular(values=[attribute])
