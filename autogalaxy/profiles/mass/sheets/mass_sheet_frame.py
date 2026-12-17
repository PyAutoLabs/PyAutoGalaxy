import inspect

import numpy as np
from typing import List

import autoarray as aa

from autogalaxy import exc
from autogalaxy.profiles.mass.abstract import profile_sum
from autogalaxy.profiles.mass.abstract.abstract import MassProfile
from autogalaxy.profiles.mass.aperture import (
    ring_mass_and_convergence_from,
    ring_mass_from,
)
from autogalaxy.profiles.mass.sheets.mass_sheet import MassSheet

# The smallest lambda_0 the frame uses. It keeps 1 / lambda_0 finite for mass whose convergence
# barely falls with radius, which is the mass a sheet describes almost completely.
LAMBDA0_MIN = 0.02


# The parameters a mass profile's deflections are proportional to.
AMPLITUDE_NAMES = ("kappa_s", "mass_to_light_ratio")


def scaled_profile_from(profile: MassProfile, factor: float) -> MassProfile:
    """
    A mass profile with `factor` times the mass of `profile`, as the standard profile of its shape.

    The standard profile is the nearest parent class (or the class itself) which takes `kappa_s` or
    `mass_to_light_ratio`. A `gNFWApertureMassSph`, for example, gives a `gNFWSph`, which has no
    `mass_ap` left at its value before the scaling.

    Parameters
    ----------
    profile
        The mass profile to scale.
    factor
        The factor its mass is multiplied by.
    """
    for cls in type(profile).__mro__:
        names = [
            name
            for name in inspect.signature(cls.__init__).parameters
            if name != "self"
        ]
        amplitudes = [name for name in AMPLITUDE_NAMES if name in names]

        if amplitudes:
            parameters = {name: getattr(profile, name) for name in names}
            parameters[amplitudes[0]] *= factor
            return cls(**parameters)

    raise exc.ProfileException(
        f"A {type(profile).__name__} cannot be converted to physical units on its own, because it "
        f"has no `kappa_s` or `mass_to_light_ratio` to scale. Use the `physical` property of the "
        f"MassSheetFrame, which is the physical lens as a single mass profile."
    )


class ProfileSum:
    """
    The summed deflections of a list of mass profiles, as the object that the ring helpers of
    `autogalaxy.profiles.mass.aperture` take.
    """

    def __init__(self, profile_list: List[MassProfile]):
        self.profile_list = profile_list

    def deflections_yx_2d_from(self, grid, xp=np):
        return profile_sum.deflections_yx_2d_sum_from(
            profile_list=self.profile_list, grid=grid, xp=xp
        )


class RescaledProfileSum(MassProfile):
    """
    A list of mass profiles whose summed lensing quantities are multiplied by an amplitude and
    to which a mass sheet about `centre` is added.

    This holds what `MassSheetFrame` and its physical lens share. They differ in the amplitude
    and the sheet, which each gives in `amplitude_and_sheet_from`, and in where `profile_list`
    comes from.
    """

    def amplitude_and_sheet_from(self, xp=np):
        """
        The factor which multiplies the summed profiles and the `MassSheet` added to the result
        (`None` for no sheet).
        """
        raise NotImplementedError

    def _rescaled_from(self, method: str, profile_sum_from, grid, xp=np):
        amplitude, sheet = self.amplitude_and_sheet_from(xp=xp)

        rescaled = amplitude * profile_sum_from(
            profile_list=self.profile_list, grid=grid, xp=xp
        )

        if sheet is None:
            return rescaled

        return rescaled + getattr(sheet, method)(grid=grid, xp=xp)

    def deflections_yx_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        The deflection angles of the rescaled profiles and the sheet.
        """
        return self._rescaled_from(
            method="deflections_yx_2d_from",
            profile_sum_from=profile_sum.deflections_yx_2d_sum_from,
            grid=grid,
            xp=xp,
        )

    def convergence_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        The convergence of the rescaled profiles and the sheet.
        """
        return self._rescaled_from(
            method="convergence_2d_from",
            profile_sum_from=profile_sum.convergence_2d_sum_from,
            grid=grid,
            xp=xp,
        )

    def potential_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        The lensing potential of the rescaled profiles and the sheet. The potential of the sheet
        is zero at `centre`.
        """
        return self._rescaled_from(
            method="potential_2d_from",
            profile_sum_from=profile_sum.potential_2d_sum_from,
            grid=grid,
            xp=xp,
        )

    def mass_angular_within_circle_from(self, radius: float, xp=np):
        """
        The projected mass inside a circle about `centre`, in angular units (arcsec^2).

        It comes from the deflection angles on the circle. The inherited method integrates
        `convergence_func`, a function of radius alone, which a sum of profiles with different
        ellipticities and centres does not have.

        Parameters
        ----------
        radius
            The radius of the circle in arc-seconds.
        """
        return ring_mass_from(mass_obj=self, radius=radius, centre=self.centre, xp=xp)

    def ellipticity_rescale(self, xp=np):
        """
        One, because `mass_angular_within_circle_from` is the mass inside a circle whatever the
        ellipticity of the profiles, so `average_convergence_of_1_radius` needs no correction.
        """
        return 1.0


class MassSheetFramePhysical(RescaledProfileSum):
    def __init__(self, frame: "MassSheetFrame"):
        """
        The physical lens that a `MassSheetFrame` describes, normally reached through its
        `physical` property.

        Its lensing quantities are `mass_scale` times those of the summed profiles of the frame,
        with no sheet. Any calculation which takes a mass profile can therefore be run on the
        physical lens: convergence, Einstein radius, mass inside a circle or time delays.

        Parameters
        ----------
        frame
            The mass-sheet frame whose physical lens this is.
        """
        super().__init__(centre=frame.centre, ell_comps=(0.0, 0.0))

        self.frame = frame

    @property
    def profile_list(self) -> List[MassProfile]:
        return self.frame.profile_list

    def amplitude_and_sheet_from(self, xp=np):
        _, mass_scale = self.frame.lambda0_and_mass_scale_from(xp=xp)

        return mass_scale, None


class MassSheetFrame(RescaledProfileSum):
    def __init__(
        self,
        profile_list: List[MassProfile],
        mass_offset: float = 0.0,
        theta_ap: float = 1.0,
    ):
        r"""
        A list of mass profiles, fitted after the mass-sheet transformation which makes their mean
        convergence on a ring zero.

        **What it is for.** Lensed images measure the mass near the Einstein radius well and its
        radial slope through small changes of the images. In ordinary units a change of slope also
        changes the size of the source plane, so the slope is correlated with the size and position
        of the source and with the external shear. A mass-sheet transformation changes the size of
        the source plane and leaves the images where they are. This profile applies the one which
        fixes that size, so that the source and the shear stay nearly the same when the shape of the
        mass changes.

        **The algebra.** With :math:`\boldsymbol{\alpha}` the summed deflections of `profile_list`,
        :math:`m_1` their projected mass inside the circle of radius `theta_ap` about the centre and
        :math:`\kappa_1` their mean convergence on it,

        .. math::

            \lambda_0 = \max\left(1 - \frac{\pi \theta_{\rm ap}^2}{m_1} \kappa_1, \; 0.02\right),
            \qquad
            s = \frac{\pi \theta_{\rm ap}^2}{m_1} (1 + \lambda_0 \, \delta),

        where :math:`s` is `mass_scale` and :math:`\delta` is `mass_offset`. The physical lens has
        deflections :math:`s \boldsymbol{\alpha}` and the frame has

        .. math::

            \boldsymbol{\alpha}' = \frac{s}{\lambda_0} \boldsymbol{\alpha}
            + \left(1 - \frac{1}{\lambda_0}\right) (\boldsymbol{\theta} - \boldsymbol{\theta}_{\rm c}),

        with the same change to the convergence and the potential. The frame has a mean convergence
        of :math:`1 + \delta` inside `theta_ap`, and zero mean convergence on the ring when
        :math:`\delta = 0`. Its Einstein radius is that of the physical lens.

        **What is free and what is fixed.** The overall amplitude of the profiles cancels, so
        `mass_offset` is the only parameter that sets the mass. To first order it is
        :math:`(\theta_{\rm E} / \theta_{\rm ap})^2 - 1`.

        - Fix one amplitude in `profile_list`, or the likelihood is flat along it. For a `PowerLaw`
          fix `einstein_radius` to 1. For stars and dark matter give a `SersicApertureMass` a
          `mass_ap` of :math:`1 - f_{\rm dm}` and a `gNFWApertureMassSph` a `mass_ap` of
          :math:`f_{\rm dm}`, with one prior for :math:`f_{\rm dm}`.
        - Every other parameter of the profiles is shape and can be free.
        - `theta_ap` is fixed, near the Einstein radius (from an earlier fit, or the arcs).
        - :math:`\lambda_0` depends only on the shape. For a circular power law it is
          :math:`(\gamma - 1) / 2`, so keep the prior on the slope above about 1.2, clear of the
          floor of 0.02.

        **Units outside the frame.** Everything else in the model is in frame units, the physical
        value divided by :math:`\lambda_0`: the external shear, the source plane (the size of the
        source and its position relative to the centre of the frame) and any other mass in the lens
        plane. Use wider priors for them, for example uniform from -0.6 to 0.6 for each component of
        the shear and from -3.0 to 3.0 arc-seconds for the centre of the source. The shear stays
        outside `profile_list`, where it would be multiplied by `mass_scale`. The magnification of
        the fitted lens is :math:`\lambda_0^2` times the physical one, which also applies to a cut in
        magnification such as the `magnification_threshold` of the PyAutoLens `PointSolver`: it removes
        images with physical magnifications up to :math:`1 / \lambda_0^2` times the threshold. The threshold of a PyAutoLens
        `PositionsLH` is the exception: it is given in physical units, and converted there.

        **With a foreground shear.** The `shear_los` of a PyAutoLens `LineOfSightMinimalField` which
        also has a `shear_od` is not its physical value divided by :math:`\lambda_0`. The frame adds its
        sheet where light crosses the lens, which the foreground shear has distorted, so the physical
        shear is

        .. math::

            \gamma_{\rm LOS} = \frac{\lambda_0 \gamma'_{\rm LOS} + 2 (1 - \lambda_0) \gamma_{\rm od}}
            {1 + (1 - \lambda_0) |\gamma_{\rm od}|^2}

        for each component, where :math:`\gamma'_{\rm LOS}` is the fitted `shear_los`. The `shear_od`
        itself is the same in both units. The physical mass is also divided by the denominator.

        **Back to physical units.** `lambda0`, `mass_scale`, `m_ap_physical` and `physical` (the
        physical lens, as a mass profile) convert a result. The physical mass-to-light ratio or
        `kappa_s` of a profile in `profile_list` is its own value times `mass_scale`, and
        `physical_profile_list` has the profiles with that done. For stars and dark matter it gives
        the masses in solar masses::

            stars, halo = frame.physical_profile_list
            stars.stellar_mass_solar_masses(redshift_object=0.5, redshift_source=1.0)
            halo.mass_at_200_solar_masses(redshift_object=0.5, redshift_source=1.0)
            halo.concentration(redshift_profile=0.5, redshift_source=1.0)

        **How it differs from** :class:`MassSheet`. A `MassSheet` adds convergence to the lens, for
        example from mass along the line of sight, and its `kappa` is a parameter of the model. The
        sheet here is not extra mass: it is computed from the shape of the profiles and describes
        the same physical lens in other units. :math:`\lambda_0` is therefore not the internal
        mass-sheet parameter of time-delay cosmography, and the frame adds no such freedom. Model
        external convergence with a `MassSheet`, or correct for it by :math:`1 - \kappa_{\rm ext}`.

        **Time delays** must be computed from `physical`, with the shear and the source position in
        physical units. Those computed from the frame are :math:`1 / \lambda_0` too large.

        **Light.** A galaxy finds light profiles among its own attributes only, so a light and mass
        profile in `profile_list` gives it no light. Give the galaxy a separate light profile with
        the same parameters.

        **Where to put it.** Make the frame an attribute of a galaxy or a `MassField`. PyAutoLens does
        not find a frame inside the `profile_list` of another profile, and then treats the source
        plane as physical.

        The frame has not been tested with a pixelized source, in a point-source fit, with more than
        one lens plane or with free lens light.

        Parameters
        ----------
        profile_list
            The mass profiles, in any overall normalisation. The centre of the first is the centre
            of the frame.
        mass_offset
            The mean convergence of the frame inside `theta_ap`, minus one.
        theta_ap
            The radius in arc-seconds of the circular aperture, a fixed value which is normally near
            the Einstein radius of the lens.
        """
        if len(profile_list) == 0:
            raise exc.ProfileException(
                "A MassSheetFrame needs at least one mass profile, but its profile_list is empty."
            )

        super().__init__(centre=profile_list[0].centre, ell_comps=(0.0, 0.0))

        self.profile_list = profile_list
        self.mass_offset = mass_offset
        self.theta_ap = theta_ap

    def lambda0_and_mass_scale_from(self, xp=np):
        """
        The factor `lambda0` between physical and frame units, and the factor `mass_scale` between
        the profiles as given and the physical lens.

        Both follow from one call to the deflections, on three rings at `theta_ap`. They are not
        computed in the constructor because a model cannot tell it whether to use NumPy or JAX.
        Under JAX call this method with `xp=jax.numpy`; the properties `lambda0`, `mass_scale` and
        `m_ap_physical` are its NumPy values.

        Parameters
        ----------
        xp
            The array module (`numpy` or `jax.numpy`).
        """
        mass, convergence = ring_mass_and_convergence_from(
            mass_obj=ProfileSum(profile_list=self.profile_list),
            radius=self.theta_ap,
            centre=self.centre,
            xp=xp,
        )

        nominal = np.pi * self.theta_ap**2 / mass
        lambda0 = xp.maximum(1.0 - nominal * convergence, LAMBDA0_MIN)

        return lambda0, nominal * (1.0 + lambda0 * self.mass_offset)

    def m_ap_physical_from(self, xp=np):
        """
        The projected mass of the physical lens inside `theta_ap`, in angular units (arcsec^2).

        Parameters
        ----------
        xp
            The array module (`numpy` or `jax.numpy`).
        """
        lambda0, _ = self.lambda0_and_mass_scale_from(xp=xp)

        return np.pi * self.theta_ap**2 * (1.0 + lambda0 * self.mass_offset)

    @property
    def lambda0(self) -> float:
        """
        The factor which takes frame units to physical units (the shear, and lengths in the source
        plane). The shear needs another term if the lens has a foreground shear (see the class).
        """
        return self.lambda0_and_mass_scale_from()[0]

    @property
    def mass_scale(self) -> float:
        """
        The factor which takes the profiles as given to the physical lens.
        """
        return self.lambda0_and_mass_scale_from()[1]

    @property
    def m_ap_physical(self) -> float:
        """
        The projected mass of the physical lens inside `theta_ap`, in angular units (arcsec^2).
        """
        return self.m_ap_physical_from()

    @property
    def physical(self) -> MassSheetFramePhysical:
        """
        The physical lens, a mass profile whose lensing quantities are `mass_scale` times those of
        the summed profiles.
        """
        return MassSheetFramePhysical(frame=self)

    @property
    def physical_profile_list(self) -> List[MassProfile]:
        """
        The profiles of `profile_list` in physical units, each as the standard profile of its shape
        with its `kappa_s` or `mass_to_light_ratio` multiplied by `mass_scale`.

        It is for converting the result of a fit, with NumPy. Their summed lensing quantities are
        those of `physical`.
        """
        mass_scale = self.mass_scale

        return [
            scaled_profile_from(profile=profile, factor=mass_scale)
            for profile in self.profile_list
        ]

    def amplitude_and_sheet_from(self, xp=np):
        lambda0, mass_scale = self.lambda0_and_mass_scale_from(xp=xp)

        return mass_scale / lambda0, MassSheet(
            centre=self.centre, kappa=1.0 - 1.0 / lambda0
        )
