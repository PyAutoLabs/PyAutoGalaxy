"""
Geometry profiles define the spatial geometry of light and mass profiles, including their centre coordinates and
elliptical orientation.

The `GeometryProfile`, `SphProfile` and `EllProfile` classes provide the base geometric transformations that all
light and mass profiles inherit, including translating a grid to the profile centre and rotating it to the
profile's position angle.
"""

import numpy as np

from typing import Optional, Tuple, Type

import autoarray as aa

from autogalaxy import convert
from autogalaxy.profiles import validate


class GeometryProfile:
    """
    An abstract geometry profile, which describes profiles with y and x centre Cartesian coordinates

    Parameters
    ----------
    centre
        The (y,x) arc-second coordinates of the profile centre.
    """

    def __init__(self, centre: Tuple[float, float] = (0.0, 0.0)):
        self.centre = centre

    def __init_subclass__(
        cls,
        fixed: Optional[dict] = None,
        defaults: Optional[dict] = None,
        init_from: Optional[Tuple[type, ...]] = None,
        signature_from: Optional[type] = None,
        after_init: Optional[type] = None,
        native_from=None,
        **kwargs,
    ):
        """
        Derive the constructor of a profile class declared with keywords on its class statement.

        For example `class SersicSph(Sersic, fixed={"ell_comps": (0.0, 0.0)})` gets a
        constructor with the signature of `Sersic` less `ell_comps`, which calls
        `Sersic.__init__` with `ell_comps=(0.0, 0.0)`. A class declared without any of
        these keywords is left unchanged. A profile parameterised by physical parameters
        declares `native_from`, the function converting them to its shape's native
        parameters (see `autogalaxy.profiles._derive.parameterised_init_from`).
        See `autogalaxy.profiles._derive`.
        """
        super().__init_subclass__(**kwargs)

        if native_from is not None:
            if any(
                keyword is not None
                for keyword in (fixed, defaults, init_from, signature_from, after_init)
            ):
                raise TypeError(
                    f"{cls.__qualname__} declares native_from with other derivation keywords."
                )

            from autogalaxy.profiles._derive import parameterised_init_from

            cls.__init__, cls.__derivation__ = parameterised_init_from(
                cls=cls, native_from=native_from
            )
            return

        if (
            fixed is None
            and defaults is None
            and init_from is None
            and signature_from is None
            and after_init is None
        ):
            return

        from autogalaxy.profiles._derive import derived_init_from

        cls.__init__, cls.__derivation__ = derived_init_from(
            cls=cls,
            fixed=fixed,
            defaults=defaults,
            init_from=init_from,
            signature_from=signature_from,
            after_init=after_init,
        )

    def __hash__(self):
        return id(self)

    def __repr__(self):
        return "{}\n{}".format(
            self.__class__.__name__,
            "\n".join(["{}: {}".format(k, v) for k, v in self.__dict__.items()]),
        )

    def __eq__(self, other):
        return self.__dict__ == other.__dict__

    def has(self, cls: Type) -> bool:
        """
        Returns `True` if any attribute of this profile is an instance of the input class `cls`, else `False`.

        Parameters
        ----------
        cls
            The class type to search for amongst the profile's attributes.

        Returns
        -------
        bool
            `True` if any attribute is an instance of `cls`, else `False`.
        """
        return aa.util.misc.has(values=self.__dict__.values(), cls=cls)

    def transformed_to_reference_frame_grid_from(self, grid, xp=np, **kwargs):
        """
        Transform a grid of (y,x) coordinates to the reference frame of the profile.

        Subclasses override this to perform a translation to the profile centre and, for elliptical profiles,
        a rotation to the profile's position angle.

        Parameters
        ----------
        grid
            The (y, x) coordinates in the original reference frame of the grid.
        """
        raise NotImplemented()

    def transformed_from_reference_frame_grid_from(self, grid, xp=np, **kwargs):
        """
        Transform a grid of (y,x) coordinates from the reference frame of the profile back to the original
        observer reference frame.

        Subclasses override this to reverse the translation to the profile centre and, for elliptical profiles,
        the rotation to the profile's position angle.

        Parameters
        ----------
        grid
            The (y, x) coordinates in the reference frame of the profile.
        """
        raise NotImplemented()


class SphProfile(GeometryProfile):
    """
    A spherical profile, which describes profiles with y and x centre Cartesian coordinates.

    Parameters
    ----------
    centre
        The (y,x) arc-second coordinates of the profile centre.
    """

    def __init__(self, centre: Tuple[float, float] = (0.0, 0.0)):
        super().__init__(centre=centre)

    @aa.decorators.to_array
    def radial_grid_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs) -> np.ndarray:
        """
        Convert a grid of (y, x) coordinates, to their radial distances from the profile
        centre (e.g. :math: r = sqrt(x**2 + y**2)).

        Parameters
        ----------
        grid
            The grid of (y, x) coordinates which are converted to radial distances.
        """
        return xp.sqrt(xp.add(xp.square(grid.array[:, 0]), xp.square(grid.array[:, 1])))

    def angle_to_profile_grid_from(
        self, grid_angles: np.ndarray, xp=np, **kwargs
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert a grid of angles, defined in degrees counter-clockwise from the positive x-axis, to a grid of
        angles between the input angles and the profile.

        Parameters
        ----------
        grid_angles
            The angle theta counter-clockwise from the positive x-axis to each coordinate in radians.
        """
        return xp.cos(grid_angles), xp.sin(grid_angles)

    @aa.decorators.to_grid
    def _cartesian_grid_via_radial_from(
        self,
        grid: aa.type.Grid2DLike,
        xp=np,
        radius: Optional[np.ndarray] = None,
        **kwargs,
    ) -> aa.type.Grid2DLike:
        """
        Convert a grid of (y,x) coordinates with their specified radial distances (e.g. :math: r = x**2 + y**2) to
        their original (y,x) Cartesian coordinates.

        Parameters
        ----------
        grid
            The (y, x) coordinates already translated to the reference frame of the profile.
        radius
            The circular radius of each coordinate from the profile center.
        """
        grid_angles = xp.arctan2(grid.array[:, 0], grid.array[:, 1])

        cos_theta, sin_theta = self.angle_to_profile_grid_from(
            grid_angles=grid_angles, xp=xp, **kwargs
        )

        return xp.multiply(radius[:, None], xp.vstack((sin_theta, cos_theta)).T)

    @staticmethod
    def _radii_from_squared(radii_squared, xp=np):
        """
        The square root of the squared radii, whose first JAX derivative is zero and not NaN at the profile centre.

        The derivative of ``sqrt`` is infinite at zero, and the chain rule multiplies it by the zero derivative of
        the square, which gives NaN. The derivative is therefore written out, with a value of zero at the centre. The
        value is the square root itself for both NumPy and JAX.

        Second derivatives with respect to the centre, for example from ``jax.hessian``, are NaN if a coordinate is
        exactly there. They cannot be computed through the radius, and a constant as the derivative at the centre
        would give a finite number which misses the curvature of that coordinate. The derivative there is therefore
        the square root, which is zero but whose own derivative is not finite.

        Parameters
        ----------
        radii_squared
            The square of the radius of every coordinate, which is exactly zero at the profile centre.
        """
        if xp is np:
            return np.sqrt(radii_squared)

        import jax

        @jax.custom_jvp
        def radii_from(squared):
            return xp.sqrt(squared)

        @radii_from.defjvp
        def radii_jvp_from(primals, tangents):
            (squared,), (squared_dot,) = primals, tangents

            is_centre = squared == 0.0
            derivative = xp.where(
                is_centre,
                xp.sqrt(xp.where(is_centre, squared, 1.0)),
                0.5 / xp.sqrt(xp.where(is_centre, 1.0, squared)),
            )
            return radii_from(squared), derivative * squared_dot

        return radii_from(radii_squared)

    def _safe_radial_grid_from(self, grid: aa.type.Grid2DLike, xp=np):
        """
        Return the radial distance of each (y,x) coordinate from the profile centre twice: as the
        radius ``r`` (exactly zero at the centre) and as ``r_safe``, which is ``r`` everywhere
        except at the centre, where it is 1.

        ``sqrt`` and ``arctan2`` have NaN JAX gradients at r = 0, and a ``where`` that only hides
        the value does not stop them (the masked branch's cotangent is zero, but zero times an
        infinite partial derivative is NaN). Evaluating the square root on a safe input first and
        then selecting (a double-``where``) keeps the value and the gradient finite at the centre.
        Use ``r`` as the input of the radial deflection and ``r_safe`` to divide by, as in
        ``_cartesian_grid_via_radial_safe_from``.

        Parameters
        ----------
        grid
            The (y, x) coordinates already translated to the reference frame of the profile.
        """
        r_squared = grid.array[:, 0] ** 2 + grid.array[:, 1] ** 2
        is_centre = r_squared == 0.0
        r_safe = xp.sqrt(xp.where(is_centre, 1.0, r_squared))
        return xp.where(is_centre, 0.0, r_safe), r_safe

    @aa.decorators.to_grid
    def _cartesian_grid_via_radial_safe_from(
        self,
        grid: aa.type.Grid2DLike,
        xp=np,
        radius: Optional[np.ndarray] = None,
        radius_safe: Optional[np.ndarray] = None,
        **kwargs,
    ) -> aa.type.Grid2DLike:
        """
        The (y,x) Cartesian vectors of length ``radius`` pointing along each coordinate's direction
        from the profile centre, for a spherical profile (no rotation).

        The direction is taken as ``grid / radius_safe`` (``radius_safe`` from
        ``_safe_radial_grid_from``) instead of through ``arctan2``, so a coordinate exactly on the
        centre gets the zero vector with a finite JAX gradient. Elsewhere it equals
        ``_cartesian_grid_via_radial_from`` to round-off.

        Parameters
        ----------
        grid
            The (y, x) coordinates already translated to the reference frame of the profile.
        radius
            The length of each vector (e.g. the radial deflection), finite at the centre.
        radius_safe
            The radial distance of each coordinate, with the centre replaced by 1.
        """
        return xp.multiply(radius[:, None], grid.array / radius_safe[:, None])

    @aa.decorators.to_grid
    def transformed_to_reference_frame_grid_from(self, grid, xp=np, **kwargs):
        """
        Transform a grid of (y,x) coordinates to the reference frame of the profile.

        This performs a translation to the profile's `centre`.

        Parameters
        ----------
        grid
            The (y, x) coordinates in the original reference frame of the grid.
        """
        return xp.subtract(grid.array, xp.array(self.centre))

    @aa.decorators.to_grid
    def transformed_from_reference_frame_grid_from(self, grid, xp=np, **kwargs):
        """
        Transform a grid of (y,x) coordinates from the reference frame of the profile to the original observer
        reference frame.

        This performs a translation from the profile's `centre`.

        Parameters
        ----------
        grid
            The (y, x) coordinates in the reference frame of the profile.
        """
        return xp.add(grid.array, xp.array(self.centre))


class EllProfile(SphProfile):
    # How the sampled elliptical components are read: as an axis ratio and a
    # position angle (PyAutoFit's latent-parameter protocol; inherited by
    # every light and mass profile, and extended by the multipole classes).
    latent_parameters = {("ell_comps_0", "ell_comps_1"): convert.axis_ratio_angle_dict_from}

    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        ell_comps: Tuple[float, float] = (0.0, 0.0),
    ):
        r"""
        An elliptical profile, which describes the geometry of profiles defined by an ellipse.

        The elliptical components (`ell_comps`) of this profile are used to define the `axis_ratio` (q)
        and `angle` (\phi) :

        :math: \phi = (180/\pi) * arctan2(e_y / e_x) / 2
        :math: f = sqrt(e_y^2 + e_x^2)
        :math: q = (1 - f) / (1 + f)

        Where:

        e_y = y elliptical component = `ell_comps[0]`
        e_x = x elliptical component = `ell_comps[1]`
        q = axis_ratio (major_axis / minor_axis)

        This means that given an axis-ratio and angle the elliptical components can be computed as:

        :math: f = (1 - q) / (1 + q)
        :math: e_y = f * sin(2*\phi)
        :math: e_x = f * cos(2*\phi)

        For an input (y,x) grid of Cartesian coordinates this is used to compute the elliptical coordinates of a
        profile:

        .. math:: \\xi = q^{0.5} * ((y-y_c^2 + x-x_c^2 / q^2)^{0.5}

        Where:

        y_c = profile y centre = `centre[0]`
        x_c = profile x centre = `centre[1]`

        The majority of elliptical profiles use \\xi to compute their image.

        Parameters
        ----------
        centre
            The (y,x) arc-second coordinates of the profile centre.
        ell_comps
            The first and second elliptical components of the profile.
        """
        super().__init__(centre=centre)

        validate.validate_ell_comps(ell_comps=ell_comps)
        self.ell_comps = ell_comps

    # The projectable form of the constraint below, read by PyAutoFit's
    # `ClipperPriorBoxJoint` (see `autofit.mapper.prior_model.constraint`).
    # `__model_constraint__` MEASURES how far outside the disk a profile sits;
    # this states the disk itself, which is what a search needs to put a lane
    # back inside it.
    #
    # The radius is the CLAMP (0.999), not the guard's 1.0 and not `1 - margin`
    # for any small margin. Between 0.999 and 1.0 the conversion to an axis
    # ratio saturates, so the likelihood is flat in the radial direction and a
    # gradient lane projected into that annulus has nothing to climb back out
    # on -- it would be moved from a region the model rejects into one the
    # optimizer cannot leave. Projecting onto the clamp puts the lane exactly at
    # the edge of the region where the radial gradient is alive again.
    __model_ball_constraints__ = ((("ell_comps",), convert.ELL_COMPS_MAGNITUDE_CLAMP),)

    def __model_constraint__(self, xp=np):
        """
        How far beyond the ellipticity clamp this profile's `ell_comps` sit.

        Zero inside the valid region, growing with the distance outside it. This
        is the traced counterpart of the `validate_ell_comps` guard called in
        `__init__` above: that guard states the same geometry but signals by
        raising, which works only for concrete scalars — under a JAX trace the
        condition is a tracer and a `raise` is impossible, so it returns early
        (`validate.py:153-154`). PyAutoFit consumes this on the traced path
        instead, to count multi-start lanes trapped where the clamp has removed
        the radial gradient.

        Two thresholds are in play and this one is deliberately the clamp's, not
        the guard's. The guard rejects magnitude >= 1.0, where the geometry stops
        meaning anything; the clamp saturates at 0.999, where the *gradient*
        dies. The annulus between them is reachable and is exactly where a
        gradient search sticks while still passing validation, so keying this to
        the guard's threshold would miss it.

        Returns a distance rather than a boolean so a future penalty term can use
        the value directly — it carries a usable gradient back toward the valid
        region, which a boolean would not.
        """
        magnitude = xp.sqrt(self.ell_comps[0] ** 2 + self.ell_comps[1] ** 2)
        return xp.maximum(magnitude - convert.ELL_COMPS_MAGNITUDE_CLAMP, 0.0)

    def __model_valid__(self, xp=np):
        """
        Whether the magnitude of this profile's `ell_comps` is below 1, the rule by which `validate_ell_comps`
        raises in `__init__`. It cannot raise under a JAX trace, so there PyAutoFit reads this instead and rejects
        the model, as a NumPy fit does. It is `False` for NaN, as the guard raises for it.

        A profile with another limit extends this method (see `autogalaxy.profiles.validate`).
        """
        return validate.is_valid_ell_comps(
            ell_comps=getattr(self, "ell_comps", None), xp=xp
        )

    def axis_ratio(self, xp=np) -> float:
        """
        The ratio of the minor-axis to major-axis (b/a) of the ellipse defined by profile (0.0 > q > 1.0).
        """
        return convert.axis_ratio_from(ell_comps=self.ell_comps, xp=xp)

    def angle(self, xp=np) -> float:
        """
        The position angle in degrees of the major-axis of the ellipse defined by profile, defined counter clockwise
        from the positive x-axis (0.0 > angle > 180.0).
        """
        return convert.angle_from(ell_comps=self.ell_comps, xp=xp)

    def angle_radians(self, xp=np) -> float:
        """
        The position angle in radians of the major-axis of the ellipse defined by profile, defined counter clockwise
        from the positive x-axis (0.0 > angle > 2pi).
        """
        return xp.radians(self.angle(xp))

    @property
    def _cos_angle(self) -> float:
        return self._cos_and_sin_to_x_axis()[0]

    @property
    def _sin_angle(self) -> float:
        return self._cos_and_sin_to_x_axis()[1]

    def _cos_and_sin_to_x_axis(self, xp=np, **kwargs):
        """
        Determine the sin and cosine of the angle between the profile's ellipse and the positive x-axis,
        counter-clockwise.
        """
        angle_radians = xp.radians(self.angle(xp))
        return xp.cos(angle_radians), xp.sin(angle_radians)

    def angle_to_profile_grid_from(self, grid_angles, xp=np, **kwargs):
        """
        The angle between each angle theta on the grid and the profile, in radians.

        Parameters
        ----------
        grid_angles
            The angle theta counter-clockwise from the positive x-axis to each coordinate in radians.
        """
        theta_coordinate_to_profile = xp.add(grid_angles, -self.angle_radians(xp=xp))
        return xp.cos(theta_coordinate_to_profile), xp.sin(theta_coordinate_to_profile)

    @aa.decorators.to_grid
    def rotated_grid_from_reference_frame_from(
        self, grid, xp=np, angle: Optional[float] = None, **kwargs
    ):
        """
        Rotate a grid of (y,x) coordinates which have been transformed to the elliptical reference frame of a profile
        back to the original unrotated coordinate grid reference frame.

        Note that unlike the method `transformed_from_reference_frame_grid_from` the coordinates are not
        translated back to the profile's original centre.

        This routine is used after computing deflection angles in the reference frame of the profile, so that the
        deflection angles can be re-rotated to the frame of the original coordinates before performing ray-tracing.

        Parameters
        ----------
        grid
            The (y, x) coordinates in the reference frame of an elliptical profile.
        angle
            Manually input an angle which is used instead of the profile's `angle` attribute. This is used in
            certain circumstances where the angle applied is different to the profile's `angle` attribute, for
            example weak lensing rotations which are typically twice that profile's `angle` attribute.
        """

        if angle is None:
            angle = self.angle(xp)

        return aa.util.geometry.transform_grid_2d_from_reference_frame(
            grid_2d=grid, centre=(0.0, 0.0), angle=angle, xp=xp
        )

    @aa.decorators.to_array
    def elliptical_radii_grid_from(
        self, grid: aa.type.Grid2DLike, xp=np, **kwargs
    ) -> np.ndarray:
        """
        Convert a grid of (y,x) coordinates to their elliptical radii values: :math: (x^2 + (y^2/q))^0.5

        Parameters
        ----------
        grid
            The (y, x) coordinates in the reference frame of the elliptical profile.
        """
        return self._radii_from_squared(
            xp.add(
                xp.square(grid.array[:, 1]),
                xp.square(xp.divide(grid.array[:, 0], self.axis_ratio(xp))),
            ),
            xp=xp,
        )

    @aa.decorators.to_array
    def eccentric_radii_grid_from(
        self, grid: aa.type.Grid2DLike, xp=np, **kwargs
    ) -> np.ndarray:
        """
        Convert a grid of (y,x) coordinates to an eccentric radius: :math: axis_ratio^0.5 (x^2 + (y^2/q))^0.5

        This is used in certain light profiles define their half-light radii as a circular radius.

        If the coordinates have not been transformed to the profile's geometry (e.g. translated to the
        profile `centre`), this is performed automatically.

        Parameters
        ----------
        grid
            The (y, x) coordinates in the reference frame of the elliptical profile.
        """

        grid_radii = self.elliptical_radii_grid_from(grid=grid, xp=xp, **kwargs)

        return xp.multiply(xp.sqrt(self.axis_ratio(xp)), grid_radii.array)

    @aa.decorators.to_grid
    def transformed_to_reference_frame_grid_from(
        self, grid: aa.type.Grid2DLike, xp=np, **kwargs
    ) -> np.ndarray:
        """
        Transform a grid of (y,x) coordinates to the reference frame of the profile.

        This includes a translation to the profile's `centre` and a rotation using its `angle`.

        Parameters
        ----------
        grid
            The (y, x) coordinates in the original reference frame of the grid.
        """
        if self.__class__.__name__.endswith("Sph"):
            return super().transformed_to_reference_frame_grid_from(grid=grid, xp=xp)
        return aa.util.geometry.transform_grid_2d_to_reference_frame(
            grid_2d=grid.array, centre=self.centre, angle=self.angle(xp), xp=xp
        )

    @aa.decorators.to_grid
    def transformed_from_reference_frame_grid_from(
        self, grid: aa.type.Grid2DLike, xp=np, **kwargs
    ) -> aa.type.Grid2DLike:
        """
        Transform a grid of (y,x) coordinates from the reference frame of the profile to the original observer
        reference frame.

        This includes a translation from the profile's `centre` and a rotation using its `angle`.

        Parameters
        ----------
        grid
            The (y, x) coordinates in the reference frame of the profile.
        """
        if self.__class__.__name__.endswith("Sph"):
            return super().transformed_from_reference_frame_grid_from(grid=grid, xp=xp)

        return aa.util.geometry.transform_grid_2d_from_reference_frame(
            grid_2d=grid.array, centre=self.centre, angle=self.angle(xp), xp=xp
        )

    def _eta_u(self, u, coordinates):
        return np.sqrt(
            (
                u
                * (
                    (coordinates[1] ** 2)
                    + (coordinates[0] ** 2 / (1 - (1 - self.axis_ratio(xp) ** 2) * u))
                )
            )
        )
