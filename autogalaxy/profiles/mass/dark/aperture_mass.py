import copy

import numpy as np
from typing import Tuple

import autoarray as aa

from autogalaxy.profiles.mass.abstract.backend import xp_from
from autogalaxy.profiles.mass.aperture import ring_mass_from
from autogalaxy.profiles.mass.dark.gnfw import gNFW, gNFWSph
from autogalaxy.profiles.mass.dark.nfw import NFW, NFWSph


def kappa_s_for_aperture_mass(
    shape, mass_ap, theta_ap, ell_comps=None, **shape_parameters
):
    r"""
    The `kappa_s` that gives a halo the projected mass `mass_ap` inside a circle of radius
    `theta_ap` about its centre.

    The projected mass inside a circle is :math:`m(\theta) = \pi \theta \alpha(\theta)`,
    where :math:`\alpha` is the mean radial deflection angle on the circle, and the deflections
    are linear in :math:`\kappa_s`, so

    .. math::

        \kappa_s = \frac{m_{\rm ap}}{\pi \theta_{\rm ap} \, \alpha_1(\theta_{\rm ap})}

    where :math:`\alpha_1` is that deflection angle for the same halo with :math:`\kappa_s = 1`.
    It is computed by the shape's own `deflections_yx_2d_from`, so the mass is exactly the
    one the deflection angles of the profile enclose, whatever approximation they use.

    One point of the circle gives the mean for a spherical halo. For an elliptical halo it is
    the mean of the 64 points of `ring_mass_from`, which is accurate to ~1e-12 at an axis
    ratio of 0.3, ~1e-9 at 0.2 and ~1e-7 at 0.1.

    Parameters
    ----------
    shape
        The class of the halo, whose constructor takes `kappa_s` and `shape_parameters`.
    mass_ap
        The projected mass of the halo inside the aperture, in arcsec^2.
    theta_ap
        The radius of the aperture in arc-seconds.
    ell_comps
        The elliptical components of an elliptical halo, None for a spherical one.
    shape_parameters
        The other parameters of the halo's shape.
    """
    if ell_comps is not None:
        xp = xp_from(mass_ap, theta_ap, *ell_comps, *shape_parameters.values())

        unit = shape(kappa_s=1.0, ell_comps=ell_comps, **shape_parameters)

        return mass_ap / ring_mass_from(mass_obj=unit, radius=theta_ap, xp=xp)

    xp = xp_from(mass_ap, theta_ap, *shape_parameters.values())

    deflections = shape(kappa_s=1.0, **shape_parameters).deflections_yx_2d_from(
        grid=aa.Grid2DIrregular(values=xp.asarray([[0.0, theta_ap]]), xp=xp), xp=xp
    )

    return mass_ap / (np.pi * theta_ap * deflections.array[0, 1])


def _gnfw_deflections_via_unit_kappa_s_from(profile, grid, xp=np, **kwargs):
    """
    The deflection angles of a gNFW normalised by an aperture mass, computed as `kappa_s` times
    those of the same halo with `kappa_s` of 1, from which `kappa_s` was normalised.

    The amplitudes of the gNFW's multi-Gaussian expansion are sums of large terms that
    cancel, so their rounding errors are ~1e-7 and change with `kappa_s`. Scaling the
    same expansion makes the aperture mass exact instead of accurate to ~1e-7. (A JAX
    likelihood in which the halo is fixed normalises it with NumPy and evaluates it with
    JAX, whose expansions differ by ~1e-7, so the mass is that accurate there.)
    """
    unit = copy.copy(profile)
    unit.kappa_s = 1.0

    return profile.kappa_s * gNFW.deflections_yx_2d_from(
        unit, grid=grid, xp=xp, **kwargs
    )


def _gnfw_native_from(
    mass_ap: float = 1.0,
    inner_slope: float = 1.0,
    scale_radius: float = 1.0,
    theta_ap: float = 1.0,
):
    """
    The gNFW `kappa_s`, `inner_slope` and `scale_radius` of a halo of projected mass `mass_ap`
    inside `theta_ap` (see `kappa_s_for_aperture_mass`).

    Parameters
    ----------
    mass_ap
        The projected mass of the halo inside the aperture in angular units (arcsec^2),
        M / (Sigma_cr D_d^2) = pi theta_ap^2 times the mean convergence inside `theta_ap`.
    theta_ap
        The radius in arc-seconds of the circular aperture, a fixed value which is normally
        near the Einstein radius of the lens.
    """
    return {
        "kappa_s": kappa_s_for_aperture_mass(
            shape=gNFWSph,
            mass_ap=mass_ap,
            theta_ap=theta_ap,
            inner_slope=inner_slope,
            scale_radius=scale_radius,
        ),
        "inner_slope": inner_slope,
        "scale_radius": scale_radius,
    }


class gNFWApertureMassSph(gNFWSph, native_from=_gnfw_native_from):
    r"""
    Spherical gNFW profile normalised by its projected mass inside a circular aperture.

    `mass_ap` replaces the `kappa_s` of :class:`gNFWSph`. It is the mass inside `theta_ap`
    in angular units,

    .. math::

        m_{\rm ap} = \frac{M(<\theta_{\rm ap})}{\Sigma_{\rm cr} D_{\rm d}^2}
        = \pi \theta_{\rm ap}^2 \bar{\kappa}(<\theta_{\rm ap}),

    which strong lensing constrains directly when `theta_ap` is near the Einstein radius.
    `theta_ap` is a fixed aperture, normally chosen that way, not a parameter to fit.

    In a model of stars and dark matter with total aperture mass :math:`m_{\rm ap}` and
    dark fraction :math:`f_{\rm dm}`, the halo has `mass_ap` equal to
    :math:`f_{\rm dm} m_{\rm ap}` and the stars (for example :class:`SersicApertureMass`)
    have :math:`(1 - f_{\rm dm}) m_{\rm ap}`, with the same `theta_ap` and centre.
    """

    def deflections_yx_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        The deflection angles (see `_gnfw_deflections_via_unit_kappa_s_from`).
        """
        return _gnfw_deflections_via_unit_kappa_s_from(
            profile=self, grid=grid, xp=xp, **kwargs
        )


def _nfw_native_from(
    mass_ap: float = 1.0, scale_radius: float = 1.0, theta_ap: float = 1.0
):
    """
    The NFW `kappa_s` and `scale_radius` of a halo of projected mass `mass_ap` inside
    `theta_ap` (see `kappa_s_for_aperture_mass`).

    Parameters
    ----------
    mass_ap
        The projected mass of the halo inside the aperture in angular units (arcsec^2),
        M / (Sigma_cr D_d^2) = pi theta_ap^2 times the mean convergence inside `theta_ap`.
    theta_ap
        The radius in arc-seconds of the circular aperture, a fixed value which is normally
        near the Einstein radius of the lens.
    """
    return {
        "kappa_s": kappa_s_for_aperture_mass(
            shape=NFWSph,
            mass_ap=mass_ap,
            theta_ap=theta_ap,
            scale_radius=scale_radius,
        ),
        "scale_radius": scale_radius,
    }


class NFWApertureMassSph(NFWSph, native_from=_nfw_native_from):
    r"""
    Spherical NFW profile normalised by its projected mass inside a circular aperture.

    `mass_ap` replaces the `kappa_s` of :class:`NFWSph`. It is the mass inside `theta_ap`
    in angular units,

    .. math::

        m_{\rm ap} = \frac{M(<\theta_{\rm ap})}{\Sigma_{\rm cr} D_{\rm d}^2}
        = \pi \theta_{\rm ap}^2 \bar{\kappa}(<\theta_{\rm ap}).

    `theta_ap` is a fixed aperture, normally near the Einstein radius, not a parameter to
    fit. In a model of stars and dark matter with total aperture mass :math:`m_{\rm ap}`
    and dark fraction :math:`f_{\rm dm}`, the halo has `mass_ap` equal to
    :math:`f_{\rm dm} m_{\rm ap}` and the stars have :math:`(1 - f_{\rm dm}) m_{\rm ap}`
    (see :class:`gNFWApertureMassSph`).
    """


class gNFWApertureMass(gNFW):
    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        ell_comps: Tuple[float, float] = (0.0, 0.0),
        mass_ap: float = 1.0,
        inner_slope: float = 1.0,
        scale_radius: float = 1.0,
        theta_ap: float = 1.0,
    ):
        r"""
        Elliptical gNFW profile normalised by its projected mass inside a circular aperture.

        `mass_ap` replaces the `kappa_s` of :class:`gNFW`. It is the mass inside a circle (not
        an ellipse) of radius `theta_ap` about the profile's centre, in angular units,

        .. math::

            m_{\rm ap} = \frac{M(<\theta_{\rm ap})}{\Sigma_{\rm cr} D_{\rm d}^2}
            = \pi \theta_{\rm ap}^2 \bar{\kappa}(<\theta_{\rm ap}),

        the same definition as :class:`gNFWApertureMassSph` and :class:`SersicApertureMass`, so the
        aperture masses of profiles with the same centre add up whatever their ellipticities.
        `theta_ap` is a fixed aperture, normally near the Einstein radius, not a parameter to fit.

        In a model of stars and dark matter with total aperture mass :math:`m_{\rm ap}` and
        dark fraction :math:`f_{\rm dm}`, the halo has `mass_ap` equal to
        :math:`f_{\rm dm} m_{\rm ap}` and the stars have :math:`(1 - f_{\rm dm}) m_{\rm ap}`,
        with the same `theta_ap` and centre.

        As in :class:`gNFW`, `scale_radius` is measured along the major axis: the convergence is
        constant on the ellipses :math:`\xi^2 = x'^2 + y'^2 / q^2`, where :math:`x'` is along the
        major axis and :math:`q` is the axis ratio, and is a function of :math:`\xi / r_s`.
        Along the minor axis the same convergence is reached at :math:`q \xi`.

        Parameters
        ----------
        centre
            The (y,x) arc-second coordinates of the profile centre.
        ell_comps
            The first and second ellipticity components of the elliptical coordinate system.
        mass_ap
            The projected mass of the halo inside the circular aperture in angular units
            (arcsec^2), M / (Sigma_cr D_d^2) = pi theta_ap^2 times the mean convergence inside
            `theta_ap`.
        inner_slope
            The inner logarithmic density slope of the halo.
        scale_radius
            The scale radius of the halo in arc-seconds, along its major axis.
        theta_ap
            The radius in arc-seconds of the circular aperture, a fixed value which is
            normally near the Einstein radius of the lens.
        """
        self.mass_ap = mass_ap
        self.theta_ap = theta_ap

        kappa_s = kappa_s_for_aperture_mass(
            shape=gNFW,
            mass_ap=mass_ap,
            theta_ap=theta_ap,
            ell_comps=ell_comps,
            inner_slope=inner_slope,
            scale_radius=scale_radius,
        )

        super().__init__(
            centre=centre,
            ell_comps=ell_comps,
            kappa_s=kappa_s,
            inner_slope=inner_slope,
            scale_radius=scale_radius,
        )

    def deflections_yx_2d_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        The deflection angles (see `_gnfw_deflections_via_unit_kappa_s_from`).
        """
        return _gnfw_deflections_via_unit_kappa_s_from(
            profile=self, grid=grid, xp=xp, **kwargs
        )


class NFWApertureMass(NFW):
    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        ell_comps: Tuple[float, float] = (0.0, 0.0),
        mass_ap: float = 1.0,
        scale_radius: float = 1.0,
        theta_ap: float = 1.0,
    ):
        r"""
        Elliptical NFW profile normalised by its projected mass inside a circular aperture.

        `mass_ap` replaces the `kappa_s` of :class:`NFW`. It is the mass inside a circle (not
        an ellipse) of radius `theta_ap` about the profile's centre, in angular units,

        .. math::

            m_{\rm ap} = \frac{M(<\theta_{\rm ap})}{\Sigma_{\rm cr} D_{\rm d}^2}
            = \pi \theta_{\rm ap}^2 \bar{\kappa}(<\theta_{\rm ap}),

        the same definition as :class:`NFWApertureMassSph` and :class:`SersicApertureMass`, so the
        aperture masses of profiles with the same centre add up whatever their ellipticities.
        `theta_ap` is a fixed aperture, normally near the Einstein radius, not a parameter to fit.

        In a model of stars and dark matter with total aperture mass :math:`m_{\rm ap}` and
        dark fraction :math:`f_{\rm dm}`, the halo has `mass_ap` equal to
        :math:`f_{\rm dm} m_{\rm ap}` and the stars have :math:`(1 - f_{\rm dm}) m_{\rm ap}`,
        with the same `theta_ap` and centre.

        As in :class:`NFW`, `scale_radius` is measured along the major axis: the convergence is
        constant on the ellipses :math:`\xi^2 = x'^2 + y'^2 / q^2`, where :math:`x'` is along the
        major axis and :math:`q` is the axis ratio, and is a function of :math:`\xi / r_s`.
        Along the minor axis the same convergence is reached at :math:`q \xi`.

        Parameters
        ----------
        centre
            The (y,x) arc-second coordinates of the profile centre.
        ell_comps
            The first and second ellipticity components of the elliptical coordinate system.
        mass_ap
            The projected mass of the halo inside the circular aperture in angular units
            (arcsec^2), M / (Sigma_cr D_d^2) = pi theta_ap^2 times the mean convergence inside
            `theta_ap`.
        scale_radius
            The scale radius of the halo in arc-seconds, along its major axis.
        theta_ap
            The radius in arc-seconds of the circular aperture, a fixed value which is
            normally near the Einstein radius of the lens.
        """
        self.mass_ap = mass_ap
        self.theta_ap = theta_ap

        kappa_s = kappa_s_for_aperture_mass(
            shape=NFW,
            mass_ap=mass_ap,
            theta_ap=theta_ap,
            ell_comps=ell_comps,
            scale_radius=scale_radius,
        )

        super().__init__(
            centre=centre,
            ell_comps=ell_comps,
            kappa_s=kappa_s,
            scale_radius=scale_radius,
        )
