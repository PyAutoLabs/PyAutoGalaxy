from autogalaxy.profiles.light_and_mass_profiles import LightMassProfile

from autogalaxy.profiles.light import linear as lp_linear
from autogalaxy.profiles import mass as mp


class Gaussian(
    lp_linear.Gaussian,
    mp.Gaussian,
    LightMassProfile,
    init_from=(lp_linear.Gaussian, mp.Gaussian),
    signature_from=mp.Gaussian,
):
    """
    The elliptical Gaussian light and mass profile, whose light intensity is solved for by the linear inversion.
    """


class GaussianGradient(
    lp_linear.Gaussian,
    mp.GaussianGradient,
    LightMassProfile,
    init_from=(lp_linear.Gaussian, mp.GaussianGradient),
    signature_from=mp.GaussianGradient,
):
    """
    The elliptical Gaussian light and mass profile, with a radial gradient in its mass-to-light ratio, whose light intensity is solved for by the linear inversion.
    """


class Sersic(
    lp_linear.Sersic,
    mp.Sersic,
    LightMassProfile,
    init_from=(lp_linear.Sersic, mp.Sersic),
    signature_from=mp.Sersic,
):
    """
    The elliptical Sersic light and mass profile, whose light intensity is solved for by the linear inversion.
    """


class SersicSph(Sersic, LightMassProfile, fixed={"ell_comps": (0.0, 0.0)}):
    """
    The spherical Sersic light and mass profile, whose light intensity is solved for by the linear inversion.
    """


class Exponential(Sersic, LightMassProfile, fixed={"sersic_index": 1.0}):
    """
    The elliptical Exponential light and mass profile, whose light intensity is solved for by the linear inversion.
    """


class ExponentialSph(Exponential, LightMassProfile, fixed={"ell_comps": (0.0, 0.0)}):
    """
    The spherical Exponential light and mass profile, whose light intensity is solved for by the linear inversion.
    """


class DevVaucouleurs(Sersic, LightMassProfile, fixed={"sersic_index": 4.0}):
    """
    The elliptical DevVaucouleurs light and mass profile, whose light intensity is solved for by the linear inversion.
    """


class DevVaucouleursSph(
    DevVaucouleurs, LightMassProfile, fixed={"ell_comps": (0.0, 0.0)}
):
    """
    The spherical DevVaucouleurs light and mass profile, whose light intensity is solved for by the linear inversion.
    """


class SersicGradient(
    lp_linear.Sersic,
    mp.SersicGradient,
    LightMassProfile,
    init_from=(lp_linear.Sersic, mp.SersicGradient),
    signature_from=mp.SersicGradient,
):
    """
    The elliptical Sersic light and mass profile, with a radial gradient in its mass-to-light ratio, whose light intensity is solved for by the linear inversion.
    """


class SersicGradientSph(
    SersicGradient, LightMassProfile, fixed={"ell_comps": (0.0, 0.0)}
):
    """
    The spherical Sersic light and mass profile, with a radial gradient in its mass-to-light ratio, whose light intensity is solved for by the linear inversion.
    """


class ExponentialGradient(
    SersicGradient, LightMassProfile, fixed={"sersic_index": 1.0}
):
    """
    The elliptical Exponential light and mass profile, with a radial gradient in its mass-to-light ratio, whose light intensity is solved for by the linear inversion.
    """


class ExponentialGradientSph(
    SersicGradientSph, LightMassProfile, fixed={"sersic_index": 1.0}
):
    """
    The spherical Exponential light and mass profile, with a radial gradient in its mass-to-light ratio, whose light intensity is solved for by the linear inversion.
    """


class SersicCore(
    lp_linear.SersicCore,
    mp.SersicCore,
    LightMassProfile,
    init_from=(lp_linear.SersicCore, mp.SersicCore),
    signature_from=mp.SersicCore,
):
    """
    The elliptical cored Sersic light and mass profile, whose light intensity is solved for by the linear inversion.
    """


class SersicCoreSph(SersicCore, LightMassProfile, fixed={"ell_comps": (0.0, 0.0)}):
    """
    The spherical cored Sersic light and mass profile, whose light intensity is solved for by the linear inversion.
    """
