from typing import Dict

from autonerves.dictable import instance_as_dict, to_dict

from autogalaxy.profiles.light import standard as lp
from autogalaxy.profiles import mass as mp


class LightMassProfile:
    """
    Mass and light profiles describe both mass distributions and light distributions with a single set of parameters. This
    means that the light and mass of these profiles are tied together. Galaxy instances interpret these
    objects as being both mass and light profiles.

    The `mass_intensity` of a profile made from a linear one (see `StellarProfile`) is not a constructor argument, so
    `dict` writes it as an attribute, which PyAutoFit sets again when the profile is loaded (for example from a
    result's `tracer.json`).
    """

    def dict(self) -> Dict:
        profile_dict = instance_as_dict(self)

        if self.mass_intensity is not None:
            profile_dict["attributes"] = {
                "mass_intensity": to_dict(self.mass_intensity)
            }

        return profile_dict


class Gaussian(
    lp.Gaussian,
    mp.Gaussian,
    LightMassProfile,
    init_from=(lp.Gaussian, mp.Gaussian),
    signature_from=mp.Gaussian,
):
    """
    The elliptical Gaussian light and mass profile.
    """


class GaussianGradient(
    lp.Gaussian,
    mp.GaussianGradient,
    LightMassProfile,
    init_from=(lp.Gaussian, mp.GaussianGradient),
    signature_from=mp.GaussianGradient,
):
    """
    The elliptical Gaussian light and mass profile, with a radial gradient in its mass-to-light ratio.
    """


class Sersic(
    lp.Sersic,
    mp.Sersic,
    LightMassProfile,
    init_from=(lp.Sersic, mp.Sersic),
    signature_from=mp.Sersic,
):
    """
    The elliptical Sersic light and mass profile.
    """


class SersicSph(Sersic, LightMassProfile, fixed={"ell_comps": (0.0, 0.0)}):
    """
    The spherical Sersic light and mass profile.
    """


class SersicApertureMass(
    lp.Sersic,
    mp.SersicApertureMass,
    LightMassProfile,
    init_from=(lp.Sersic, mp.SersicApertureMass),
    signature_from=mp.SersicApertureMass,
):
    """
    The elliptical Sersic light and mass profile, with its mass normalised by the projected mass
    `mass_ap` inside the fixed circular aperture `theta_ap` instead of by a mass-to-light ratio.

    The `intensity` normalises the light only; it has no effect on the mass.

    Parameters
    ----------
    intensity
        Overall intensity normalisation of the light at the effective radius (electrons per second),
        which has no effect on the mass.
    """


class SersicStellarMass(
    lp.Sersic,
    mp.SersicStellarMass,
    LightMassProfile,
    init_from=(lp.Sersic, mp.SersicStellarMass),
    signature_from=mp.SersicStellarMass,
):
    """
    The elliptical Sersic light and mass profile, with its mass set by the total stellar mass
    `stellar_mass` in solar masses instead of by a mass-to-light ratio.

    The `intensity` normalises the light only; it has no effect on the mass.

    Parameters
    ----------
    intensity
        Overall intensity normalisation of the light at the effective radius (electrons per second),
        which has no effect on the mass.
    """


class Exponential(Sersic, LightMassProfile, fixed={"sersic_index": 1.0}):
    """
    The elliptical Exponential light and mass profile.
    """


class ExponentialSph(Exponential, LightMassProfile, fixed={"ell_comps": (0.0, 0.0)}):
    """
    The spherical Exponential light and mass profile.
    """


class DevVaucouleurs(Sersic, LightMassProfile, fixed={"sersic_index": 4.0}):
    """
    The elliptical DevVaucouleurs light and mass profile.
    """


class DevVaucouleursSph(
    DevVaucouleurs, LightMassProfile, fixed={"ell_comps": (0.0, 0.0)}
):
    """
    The spherical DevVaucouleurs light and mass profile.
    """


class SersicGradient(
    lp.Sersic,
    mp.SersicGradient,
    LightMassProfile,
    init_from=(lp.Sersic, mp.SersicGradient),
    signature_from=mp.SersicGradient,
):
    """
    The elliptical Sersic light and mass profile, with a radial gradient in its mass-to-light ratio.
    """


class SersicGradientSph(
    SersicGradient, LightMassProfile, fixed={"ell_comps": (0.0, 0.0)}
):
    """
    The spherical Sersic light and mass profile, with a radial gradient in its mass-to-light ratio.
    """


class ExponentialGradient(
    SersicGradient, LightMassProfile, fixed={"sersic_index": 1.0}
):
    """
    The elliptical Exponential light and mass profile, with a radial gradient in its mass-to-light ratio.
    """


class ExponentialGradientSph(
    SersicGradientSph, LightMassProfile, fixed={"sersic_index": 1.0}
):
    """
    The spherical Exponential light and mass profile, with a radial gradient in its mass-to-light ratio.
    """


class SersicCore(
    lp.SersicCore,
    mp.SersicCore,
    LightMassProfile,
    init_from=(lp.SersicCore, mp.SersicCore),
    signature_from=mp.SersicCore,
):
    """
    The elliptical cored Sersic light and mass profile.
    """


class SersicCoreSph(SersicCore, LightMassProfile, fixed={"ell_comps": (0.0, 0.0)}):
    """
    The spherical cored Sersic light and mass profile.
    """


# The light and mass Chameleon's second core radius defaults to 0.005, not to the mass profile's 0.02.
class Chameleon(
    lp.Chameleon,
    mp.Chameleon,
    LightMassProfile,
    init_from=(lp.Chameleon, mp.Chameleon),
    signature_from=mp.Chameleon,
    defaults={"core_radius_1": 0.005},
):
    """
    The elliptical Chameleon light and mass profile.
    """


class ChameleonSph(Chameleon, LightMassProfile, fixed={"ell_comps": (0.0, 0.0)}):
    """
    The spherical Chameleon light and mass profile.
    """
