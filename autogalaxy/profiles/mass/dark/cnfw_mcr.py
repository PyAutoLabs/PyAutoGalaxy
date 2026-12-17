
from autogalaxy.profiles.mass.dark.cnfw_mcr_scatter import (
    cNFWMCRScatterLudlow,
    cNFWMCRScatterLudlowSph,
)

class cNFWMCRLudlow(cNFWMCRScatterLudlow, fixed={"scatter_sigma": 0.0}):
    """
    The elliptical cored NFW profile parameterised by its mass at 200 times the critical density, with its
    concentration given by the Ludlow mass-concentration relation without scatter.

    In new models use :class:`cNFWM200`, which gives the same halo.
    """

class cNFWMCRLudlowSph(cNFWMCRScatterLudlowSph, fixed={"scatter_sigma": 0.0}):
    """
    The spherical cored NFW profile parameterised by its mass at 200 times the critical density, with its
    concentration given by the Ludlow mass-concentration relation without scatter.

    In new models use :class:`cNFWM200Sph`, which gives the same halo.
    """

