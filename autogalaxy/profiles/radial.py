"""
The radial functions of the profile shapes that are both light and stellar mass profiles.

The Sersic, cored Sersic, Gaussian and Chameleon shapes are used by a light profile
(`light/standard`), which multiplies the shape by its intensity, and by a stellar mass
profile (`mass/stellar`), which multiplies it by its mass-to-light ratio and intensity.
Each shape is written here once, as a function of the radial coordinates and the
shape's parameters, and both families call it.

Each function performs the same floating-point operations, in the same order, as the
code it replaced, so a profile computes bit-identical values. The amplitude stays at
the call site, multiplied in the order the call site used; where that order puts the
amplitude inside the expression (the cored Sersic), the function takes it as an
argument.
"""

import numpy as np


def sersic_constant(sersic_index):
    """
    The constant :math:`b_n` of a Sersic profile, which makes the effective radius enclose
    half of the profile's total integrated light.

    Parameters
    ----------
    sersic_index
        The Sersic index :math:`n`.
    """
    return (
        (2 * sersic_index)
        - (1.0 / 3.0)
        + (4.0 / (405.0 * sersic_index))
        + (46.0 / (25515.0 * sersic_index**2))
        + (131.0 / (1148175.0 * sersic_index**3))
        - (2194697.0 / (30690717750.0 * sersic_index**4))
    )


def sersic(radii, effective_radius, sersic_index, sersic_constant, xp=np):
    """
    The Sersic profile with unit intensity at its effective radius,
    :math:`\\exp\\{-b_n [(R / R_e)^{1/n} - 1]\\}`.

    Parameters
    ----------
    radii
        The radial coordinates :math:`R` at which the profile is evaluated.
    effective_radius
        The effective radius :math:`R_e`.
    sersic_index
        The Sersic index :math:`n`.
    sersic_constant
        The constant :math:`b_n` (see `sersic_constant`).
    xp
        The array module (`numpy` or `jax.numpy`).
    """
    if xp is np:
        radii_power = (radii / effective_radius) ** (1.0 / sersic_index)
    else:
        # The derivative of the power is infinite at zero radius, which makes the gradient of every parameter NaN
        # there. It is therefore evaluated on a safe radius, and its value of zero selected after. That zero is the
        # radius itself and not a constant, which would hide that the radius has no second derivative there.
        is_centre = radii == 0.0
        radii_power = xp.where(
            is_centre,
            radii,
            (xp.where(is_centre, 1.0, radii) / effective_radius)
            ** (1.0 / sersic_index),
        )

    return xp.exp(-sersic_constant * (radii_power - 1))


def sersic_core_intensity_prime(
    intensity,
    effective_radius,
    sersic_index,
    sersic_constant,
    radius_break,
    alpha,
    gamma,
    xp=np,
):
    """
    The intensity normalisation :math:`I'` of the cored Sersic profile, which makes the
    profile at the break radius match the Sersic profile of the input intensity.

    Parameters
    ----------
    intensity
        The intensity of the profile at its effective radius.
    effective_radius
        The effective radius.
    sersic_index
        The Sersic index.
    sersic_constant
        The Sersic constant :math:`b_n`.
    radius_break
        The break radius separating the inner power law and the outer Sersic function.
    alpha
        The sharpness of the transition between the inner power law and the outer Sersic function.
    gamma
        The logarithmic slope of the inner power law.
    xp
        The array module (`numpy` or `jax.numpy`).
    """
    return (
        intensity
        * (2.0 ** (-gamma / alpha))
        * xp.exp(
            sersic_constant
            * xp.divide((2.0 ** (1.0 / alpha)) * radius_break, effective_radius)
            ** (1.0 / sersic_index)
        )
    )


def sersic_core(
    radii,
    intensity_prime,
    effective_radius,
    sersic_index,
    sersic_constant,
    radius_break,
    alpha,
    gamma,
    xp=np,
):
    """
    The cored Sersic profile, an inner power law of slope `gamma` joined to an outer Sersic
    function at the break radius:

    .. math::

        I' \\left[1 + (R_b / R)^{\\alpha}\\right]^{\\gamma / \\alpha}
        \\exp\\left\\{-b_n \\left[(R^{\\alpha} + R_b^{\\alpha}) / R_e^{\\alpha}\\right]^{1 / (\\alpha n)}\\right\\}

    The normalisation :math:`I'` is an argument because it multiplies the power-law factor
    before the exponential.

    Parameters
    ----------
    radii
        The radial coordinates :math:`R` at which the profile is evaluated.
    intensity_prime
        The normalisation :math:`I'` (see `sersic_core_intensity_prime`).
    effective_radius
        The effective radius :math:`R_e`.
    sersic_index
        The Sersic index :math:`n`.
    sersic_constant
        The Sersic constant :math:`b_n`.
    radius_break
        The break radius :math:`R_b`.
    alpha
        The sharpness :math:`\\alpha` of the transition.
    gamma
        The logarithmic slope :math:`\\gamma` of the inner power law.
    xp
        The array module (`numpy` or `jax.numpy`).
    """
    return xp.multiply(
        xp.multiply(
            intensity_prime,
            xp.power(
                xp.add(
                    1,
                    xp.power(xp.divide(radius_break, radii), alpha),
                ),
                (gamma / alpha),
            ),
        ),
        xp.exp(
            xp.multiply(
                -sersic_constant,
                (
                    xp.power(
                        xp.divide(
                            xp.add(
                                xp.power(radii, alpha),
                                (radius_break**alpha),
                            ),
                            (effective_radius**alpha),
                        ),
                        (1.0 / (alpha * sersic_index)),
                    )
                ),
            )
        ),
    )


def gaussian(radii, sigma, axis_ratio, xp=np):
    """
    The Gaussian profile with unit amplitude, :math:`\\exp\\{-R^2 / (2 \\sigma'^2)\\}` with
    :math:`\\sigma' = \\sigma / \\sqrt{q}`.

    Parameters
    ----------
    radii
        The radial coordinates :math:`R` at which the profile is evaluated.
    sigma
        The width :math:`\\sigma` of the Gaussian.
    axis_ratio
        The axis ratio :math:`q` that rescales the width.
    xp
        The array module (`numpy` or `jax.numpy`).
    """
    return xp.exp(-0.5 * xp.square(xp.divide(radii, sigma / xp.sqrt(axis_ratio))))


def chameleon(radii, core_radius_0, core_radius_1, axis_ratio, xp=np):
    """
    The radial part of the Chameleon profile, the difference of two cored isothermal
    profiles:

    .. math::

        \\frac{1}{\\sqrt{R^2 + 4 w_0^2 / (1 + q)^2}} - \\frac{1}{\\sqrt{R^2 + 4 w_1^2 / (1 + q)^2}}

    The profile is this times :math:`I / (1 + q)`.

    Parameters
    ----------
    radii
        The radial coordinates :math:`R` at which the profile is evaluated.
    core_radius_0
        The core radius :math:`w_0` of the first cored isothermal profile.
    core_radius_1
        The core radius :math:`w_1` of the second cored isothermal profile.
    axis_ratio
        The axis ratio :math:`q`.
    xp
        The array module (`numpy` or `jax.numpy`).
    """
    axis_ratio_factor = (1.0 + axis_ratio) ** 2.0

    return xp.add(
        xp.divide(
            1.0,
            xp.sqrt(
                xp.add(
                    xp.square(radii),
                    4.0 * core_radius_0**2.0 / axis_ratio_factor,
                )
            ),
        ),
        -xp.divide(
            1.0,
            xp.sqrt(
                xp.add(
                    xp.square(radii),
                    4.0 * core_radius_1**2.0 / axis_ratio_factor,
                )
            ),
        ),
    )
