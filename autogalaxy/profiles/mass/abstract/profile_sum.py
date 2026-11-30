"""
The sum of a quantity over a list of mass profiles.

An object made of several mass profiles (a `Galaxy`, a `MassField`, a `Basis` and, in
future, the mass-sheet frame of a list of profiles) computes its deflections,
convergence and potential by summing those of its profiles. This module writes that sum
once. The deflections go through `deflections_memo`, so a fixed-geometry profile's
field is reused across likelihood evaluations.
"""

import numpy as np

from autogalaxy.profiles.mass.abstract import deflections_memo


def deflections_yx_2d_sum_from(profile_list, grid, xp=np):
    """
    The summed deflection angles of `profile_list` on `grid`, each computed through
    `deflections_memo` (which falls through to the profile's own
    `deflections_yx_2d_from` whenever it cannot key the call exactly, and on JAX).
    """
    return sum(
        map(
            lambda profile: deflections_memo.deflections_yx_2d_from(profile, grid, xp),
            profile_list,
        )
    )


def convergence_2d_sum_from(profile_list, grid, xp=np):
    """
    The summed convergence of `profile_list` on `grid`.
    """
    return sum(
        map(lambda profile: profile.convergence_2d_from(grid=grid, xp=xp), profile_list)
    )


def potential_2d_sum_from(profile_list, grid, xp=np):
    """
    The summed lensing potential of `profile_list` on `grid`.
    """
    return sum(
        map(lambda profile: profile.potential_2d_from(grid=grid, xp=xp), profile_list)
    )
