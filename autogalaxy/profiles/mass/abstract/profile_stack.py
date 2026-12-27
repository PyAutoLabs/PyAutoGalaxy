"""
The summed deflection angles of a list of mass profiles on JAX, with profiles of the same class evaluated
in one batched call.

`profile_sum.deflections_yx_2d_sum_from` calls every profile in turn, so under `jax.jit` the traced program (and
its compile time) grows with the number of profiles. In a cluster, where the lens plane holds hundreds of dPIE
profiles, that trace is most of the compile. `deflections_yx_2d_stacked_sum_from` returns the same sum, over the
same profiles at the same coordinates, but stacks the parameters of the dPIEs of each class into arrays and
evaluates the class's own `deflections_yx_2d_from` once, under `jax.vmap`.

Only the order of the additions differs from the per-profile sum, so the two agree to round-off.
"""

import copy
from typing import Any, List, Optional, Tuple

import numpy as np

import autoarray as aa

from autogalaxy.profiles.mass.abstract import deflections_memo

# Every attribute the deflections of the stackable classes read, directly or through the geometry transforms.
# The attributes of the Lenstool-native classes and their `sigma_0` variants (`sigma`, `r_core`, ...) are converted
# to these by their constructors and are not read again.
_SCALAR_NAMES = ("ra", "rs", "b0")
_PAIR_NAMES = ("centre", "ell_comps")


def _stackable_classes() -> Tuple[type, ...]:
    """
    The classes whose deflections read only `_SCALAR_NAMES` and `_PAIR_NAMES`, and branch on none of their values
    in Python (except `ell_comps`, see `_has_concrete_zero_ell_comps`).
    """
    from autogalaxy.profiles.mass.total.dual_pseudo_isothermal_mass import (
        dPIEMass,
        dPIEMassB0,
        dPIEMassB0Sph,
        dPIEMassSigma0,
        dPIEMassSigma0Sph,
        dPIEMassSph,
    )

    return (
        dPIEMass,
        dPIEMassSph,
        dPIEMassSigma0,
        dPIEMassSigma0Sph,
        dPIEMassB0,
        dPIEMassB0Sph,
    )


def _parameters_from(profile) -> Optional[List[Any]]:
    """
    The scalar parameters of `profile` in the order `centre`, `ell_comps`, `ra`, `rs`, `b0`, or `None` if any is
    not a real scalar (such a profile is not stacked).
    """
    import jax.numpy as jnp

    try:
        values = [
            value for name in _PAIR_NAMES for value in _pair_from(profile, name)
        ] + [getattr(profile, name) for name in _SCALAR_NAMES]

        for value in values:
            if jnp.shape(value) != () or jnp.iscomplexobj(value):
                return None
    except (AttributeError, TypeError, ValueError):
        return None

    return values


def _pair_from(profile, name: str) -> Tuple[Any, Any]:
    pair = getattr(profile, name)
    if len(pair) != 2:
        raise ValueError(f"{name} is not a pair of values")
    return pair[0], pair[1]


def _has_concrete_zero_ell_comps(ell_comps) -> bool:
    """
    Whether both elliptical components are concrete (not traced) zeros.

    This is the one parameter value the deflections treat differently when it is traced:
    `convert._nudge_off_origin` moves `ell_comps = (0, 0)` by 1e-8 only if a component is a JAX tracer, and a
    stacked value is always a tracer. Profiles for which this is `True` are therefore stacked in a group of their
    own, whose `ell_comps` stay concrete.
    """
    import jax

    if any(isinstance(value, jax.core.Tracer) for value in ell_comps):
        return False
    return all(float(value) == 0.0 for value in ell_comps)


def _stacked_deflections_yx_2d_from(profile_list: List, circular: bool, grid):
    """
    The summed deflections of `profile_list`, whose members are all of one stackable class, from one `jax.vmap` of
    that class's `deflections_yx_2d_from`.

    Parameters
    ----------
    profile_list
        The profiles, all of exactly the same class.
    circular
        Whether every profile has concrete `ell_comps = (0, 0)`, which are then not stacked.
    grid
        The (y,x) coordinates the deflections are evaluated on, shared by every profile.
    """
    import jax
    import jax.numpy as jnp

    # The widest float available, so stacking never rounds a concrete parameter to a traced one's lower precision.
    dtype = jax.dtypes.canonicalize_dtype(np.float64)

    parameters = [
        jnp.stack([jnp.asarray(value, dtype=dtype) for value in values])
        for values in zip(*[_parameters_from(profile) for profile in profile_list])
    ]

    def deflections_from(centre_0, centre_1, ell_comps_0, ell_comps_1, ra, rs, b0):
        # The copy bypasses the constructor, so it keeps the first member's values of the attributes the
        # deflections do not read.
        profile = copy.copy(profile_list[0])
        profile.centre = (centre_0, centre_1)
        if not circular:
            profile.ell_comps = (ell_comps_0, ell_comps_1)
        profile.ra = ra
        profile.rs = rs
        profile.b0 = b0

        deflections = profile.deflections_yx_2d_from(grid=grid, xp=jnp)
        return deflections.array if hasattr(deflections, "array") else deflections

    @aa.decorators.to_vector_yx
    def summed_from(obj, grid, xp, **kwargs):
        return jnp.sum(jax.vmap(deflections_from)(*parameters), axis=0)

    return summed_from(None, grid, jnp)


def deflections_yx_2d_stacked_sum_from(profile_list: List, grid):
    """
    The summed (y,x) deflection angles of `profile_list` on `grid`, evaluated with JAX.

    The JAX counterpart of `profile_sum.deflections_yx_2d_sum_from`: every profile contributes at every coordinate
    and the output has the same type. Profiles which are exactly (not a subclass of) one of the
    `_stackable_classes` are evaluated in one batched call per class when there are two or more of them. Every other profile goes through the same per-profile call as in `profile_sum`.

    A dPIE that `deflections_memo` evaluates at trace time, because its parameters and the grid are all concrete,
    also keeps the per-profile call: it is then a constant of the compiled function and costs nothing at run time.

    It can be used under `jax.jit`, `jax.vmap` and forward or reverse-mode differentiation, with any mix of traced
    and concrete parameters.

    Parameters
    ----------
    profile_list
        The mass profiles whose deflections are summed.
    grid
        The 2D (y,x) coordinates the deflection angles are computed on.
    """
    import jax.numpy as jnp

    stackable_classes = _stackable_classes()

    groups = {}
    single_list = []

    for profile in profile_list:
        if (
            type(profile) not in stackable_classes
            or _parameters_from(profile) is None
            or deflections_memo.is_memoisable(profile, grid, xp=jnp)
        ):
            single_list.append(profile)
            continue

        key = (type(profile), _has_concrete_zero_ell_comps(profile.ell_comps))
        groups.setdefault(key, []).append(profile)

    total = 0

    for (_, circular), group in groups.items():
        if len(group) < 2:
            single_list += group
            continue

        total = total + _stacked_deflections_yx_2d_from(
            profile_list=group, circular=circular, grid=grid
        )

    for profile in single_list:
        total = total + deflections_memo.deflections_yx_2d_from(profile, grid, jnp)

    return total
