"""
The cosmology of the mass profiles whose parameters are physical (e.g. a mass in solar masses).

Such a profile needs a cosmology to convert its parameters to lensing units, but a user composing a lens model should
not have to give it one: the cosmology belongs to the lens system, and is input once to the `Tracer` or the analysis.
Therefore:

- A profile given no `cosmology` is computed with that of `default_cosmology` when it is made, and when it is put in a
  `Tracer` of another cosmology the tracer holds a copy of it which is computed with the tracer's. This includes a
  cosmology whose parameters are free in a model.

- A profile given a `cosmology` always uses it, and a `Tracer` of a different one raises an error.

The profile which was put in the tracer is not changed, so it can be used in tracers of different cosmologies.
"""

import copy
import inspect
from functools import lru_cache
from typing import Callable, List, Optional, Tuple

import autofit as af

from autogalaxy import exc
from autogalaxy.cosmology.model import (
    LensingCosmology,
    default_cosmology,
    is_same_cosmology,
    is_traced,
)


@lru_cache(maxsize=None)
def _constructor_with_cosmology_from(cls) -> Optional[Tuple[Callable, Tuple[str, ...]]]:
    """
    The constructor nearest to `cls` which takes a `cosmology`, and the names of its other arguments. It is usually that
    of the class itself, but a subclass can have a constructor which does not.
    """
    for base in cls.__mro__:
        init = vars(base).get("__init__")

        if init is not None:
            names = tuple(inspect.signature(init).parameters)[1:]

            if "cosmology" in names:
                return init, tuple(name for name in names if name != "cosmology")

    return None


def _profile_in_cosmology_from(profile, cosmology: LensingCosmology):
    if profile.cosmology is not None:
        if not is_traced(profile.cosmology, cosmology) and not is_same_cosmology(
            profile.cosmology, cosmology
        ):
            raise exc.ProfileException(
                f"A {type(profile).__name__} was given a cosmology with parameters {vars(profile.cosmology)}, but the "
                f"cosmology of the lens system it is in has parameters {vars(cosmology)}. Remove the cosmology of the "
                f"profile, which then uses that of the lens system, or input the same one to both."
            )
        return profile

    # The deprecated parameters of the dPIE profiles set a cosmology of their own.
    if getattr(profile, "H0", None) is not None or (
        getattr(profile, "Om0", None) is not None
    ):
        return profile

    constructor = _constructor_with_cosmology_from(type(profile))

    if constructor is None or is_same_cosmology(profile.cosmology_in_use, cosmology):
        return profile

    init, names = constructor
    arguments = {name: getattr(profile, name) for name in names}

    profile = copy.copy(profile)
    init(profile, **arguments, cosmology=cosmology)

    # The user did not give the profile a cosmology, so it follows the next `Tracer` it is put in too.
    profile.cosmology = None
    profile._lens_cosmology = cosmology

    return profile


def _object_in_cosmology_from(obj, cosmology: LensingCosmology):
    """
    An attribute of a galaxy with its mass profiles in a cosmology: a profile, or an object, list or dictionary which
    has profiles in it (e.g. a `Basis`). It is the input object if none of its profiles change.
    """
    if isinstance(obj, dict):
        items = {
            key: _object_in_cosmology_from(value, cosmology)
            for key, value in obj.items()
        }
        return items if any(items[key] is not obj[key] for key in obj) else obj

    if isinstance(obj, (list, tuple)):
        items = [_object_in_cosmology_from(value, cosmology) for value in obj]
        if all(item is value for item, value in zip(items, obj)):
            return obj
        return items if isinstance(obj, list) else tuple(items)

    attributes = getattr(obj, "__dict__", {})

    for name in ("profile_list", "frame"):
        if name in attributes:
            value = _object_in_cosmology_from(attributes[name], cosmology)
            if value is not attributes[name]:
                obj = copy.copy(obj)
                setattr(obj, name, value)

    if "cosmology" in attributes and hasattr(obj, "cosmology_in_use"):
        return _profile_in_cosmology_from(obj, cosmology)

    return obj


def galaxies_in_cosmology_from(galaxies, cosmology: LensingCosmology) -> List:
    """
    The galaxies (or mass fields) of a lens system with every mass profile which was not given a cosmology computed
    with that of the system.

    A galaxy with a profile which changes is replaced by a copy of it, which has the same `id`. If no profile changes,
    which is always so for the cosmology of `default_cosmology`, the input galaxies themselves are returned.

    Parameters
    ----------
    galaxies
        The galaxies: a list, or the instance of a model.
    cosmology
        The cosmology of the lens system.

    Raises
    ------
    ProfileException
        If a profile was given a cosmology which is not that of the system.
    """

    def galaxy_from(galaxy):
        changed = {}

        for name, value in getattr(galaxy, "__dict__", {}).items():
            value_new = _object_in_cosmology_from(value, cosmology)
            if value_new is not value:
                changed[name] = value_new

        if not changed:
            return galaxy

        galaxy = copy.copy(galaxy)
        for name, value in changed.items():
            setattr(galaxy, name, value)

        return galaxy

    if isinstance(galaxies, af.ModelInstance):
        items = {name: galaxy_from(galaxy) for name, galaxy in galaxies.items()}

        if all(items[name] is galaxy for name, galaxy in galaxies.items()):
            return galaxies

        galaxies = copy.copy(galaxies)
        for name, galaxy in items.items():
            galaxies[name] = galaxy

        return galaxies

    items = [galaxy_from(galaxy) for galaxy in galaxies]

    if all(item is galaxy for item, galaxy in zip(items, galaxies)):
        return galaxies

    if isinstance(galaxies, list):
        galaxies = copy.copy(galaxies)
        galaxies[:] = items
        return galaxies

    return items


def cosmology_in_use_from(profile) -> LensingCosmology:
    """
    The cosmology a mass profile was computed with: the one it was given, or that of the `Tracer` it is in, or that of
    `default_cosmology`.
    """
    for name in ("cosmology", "_lens_cosmology"):
        cosmology = getattr(profile, name, None)
        if cosmology is not None:
            return cosmology

    return default_cosmology()
