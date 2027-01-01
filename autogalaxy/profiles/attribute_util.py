"""
Collects an attribute of many profiles in one irregular data structure, for the `extract_attribute` methods.
"""

from numbers import Real
from typing import Iterable, Optional, Union

import autoarray as aa


def irregular_from(
    objects: Iterable, attr_name: str, filter_nones: bool = False
) -> Optional[Union[aa.ArrayIrregular, aa.Grid2DIrregular]]:
    """
    Returns an attribute of every object as an `ArrayIrregular` (numbers) or `Grid2DIrregular` ((y,x) coordinates).

    An object without the attribute has the value `None`. The first value which is not `None` decides which structure
    is returned, so the result does not depend on which object comes first. If no object has the attribute, or its
    values are neither numbers nor coordinates, `None` is returned.

    Parameters
    ----------
    objects
        The objects, for example light and mass profiles, whose attribute is extracted.
    attr_name
        The name of the attribute which is extracted (e.g. einstein_radius, centre).
    filter_nones
        If True, the `None` entries are removed. They are always removed from coordinates, because a `Grid2DIrregular`
        cannot hold them.
    """

    def extract(obj):
        try:
            return getattr(obj, attr_name)
        except (AttributeError, IndexError):
            return None

    values = [extract(obj) for obj in objects]
    values_not_none = [value for value in values if value is not None]

    if not values_not_none:
        return None

    first = values_not_none[0]

    if isinstance(first, tuple):
        return aa.Grid2DIrregular(values=values_not_none)

    if isinstance(first, Real) and not isinstance(first, bool):
        return aa.ArrayIrregular(values=values_not_none if filter_nones else values)

    return None
