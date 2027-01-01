from types import SimpleNamespace

import numpy as np
import pytest

import autogalaxy as ag

from autogalaxy.profiles import attribute_util

WITHOUT = SimpleNamespace()


def _objects(*values):
    return [WITHOUT if value is None else SimpleNamespace(value=value) for value in values]


@pytest.mark.parametrize(
    "values, expected, expected_filtered",
    [
        ((1.3, None), [1.3, None], [1.3]),
        ((None, 1.3), [None, 1.3], [1.3]),
        ((1, 1.3), [1, 1.3], [1, 1.3]),
        ((np.float64(1.3), np.int64(1)), [1.3, 1], [1.3, 1]),
        ((0.0, None, 0.5), [0.0, None, 0.5], [0.0, 0.5]),
    ],
)
def test__irregular_from__numbers(values, expected, expected_filtered):
    array = attribute_util.irregular_from(_objects(*values), "value")

    assert isinstance(array, ag.ArrayIrregular)
    assert array.in_list == expected

    array = attribute_util.irregular_from(_objects(*values), "value", filter_nones=True)

    assert array.in_list == expected_filtered


@pytest.mark.parametrize("filter_nones", [False, True])
@pytest.mark.parametrize(
    "values", [(None, (0.0, 0.0), (1.0, 2.0)), ((0.0, 0.0), None, (1.0, 2.0))]
)
def test__irregular_from__coordinates__nones_always_removed(values, filter_nones):
    grid = attribute_util.irregular_from(
        _objects(*values), "value", filter_nones=filter_nones
    )

    assert isinstance(grid, ag.Grid2DIrregular)
    assert grid.in_list == [(0.0, 0.0), (1.0, 2.0)]


@pytest.mark.parametrize("values", [(), (None, None), ("text",), (True,)])
def test__irregular_from__no_numbers_or_coordinates__returns_none(values):
    assert attribute_util.irregular_from(_objects(*values), "value") is None
