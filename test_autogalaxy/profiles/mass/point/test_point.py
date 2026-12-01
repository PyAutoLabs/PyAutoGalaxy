import numpy as np
import pytest

import autogalaxy as ag

grid = ag.Grid2DIrregular([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [2.0, 4.0]])


# For the (1.0, 1.0) row: the radial coordinate is sqrt(2).
# This is decomposed into (y,x) angles of sin(45) = cos(45) = sqrt(2) / 2.0
# Thus, for an EinR of 1.0, the deflection angle is (1.0 / sqrt(2)) * (sqrt(2) / 2.0)
#
# centre, einstein_radius, point, expected_y, expected_x
@pytest.mark.parametrize(
    "centre, einstein_radius, point, expected_y, expected_x",
    [
        ((0.0, 0.0), 1.0, [1.0, 1.0], 0.5, 0.5),
        ((0.0, 0.0), 2.0, [1.0, 1.0], 2.0, 2.0),
        ((0.0, 0.0), 1.0, [2.0, 2.0], 0.25, 0.25),
        ((0.0, 0.0), 1.0, [2.0, 1.0], 0.4, 0.2),
        ((0.0, 0.0), 2.0, [4.0, 9.0], 16.0 / 97.0, 36.0 / 97.0),
        ((1.0, 2.0), 1.0, [2.0, 3.0], 0.5, 0.5),
    ],
    ids=[
        "einstein_radius_1_grid_11",
        "einstein_radius_2_grid_11",
        "einstein_radius_1_grid_22",
        "einstein_radius_1_grid_21",
        "einstein_radius_2_grid_49",
        "offset_centre",
    ],
)
def test__deflections_yx_2d_from(
    centre, einstein_radius, point, expected_y, expected_x
):
    mp = ag.mp.PointMass(centre=centre, einstein_radius=einstein_radius)

    deflections = mp.deflections_yx_2d_from(grid=ag.Grid2DIrregular([point]))

    assert deflections[0, 0] == pytest.approx(expected_y, 1e-3)
    assert deflections[0, 1] == pytest.approx(expected_x, 1e-3)
