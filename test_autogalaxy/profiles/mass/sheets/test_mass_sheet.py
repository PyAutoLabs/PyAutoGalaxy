import autogalaxy as ag
import numpy as np
import pytest
from autogalaxy import exc


grid = ag.Grid2DIrregular([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [2.0, 4.0]])


# kappa_2_diagonal: the radial coordinate at (1.0, 1.0) is sqrt(2)
# This is decomposed into (y,x) angles of sin(45) = cos(45) = sqrt(2) / 2.0
# Thus, for a mass sheet, the deflection angle is (sqrt(2) * sqrt(2) / 2.0) = 1.0
#
# kappa_1_off_axis: the radial coordinate at (2.0, 1.0) is sqrt(5)
# This gives an angle of 26.5650512 degrees between the 1.0 and np.sqrt(5) of the triangle
# This is decomposed into y angle of cos(26.5650512 degrees) = 0.8944271
# This is decomposed into x angle of sin(26.5650512 degrees) = 0.4472135
# Thus, for a mass sheet, the deflection angles are 0.8944271 * sqrt(5) and 0.4472135 * sqrt(5)
#
# fmt: off
# centre, kappa, point, expected_y, expected_x, x_tolerance
@pytest.mark.parametrize(
    "centre, kappa, point, expected_y, expected_x, x_tolerance",
    [
        ((0.0, 0.0), 1.0, [2.0, 0.0], 2.0, 0.0, dict(abs=1e-3)),
        ((0.0, 0.0), -1.0, [2.0, 0.0], -2.0, 0.0, dict(abs=1e-3)),
        ((0.0, 0.0), 2.0, [2.0, 2.0], 4.0, 4.0, dict(rel=1e-3)),
        ((0.0, 0.0), 1.0, [2.0, 1.0], 0.8944271 * np.sqrt(5), 0.4472135 * np.sqrt(5), dict(rel=1e-3)),
        ((1.0, 2.0), -1.0, [2.0, 3.0], -1.0, -1.0, dict(rel=1e-3)),
    ],
    ids=["kappa_1_y_axis", "kappa_neg1_y_axis", "kappa_2_diagonal", "kappa_1_off_axis", "offset_centre"],
)
# fmt: on
def test__deflections_yx_2d_from(
    centre, kappa, point, expected_y, expected_x, x_tolerance
):
    mp = ag.mp.MassSheet(centre=centre, kappa=kappa)

    deflections = mp.deflections_yx_2d_from(grid=ag.Grid2DIrregular([point]))

    assert deflections[0, 0] == pytest.approx(expected_y, 1e-3)
    assert deflections[0, 1] == pytest.approx(expected_x, **x_tolerance)


def test__convergence_2d_from__kappa_1():
    mp = ag.mp.MassSheet(centre=(0.0, 0.0), kappa=1.0)

    convergence = mp.convergence_2d_from(grid=ag.Grid2DIrregular([[1.0, 0.0]]))

    assert convergence[0] == pytest.approx(1.0, 1e-3)


# kappa, expected
@pytest.mark.parametrize(
    "kappa, expected",
    [
        (1.0, 1.0),
        (-3.0, -3.0),
    ],
    ids=["kappa_1_multiple_grid_points", "kappa_neg3"],
)
def test__convergence_2d_from__multiple_grid_points(kappa, expected):
    mp = ag.mp.MassSheet(centre=(0.0, 0.0), kappa=kappa)

    convergence = mp.convergence_2d_from(
        grid=ag.Grid2DIrregular([[1.0, 0.0], [3.0, 3.0], [5.0, -9.0]])
    )

    assert convergence[0] == pytest.approx(expected, 1e-3)
    assert convergence[1] == pytest.approx(expected, 1e-3)
    assert convergence[2] == pytest.approx(expected, 1e-3)


def test__potential_2d_from():
    mp = ag.mp.MassSheet(centre=(0.0, 0.0), kappa=1.0)

    potential = mp.potential_2d_from(
        grid=ag.Grid2DIrregular([[1.0, 0.0], [3.0, 3.0], [5.0, -9.0]])
    )

    assert potential[0] == pytest.approx(0.5, 1e-3)
    assert potential[1] == pytest.approx(9.0, 1e-3)
    assert potential[2] == pytest.approx(53.0, 1e-3)


def test__potential_2d_from__centre_off_the_origin__gradient_is_the_deflections():
    mp = ag.mp.MassSheet(centre=(0.3, -0.2), kappa=0.4)

    step = 1.0e-3
    potentials = [
        mp.potential_2d_from(grid=ag.Grid2DIrregular(grid.array + offset)).array
        for offset in ([step, 0.0], [-step, 0.0], [0.0, step], [0.0, -step])
    ]
    gradient = np.stack(
        (potentials[0] - potentials[1], potentials[2] - potentials[3]), axis=-1
    ) / (2.0 * step)

    assert gradient == pytest.approx(
        mp.deflections_yx_2d_from(grid=grid).array, abs=1.0e-10
    )

    potential = mp.potential_2d_from(grid=ag.Grid2DIrregular([[0.3, -0.2], [1.3, 1.8]]))

    assert potential.array == pytest.approx([0.0, 0.5 * 0.4 * 5.0], abs=1.0e-12)
