import autogalaxy as ag
import numpy as np
import pytest

grid = ag.Grid2DIrregular([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [2.0, 4.0]])


# fmt: off
# kwargs, points, expected
@pytest.mark.parametrize(
    "kwargs, points, expected",
    [
        (dict(gamma_1=0.0, gamma_2=0.1), [[0.1, 0.1]], np.array([0.001])),
        (dict(gamma_1=0.0, gamma_2=0.1), [[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]], np.array([0.001, 0.004, 0.009])),
        (dict(gamma_1=0.1, gamma_2=-0.05), [[0.1, 0.1]], np.array([-0.0005])),
    ],
    ids=["gamma_2_only", "multiple_grid_points", "gamma_1_and_gamma_2"],
)
# fmt: on
def test__potential_2d_from(kwargs, points, expected):
    mp = ag.mp.ExternalShear(**kwargs)
    potential = mp.potential_2d_from(grid=ag.Grid2DIrregular(points))

    assert potential == pytest.approx(expected, 1.0e-4)


# kwargs, expected_y, expected_x
@pytest.mark.parametrize(
    "kwargs, expected_y, expected_x",
    [
        (dict(gamma_1=0.0, gamma_2=0.1), 0.01625, 0.01625),
        (dict(gamma_1=-0.17320, gamma_2=0.1), 0.04439, -0.011895),
    ],
    ids=["gamma_2_only", "gamma_1_and_gamma_2"],
)
def test__deflections_yx_2d_from(kwargs, expected_y, expected_x):
    mp = ag.mp.ExternalShear(**kwargs)
    deflections = mp.deflections_yx_2d_from(grid=ag.Grid2DIrregular([[0.1625, 0.1625]]))
    assert deflections[0, 0] == pytest.approx(expected_y, 1e-3)
    assert deflections[0, 1] == pytest.approx(expected_x, 1e-3)


def test__convergence_returns_zeros__single_point():
    mp = ag.mp.ExternalShear(gamma_1=0.0, gamma_2=0.1)
    convergence = mp.convergence_2d_from(grid=ag.Grid2DIrregular([[0.1, 0.1]]))
    assert (convergence == np.array([0.0])).all()


def test__convergence_returns_zeros__multiple_grid_points():
    mp = ag.mp.ExternalShear(gamma_1=0.0, gamma_2=0.1)
    convergence = mp.convergence_2d_from(
        grid=ag.Grid2DIrregular([[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]])
    )
    assert (convergence == np.array([0.0, 0.0, 0.0])).all()


def test__convergence_returns_zeros__y_axis():
    mp = ag.mp.ExternalShear(gamma_1=0.0, gamma_2=0.1)
    convergence = mp.convergence_2d_from(grid=ag.Grid2DIrregular([[1.0, 0.0]]))

    assert convergence[0] == pytest.approx(0.0, 1e-3)
