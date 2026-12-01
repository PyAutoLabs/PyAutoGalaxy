import autogalaxy as ag
import numpy as np
import pytest


grid_diag = ag.Grid2DIrregular([[0.1, 0.1]])
grid_unit_x = ag.Grid2DIrregular([[0.0, 1.0]])
grid_multi = ag.Grid2DIrregular([[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]])


# kwargs
@pytest.mark.parametrize(
    "kwargs",
    [
        dict(gamma_1=0.1, gamma_2=-0.05),
        dict(delta_1=0.07, delta_2=0.04),
    ],
    ids=["gamma_only", "delta_only"],
)
def test__convergence_2d_from__is_zero(kwargs):
    mp = ag.mp.ExternalPotential(**kwargs)
    convergence = mp.convergence_2d_from(grid=grid_multi)
    assert convergence == pytest.approx(np.zeros(3), 1.0e-8)


def test__convergence_2d_from__tau_only_is_linear_in_xy():
    mp = ag.mp.ExternalPotential(tau_1=0.1, tau_2=0.2)
    grid = ag.Grid2DIrregular([[0.0, 1.0], [0.5, 1.0], [1.0, 0.0]])
    convergence = mp.convergence_2d_from(grid=grid)
    # kappa(x, y) = tau_1 * x + tau_2 * y
    expected = np.array([0.1 * 1.0 + 0.2 * 0.0, 0.1 * 1.0 + 0.2 * 0.5, 0.1 * 0.0 + 0.2 * 1.0])
    assert convergence == pytest.approx(expected, 1.0e-6)


def test__convergence_2d_from__tau_with_nonzero_centre_shifts_origin():
    mp = ag.mp.ExternalPotential(centre=(1.0, 1.0), tau_1=0.1, tau_2=0.0)
    grid = ag.Grid2DIrregular([[1.0, 1.0], [1.0, 2.0]])
    convergence = mp.convergence_2d_from(grid=grid)
    assert convergence == pytest.approx(np.array([0.0, 0.1]), 1.0e-6)


def test__potential_2d_from__gamma_only_matches_external_shear():
    shear = ag.mp.ExternalShear(gamma_1=0.1, gamma_2=-0.05)
    pot = ag.mp.ExternalPotential(gamma_1=0.1, gamma_2=-0.05)
    expected = shear.potential_2d_from(grid=grid_multi)
    actual = pot.potential_2d_from(grid=grid_multi)
    assert actual == pytest.approx(np.asarray(expected), 1.0e-6)


# at (y=0, x=1): r=1, theta=0 ->
#   tau_only:   psi = 0.25 * 1^3 * (0.05 * 1 + 0) = 0.0125
#   delta_only: psi = (1/6) * 1^3 * (0.1 * 1 + 0) = 0.1/6
#
# kwargs, expected
@pytest.mark.parametrize(
    "kwargs, expected",
    [
        (dict(tau_1=0.05, tau_2=0.0), np.array([0.0125])),
        (dict(delta_1=0.1, delta_2=0.0), np.array([0.1 / 6.0])),
    ],
    ids=["tau_only", "delta_only"],
)
def test__potential_2d_from__unit_x_axis(kwargs, expected):
    mp = ag.mp.ExternalPotential(**kwargs)
    potential = mp.potential_2d_from(grid=grid_unit_x)
    assert potential == pytest.approx(expected, 1.0e-6)


def test__deflections_yx_2d_from__gamma_only_matches_external_shear():
    shear = ag.mp.ExternalShear(gamma_1=-0.17320, gamma_2=0.1)
    pot = ag.mp.ExternalPotential(gamma_1=-0.17320, gamma_2=0.1)
    grid = ag.Grid2DIrregular([[0.1625, 0.1625]])
    expected = np.asarray(shear.deflections_yx_2d_from(grid=grid))
    actual = np.asarray(pot.deflections_yx_2d_from(grid=grid))
    assert actual == pytest.approx(expected, 1.0e-5)


# tau_only, at (y=0, x=1): r=1, theta=0
#   alpha_r = 0.75 * 1 * 0.05 = 0.0375 ; alpha_theta = 0
#   alpha_y = 0, alpha_x = 0.0375
# delta_only, at (y=0, x=1): alpha_r = 0.5 * 1 * 0.1 = 0.05 ; alpha_theta = 0
# nonzero_centre, at (y=1, x=2) post-shift becomes (y=0, x=1): r=1, theta=0
#   alpha_r = 1 * (0.1 * cos(0) + 0) = 0.1 ; alpha_theta = 0
#   alpha_y = 0, alpha_x = 0.1
#
# fmt: off
# kwargs, grid, expected_y, expected_x
@pytest.mark.parametrize(
    "kwargs, grid, expected_y, expected_x",
    [
        (dict(tau_1=0.05, tau_2=0.0), grid_unit_x, 0.0, 0.0375),
        (dict(delta_1=0.1, delta_2=0.0), grid_unit_x, 0.0, 0.05),
        (dict(centre=(1.0, 1.0), gamma_1=0.1, gamma_2=0.0), ag.Grid2DIrregular([[1.0, 2.0]]), 0.0, 0.1),
    ],
    ids=["tau_only_radial_unit_x_axis", "delta_only_unit_x_axis", "nonzero_centre_shifts_origin"],
)
# fmt: on
def test__deflections_yx_2d_from(kwargs, grid, expected_y, expected_x):
    mp = ag.mp.ExternalPotential(**kwargs)
    deflections = mp.deflections_yx_2d_from(grid=grid)
    assert deflections[0, 0] == pytest.approx(expected_y, 1.0e-6)
    assert deflections[0, 1] == pytest.approx(expected_x, 1.0e-6)


# term, magnitude, theta (degrees; gamma is spin-2, tau spin-1 so [0, 360), delta spin-3 so [0, 120))
@pytest.mark.parametrize(
    "term, magnitude, theta",
    [
        ("gamma", 0.1, 30.0),
        ("tau", 0.05, 200.0),
        ("delta", 0.02, 40.0),
    ],
    ids=["roundtrip_gamma", "roundtrip_tau", "roundtrip_delta"],
)
def test__from_magnitudes_and_angles(term, magnitude, theta):
    mp = ag.mp.ExternalPotential.from_magnitudes_and_angles(
        **{term: magnitude, f"theta_{term}": theta}
    )
    assert getattr(mp, f"{term}_magnitude")() == pytest.approx(magnitude, 1.0e-6)
    assert getattr(mp, f"{term}_angle")() == pytest.approx(theta, 1.0e-6)
