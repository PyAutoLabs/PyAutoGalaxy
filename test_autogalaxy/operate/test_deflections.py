import importlib
import logging
import math

import numpy as np
import pytest

from skimage import measure

import autogalaxy as ag

from autogalaxy.operate import lens_calc as _lens_calc_module
from autogalaxy.operate.lens_calc import (
    grid_scaled_2d_for_marching_squares_from,
    LensCalc,
)


def critical_curve_via_magnification_from(mass_profile, grid):
    magnification = LensCalc.from_mass_obj(
        mass_profile
    ).magnification_2d_from(grid=grid)

    inverse_magnification = 1 / magnification

    critical_curves_indices = measure.find_contours(
        np.array(inverse_magnification.native._array), 0
    )

    no_critical_curves = len(critical_curves_indices)
    contours = []
    critical_curves = []

    for jj in np.arange(no_critical_curves):
        contours.append(critical_curves_indices[jj])
        contour_x, contour_y = contours[jj].T
        pixel_coord = np.stack((contour_x, contour_y), axis=-1)

        critical_curve = grid_scaled_2d_for_marching_squares_from(
            grid_pixels_2d=pixel_coord,
            shape_native=magnification.shape_native,
            mask=grid.mask,
        )

        critical_curves.append(critical_curve)

    return critical_curves


def caustics_via_magnification_from(mass_profile, grid):
    caustics = []

    critical_curves = critical_curve_via_magnification_from(
        mass_profile=mass_profile, grid=grid
    )

    for i in range(len(critical_curves)):
        critical_curve = critical_curves[i]

        deflections_1d = mass_profile.deflections_yx_2d_from(grid=critical_curve)

        caustic = critical_curve - deflections_1d

        caustics.append(caustic)

    return caustics


def test__time_delay_geometry_term_from():

    grid = ag.Grid2DIrregular(values=[(0.7, 0.5), (1.0, 1.0)])

    mp = ag.mp.Isothermal(
        centre=(0.0, 0.0), ell_comps=(0.0, -0.111111), einstein_radius=2.0
    )

    od = LensCalc.from_mass_obj(mp)
    time_delay_geometry_term = od.time_delay_geometry_term_from(grid=grid)

    assert time_delay_geometry_term == pytest.approx(
        np.array([1.92815688, 1.97625436]), 1.0e-4
    )


def test__fermat_potential_from():

    grid = ag.Grid2DIrregular(values=[(0.7, 0.5), (1.0, 1.0)])

    mp = ag.mp.Isothermal(
        centre=(0.0, 0.0), ell_comps=(0.0, -0.111111), einstein_radius=2.0
    )

    fermat_potential = LensCalc.from_mass_obj(mp).fermat_potential_from(grid=grid)

    assert fermat_potential == pytest.approx(
        np.array([0.24329033, -0.82766592]), 1.0e-4
    )


class _Tracer:
    """The part of a PyAutoLens ``Tracer`` which ``LensCalc`` uses, without multi-plane ray-tracing."""

    def __init__(self, planes):
        self.planes = planes

    def deflections_yx_2d_from(self, grid, xp=np):
        return self.planes[0].deflections_yx_2d_from(grid=grid, xp=xp)

    def deflections_between_planes_from(self, grid, xp=np, plane_i=0, plane_j=-1):
        return self.deflections_yx_2d_from(grid=grid, xp=xp)

    def potential_2d_from(self, grid, xp=np):
        return sum(plane.potential_2d_from(grid=grid, xp=xp) for plane in self.planes)


def test__fermat_potential_from__tracer__only_if_the_deflections_have_a_potential():
    grid = ag.Grid2DIrregular([(0.7, 0.5), (1.0, 1.0)])

    planes = [
        ag.Galaxies([ag.Galaxy(redshift=z, mass=ag.mp.IsothermalSph((0.0, 0.0), z))])
        for z in (0.5, 1.0, 2.0)
    ]
    expected = LensCalc.from_mass_obj(planes[0]).fermat_potential_from(grid=grid)

    def lens_calcs_from(tracer):
        return (
            LensCalc.from_tracer(tracer),
            LensCalc.from_tracer(tracer, plane_j=1),
            LensCalc.from_tracer(tracer, use_multi_plane=False),
            LensCalc.from_mass_obj(tracer),
        )

    # The mass of the second plane does not deflect light on its way to it.
    for lens_calc in lens_calcs_from(_Tracer(planes=planes[:2])):
        assert lens_calc.fermat_potential_from(grid=grid) == pytest.approx(
            np.array(expected), rel=1.0e-12
        )

    refused = [
        *lens_calcs_from(_Tracer(planes=planes)),
        LensCalc.from_tracer(_Tracer(planes=planes[:2]), plane_j=0),
        LensCalc.from_tracer(_Tracer(planes=planes[:2]), plane_i=1),
        LensCalc.from_tracer(_Tracer(planes=planes[:1])),
    ]
    for lens_calc in refused:
        with pytest.raises(ValueError, match="Tracer.time_delays_from"):
            lens_calc.fermat_potential_from(grid=grid)


def test__hessian_from__diagonal_grid__correct_values():
    grid = ag.Grid2DIrregular(values=[(0.5, 0.5), (1.0, 1.0)])

    mp = ag.mp.Isothermal(
        centre=(0.0, 0.0), ell_comps=(0.0, -0.111111), einstein_radius=2.0
    )

    od = LensCalc.from_mass_obj(mp)
    hessian_yy, hessian_xy, hessian_yx, hessian_xx = od.hessian_from(grid=grid)

    assert hessian_yy == pytest.approx(np.array([1.3882113, 0.6941056]), 1.0e-4)
    assert hessian_xy == pytest.approx(np.array([-1.3882113, -0.6941056]), 1.0e-4)
    assert hessian_yx == pytest.approx(np.array([-1.3882113, -0.6941056]), 1.0e-4)
    assert hessian_xx == pytest.approx(np.array([1.3882113, 0.6941056]), 1.0e-4)


def test__hessian_from__axis_aligned_grid__correct_values():
    grid = ag.Grid2DIrregular(values=[(1.0, 0.0), (0.0, 1.0)])

    mp = ag.mp.Isothermal(
        centre=(0.0, 0.0), ell_comps=(0.0, -0.111111), einstein_radius=2.0
    )

    od = LensCalc.from_mass_obj(mp)
    hessian_yy, hessian_xy, hessian_yx, hessian_xx = od.hessian_from(grid=grid)

    assert hessian_yy == pytest.approx(np.array([0.0, 1.777699]), 1.0e-4)
    assert hessian_xy == pytest.approx(np.array([0.0, 0.0]), 1.0e-4)
    assert hessian_yx == pytest.approx(np.array([0.0, 0.0]), 1.0e-4)
    assert hessian_xx == pytest.approx(np.array([2.22209, 0.0]), 1.0e-4)


def test__hessian_from__adaptive_step__compact_sis_near_centre():
    """
    Regression test for the adaptive Richardson step (issue #591).

    Close to the centre of a compact deflector the deflection field varies on a scale far smaller
    than the 0.01" step the NumPy Hessian used to be hardcoded to, so the finite differences
    straddled the whole deflector and returned values that were ~100% wrong (and, for the
    magnification, sign-flipped). With the step adapted per point the Hessian must reproduce the
    profile's own analytic shear and convergence.

    ``IsothermalSph`` has closed-form shear and convergence, so the analytic values are an
    independent oracle: at radius ``r`` from the centre both have magnitude
    ``einstein_radius / (2 r)``, i.e. of order 100-330 for the radii used here.
    """
    mp = ag.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=0.2)

    radii = [3.0e-4, 4.0e-4, 5.5e-4, 7.0e-4, 8.5e-4, 1.0e-3]
    angles = [10.0, 55.0, 100.0, 170.0, 230.0, 310.0]

    grid = ag.Grid2DIrregular(
        values=[
            (
                radius * math.sin(math.radians(angle)),
                radius * math.cos(math.radians(angle)),
            )
            for radius, angle in zip(radii, angles)
        ]
    )

    od = LensCalc.from_mass_obj(mp)

    shear_analytic = np.asarray(mp.shear_yx_2d_from(grid=grid))
    shear_via_hessian = np.asarray(od.shear_yx_2d_via_hessian_from(grid=grid))

    convergence_analytic = np.asarray(mp.convergence_2d_from(grid=grid))
    convergence_via_hessian = np.asarray(od.convergence_2d_via_hessian_from(grid=grid))

    np.testing.assert_allclose(shear_via_hessian, shear_analytic, rtol=1.0e-4)
    np.testing.assert_allclose(
        convergence_via_hessian, convergence_analytic, rtol=1.0e-4
    )


def test__hessian_from__adaptive_step__smooth_field_unchanged():
    """
    The adaptive step of issue #591 must not move the answer on the smooth fields the fixed-step
    implementation already handled well: the values pinned by
    ``test__hessian_from__diagonal_grid__correct_values`` and
    ``test__hessian_from__axis_aligned_grid__correct_values`` must still hold, and the adaptive
    result must agree with the old fixed-step Richardson extrapolation (one pair at h=0.01 and
    h=0.005) to far inside those tests' tolerances.

    Where the two differ at all it is the fixed step's own residual truncation error: the adaptive
    result is the more accurate of the two (checked here against the profile's analytic
    convergence, which it reproduces to ~1e-12 against the fixed step's ~1e-9).
    """
    mp = ag.mp.Isothermal(
        centre=(0.0, 0.0), ell_comps=(0.0, -0.111111), einstein_radius=2.0
    )

    od = LensCalc.from_mass_obj(mp)

    grid_diagonal = ag.Grid2DIrregular(values=[(0.5, 0.5), (1.0, 1.0)])
    grid_axis_aligned = ag.Grid2DIrregular(values=[(1.0, 0.0), (0.0, 1.0)])

    for grid in [grid_diagonal, grid_axis_aligned]:
        hessian_h = np.stack(od._hessian_via_finite_difference(grid=grid, buffer=0.01))
        hessian_h2 = np.stack(
            od._hessian_via_finite_difference(grid=grid, buffer=0.005)
        )
        hessian_fixed_step = (4.0 * hessian_h2 - hessian_h) / 3.0

        hessian_adaptive = np.stack(od.hessian_from(grid=grid))

        np.testing.assert_allclose(
            hessian_adaptive, hessian_fixed_step, rtol=1.0e-7, atol=1.0e-10
        )

        convergence_adaptive = 0.5 * (hessian_adaptive[0] + hessian_adaptive[3])
        convergence_fixed_step = 0.5 * (hessian_fixed_step[0] + hessian_fixed_step[3])
        convergence_analytic = np.asarray(mp.convergence_2d_from(grid=grid))

        assert np.max(np.abs(convergence_adaptive - convergence_analytic)) <= np.max(
            np.abs(convergence_fixed_step - convergence_analytic)
        )

    hessian_yy, hessian_xy, hessian_yx, hessian_xx = od.hessian_from(grid=grid_diagonal)

    assert hessian_yy == pytest.approx(np.array([1.3882113, 0.6941056]), 1.0e-4)
    assert hessian_xy == pytest.approx(np.array([-1.3882113, -0.6941056]), 1.0e-4)
    assert hessian_yx == pytest.approx(np.array([-1.3882113, -0.6941056]), 1.0e-4)
    assert hessian_xx == pytest.approx(np.array([1.3882113, 0.6941056]), 1.0e-4)

    hessian_yy, hessian_xy, hessian_yx, hessian_xx = od.hessian_from(
        grid=grid_axis_aligned
    )

    assert hessian_yy == pytest.approx(np.array([0.0, 1.777699]), 1.0e-4)
    assert hessian_xy == pytest.approx(np.array([0.0, 0.0]), 1.0e-4)
    assert hessian_yx == pytest.approx(np.array([0.0, 0.0]), 1.0e-4)
    assert hessian_xx == pytest.approx(np.array([2.22209, 0.0]), 1.0e-4)


def test__hessian_from__unconverged_points_warn():
    """
    The deflection angles of an isothermal sphere are discontinuous at its centre, so no step size
    resolves the Hessian there and the adaptive refinement must give up. It must do so loudly (a
    single ``UserWarning``), never silently and never by raising -- a raise here would kill an
    otherwise-converged model fit. The values it keeps must stay finite, and the smooth point on
    the same grid, which converged on the first pair, must be unaffected.
    """
    mp = ag.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=1.0)

    grid = ag.Grid2DIrregular(values=[(0.0, 0.0), (1.0, 1.0)])

    od = LensCalc.from_mass_obj(mp)

    with pytest.warns(UserWarning, match="did not converge"):
        hessian = od.hessian_from(grid=grid)

    assert np.all(np.isfinite(np.stack(hessian)))

    convergence_smooth = 0.5 * (hessian[0][1] + hessian[3][1])

    assert convergence_smooth == pytest.approx(
        float(np.asarray(mp.convergence_2d_from(grid=grid))[1]), 1.0e-4
    )


def test__convergence_2d_via_hessian_from():
    grid = ag.Grid2DIrregular(
        values=[(1.075, -0.125), (-0.875, -0.075), (-0.925, -0.075), (0.075, 0.925)]
    )

    mp = ag.mp.Isothermal(
        centre=(0.0, 0.0), ell_comps=(0.001, 0.001), einstein_radius=1.0
    )

    od = LensCalc.from_mass_obj(mp)
    convergence = od.convergence_2d_via_hessian_from(grid=grid)

    assert convergence.in_list[0] == pytest.approx(0.46208, 1.0e-1)
    assert convergence.in_list[1] == pytest.approx(0.56840, 1.0e-1)
    assert convergence.in_list[2] == pytest.approx(0.53815, 1.0e-1)
    assert convergence.in_list[3] == pytest.approx(0.53927, 1.0e-1)


def test__magnification_2d_via_hessian_from():
    grid = ag.Grid2DIrregular(values=[(0.5, 0.5), (1.0, 1.0)])

    mp = ag.mp.Isothermal(
        centre=(0.0, 0.0), ell_comps=(0.0, -0.111111), einstein_radius=2.0
    )

    od = LensCalc.from_mass_obj(mp)
    magnification = od.magnification_2d_via_hessian_from(grid=grid)

    assert magnification.in_list[0] == pytest.approx(-0.5629291, 1.0e-4)
    assert magnification.in_list[1] == pytest.approx(-2.575917, 1.0e-4)


def test__tangential_critical_curve_list_from__radius_matches_einstein_radius():
    grid = ag.Grid2D.uniform(shape_native=(15, 15), pixel_scales=0.3)

    mp = ag.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=2.0)

    od = LensCalc.from_mass_obj(mp)
    tangential_critical_curve_list = od.tangential_critical_curve_list_from(grid=grid)

    x_critical_tangential, y_critical_tangential = (
        tangential_critical_curve_list[0][:, 1],
        tangential_critical_curve_list[0][:, 0],
    )

    assert np.mean(
        x_critical_tangential**2 + y_critical_tangential**2
    ) == pytest.approx(mp.einstein_radius**2, 5e-1)


def test__tangential_critical_curve_list_from__centre_at_origin__curve_centred_on_origin():
    grid = ag.Grid2D.uniform(shape_native=(50, 50), pixel_scales=0.2)

    mp = ag.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=2.0)

    od = LensCalc.from_mass_obj(mp)
    tangential_critical_curve_list = od.tangential_critical_curve_list_from(grid=grid)

    y_centre = np.mean(tangential_critical_curve_list[0][:, 0])
    x_centre = np.mean(tangential_critical_curve_list[0][:, 1])

    assert -0.03 < y_centre < 0.03
    assert -0.03 < x_centre < 0.03


def test__tangential_critical_curve_list_from__small_datasets_env__evaluation_grid_keeps_extent(
    monkeypatch,
):
    monkeypatch.setenv("PYAUTO_SMALL_DATASETS", "1")

    grid = ag.Grid2D.uniform(
        shape_native=(200, 200), pixel_scales=0.2, respect_small_datasets=False
    )
    mp = ag.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=10.0)

    od = LensCalc.from_mass_obj(mp)
    tangential_critical_curve_list = od.tangential_critical_curve_list_from(grid=grid)

    assert len(tangential_critical_curve_list) == 1


def test__tangential_critical_curve_list_from__offset_centre__curve_centred_on_offset():
    grid = ag.Grid2D.uniform(shape_native=(50, 50), pixel_scales=0.2)

    mp = ag.mp.IsothermalSph(centre=(0.5, 1.0), einstein_radius=2.0)

    od = LensCalc.from_mass_obj(mp)
    tangential_critical_curve_list = od.tangential_critical_curve_list_from(grid=grid)

    y_centre = np.mean(tangential_critical_curve_list[0][:, 0])
    x_centre = np.mean(tangential_critical_curve_list[0][:, 1])

    assert 0.47 < y_centre < 0.53
    assert 0.97 < x_centre < 1.03


# TODO : reinstate one JAX deflections in.

# def test__tangential_critical_curve_list_from__compare_via_magnification():
#     grid = ag.Grid2D.uniform(shape_native=(50, 50), pixel_scales=0.2)
#
#     mp = ag.mp.Isothermal(
#         centre=(0.0, 0.0), einstein_radius=2, ell_comps=(0.109423, -0.019294)
#     )
#
#     tangential_critical_curve_via_magnification = critical_curve_via_magnification_from(
#         mass_profile=mp, grid=grid
#     )[0]
#
#     tangential_critical_curve_list = mp.tangential_critical_curve_list_from(
#         grid=grid,
#     )
#
#     assert tangential_critical_curve_list[0] == pytest.approx(
#         tangential_critical_curve_via_magnification, 5e-1
#     )
#
#     tangential_critical_curve_via_magnification = critical_curve_via_magnification_from(
#         mass_profile=mp, grid=grid
#     )[0]
#
#     tangential_critical_curve_list = mp.tangential_critical_curve_list_from(
#         grid=grid,
#     )
#
#     assert tangential_critical_curve_list[0] == pytest.approx(
#         tangential_critical_curve_via_magnification, 5e-1
#     )


def test__radial_critical_curve_list_from__centre_at_origin__curve_centred_on_origin():
    grid = ag.Grid2D.uniform(shape_native=(50, 50), pixel_scales=0.2)

    mp = ag.mp.PowerLawSph(centre=(0.0, 0.0), einstein_radius=2.0, slope=1.5)

    od = LensCalc.from_mass_obj(mp)
    radial_critical_curve_list = od.radial_critical_curve_list_from(grid=grid)

    y_centre = np.mean(radial_critical_curve_list[0][:, 0])
    x_centre = np.mean(radial_critical_curve_list[0][:, 1])

    assert -0.05 < y_centre < 0.05
    assert -0.05 < x_centre < 0.05


def test__radial_critical_curve_list_from__offset_centre__curve_centred_on_offset():
    grid = ag.Grid2D.uniform(shape_native=(50, 50), pixel_scales=0.2)

    mp = ag.mp.PowerLawSph(centre=(0.5, 1.0), einstein_radius=2.0, slope=1.5)

    od = LensCalc.from_mass_obj(mp)
    radial_critical_curve_list = od.radial_critical_curve_list_from(grid=grid)

    y_centre = np.mean(radial_critical_curve_list[0][:, 0])
    x_centre = np.mean(radial_critical_curve_list[0][:, 1])

    assert 0.45 < y_centre < 0.55
    assert 0.95 < x_centre < 1.05


def test__radial_critical_curve_list_from__compare_via_magnification():

    grid = ag.Grid2D.uniform(shape_native=(50, 50), pixel_scales=0.2)

    mp = ag.mp.PowerLaw(
        centre=(0.0, 0.0), einstein_radius=2, ell_comps=(0.109423, -0.019294), slope=1.5
    )

    critical_curve_radial_via_magnification = critical_curve_via_magnification_from(
        mass_profile=mp, grid=grid
    )[1]

    od = LensCalc.from_mass_obj(mp)
    radial_critical_curve_list = od.radial_critical_curve_list_from(grid=grid)

    assert sum(critical_curve_radial_via_magnification) == pytest.approx(
        sum(radial_critical_curve_list[0]), abs=0.7
    )


def test__tangential_caustic_list_from__centre_at_origin__caustic_centred_on_origin():
    grid = ag.Grid2D.uniform(shape_native=(50, 50), pixel_scales=0.2)

    mp = ag.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=2.0)

    od = LensCalc.from_mass_obj(mp)
    tangential_caustic_list = od.tangential_caustic_list_from(grid=grid)

    y_centre = np.mean(tangential_caustic_list[0][:, 0])
    x_centre = np.mean(tangential_caustic_list[0][:, 1])

    assert -0.03 < y_centre < 0.03
    assert -0.03 < x_centre < 0.03


def test__tangential_caustic_list_from__offset_centre__caustic_centred_on_offset():
    grid = ag.Grid2D.uniform(shape_native=(50, 50), pixel_scales=0.2)

    mp = ag.mp.IsothermalSph(centre=(0.5, 1.0), einstein_radius=2.0)

    od = LensCalc.from_mass_obj(mp)
    tangential_caustic_list = od.tangential_caustic_list_from(grid=grid)

    y_centre = np.mean(tangential_caustic_list[0][:, 0])
    x_centre = np.mean(tangential_caustic_list[0][:, 1])

    assert 0.47 < y_centre < 0.53
    assert 0.97 < x_centre < 1.03


# TODO : Reinstate one JAX defleciton sin.

# def test__tangential_caustic_list_from___compare_via_magnification():
#     grid = ag.Grid2D.uniform(shape_native=(50, 50), pixel_scales=0.2)
#
#     mp = ag.mp.Isothermal(
#         centre=(0.0, 0.0), einstein_radius=2, ell_comps=(0.109423, -0.019294)
#     )
#
#     tangential_caustic_via_magnification = caustics_via_magnification_from(
#         mass_profile=mp, grid=grid
#     )[0]
#
#     tangential_caustic_list = mp.tangential_caustic_list_from(
#         grid=grid,
#     )
#
#     assert sum(tangential_caustic_list[0]) == pytest.approx(
#         sum(tangential_caustic_via_magnification), 5e-1
#     )


def test__radial_caustic_list_from__radius_check__correct_mean_radius():
    grid = ag.Grid2D.uniform(shape_native=(20, 20), pixel_scales=0.2)

    mp = ag.mp.PowerLawSph(centre=(0.0, 0.0), einstein_radius=2.0, slope=1.5)

    od = LensCalc.from_mass_obj(mp)
    radial_caustic_list = od.radial_caustic_list_from(grid=grid)

    x_caustic_radial, y_caustic_radial = (
        radial_caustic_list[0][:, 1],
        radial_caustic_list[0][:, 0],
    )

    assert np.mean(x_caustic_radial**2 + y_caustic_radial**2) == pytest.approx(
        0.25, 5e-1
    )


def test__radial_caustic_list_from__centre_at_origin__caustic_centred_on_origin():
    grid = ag.Grid2D.uniform(shape_native=(50, 50), pixel_scales=0.2)

    mp = ag.mp.PowerLawSph(centre=(0.0, 0.0), einstein_radius=2.0, slope=1.5)

    od = LensCalc.from_mass_obj(mp)
    radial_caustic_list = od.radial_caustic_list_from(grid=grid)

    y_centre = np.mean(radial_caustic_list[0][:, 0])
    x_centre = np.mean(radial_caustic_list[0][:, 1])

    assert -0.2 < y_centre < 0.2
    assert -0.35 < x_centre < 0.35


def test__radial_caustic_list_from__offset_centre__caustic_centred_near_offset():
    grid = ag.Grid2D.uniform(shape_native=(50, 50), pixel_scales=0.2)

    mp = ag.mp.PowerLawSph(centre=(0.5, 1.0), einstein_radius=2.0, slope=1.5)

    od = LensCalc.from_mass_obj(mp)
    radial_caustic_list = od.radial_caustic_list_from(grid=grid)

    y_centre = np.mean(radial_caustic_list[0][:, 0])
    x_centre = np.mean(radial_caustic_list[0][:, 1])

    assert 0.3 < y_centre < 0.7
    assert 0.7 < x_centre < 1.2


def test__radial_caustic_list_from___compare_via_magnification():
    grid = ag.Grid2D.uniform(shape_native=(180, 180), pixel_scales=0.02)

    mp = ag.mp.PowerLaw(
        centre=(0.0, 0.0), einstein_radius=2, ell_comps=(0.109423, -0.019294), slope=1.5
    )

    caustic_radial_via_magnification = caustics_via_magnification_from(
        mass_profile=mp, grid=grid
    )[1]

    od = LensCalc.from_mass_obj(mp)
    radial_caustic_list = od.radial_caustic_list_from(grid=grid)

    assert sum(radial_caustic_list[0]) == pytest.approx(
        sum(caustic_radial_via_magnification), 7e-1
    )


def test__radial_critical_curve_area_list_from():
    grid = ag.Grid2D.uniform(shape_native=(50, 50), pixel_scales=0.2)

    mp = ag.mp.PowerLawSph(centre=(0.0, 0.0), einstein_radius=2.0, slope=1.5)

    od = LensCalc.from_mass_obj(mp)
    area_within_radial_critical_curve_list = od.radial_critical_curve_area_list_from(
        grid=grid
    )

    assert area_within_radial_critical_curve_list[0] == pytest.approx(0.78293, 1e-1)


def test__tangential_critical_curve_area_list_from():
    grid = ag.Grid2D.uniform(shape_native=(50, 50), pixel_scales=0.2)

    mp = ag.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=2.0)

    area_calc = np.pi * mp.einstein_radius**2

    od = LensCalc.from_mass_obj(mp)
    area_within_tangential_critical_curve_list = (
        od.tangential_critical_curve_area_list_from(grid=grid)
    )

    assert area_within_tangential_critical_curve_list[0] == pytest.approx(
        area_calc, 1e-1
    )


def test__einstein_radius_list_from__isothermal_sph__correct_einstein_radius():
    grid = ag.Grid2D.uniform(shape_native=(50, 50), pixel_scales=0.2)

    mp = ag.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=2.0)

    od = LensCalc.from_mass_obj(mp)
    einstein_radius_list = od.einstein_radius_list_from(grid=grid)

    assert einstein_radius_list[0] == pytest.approx(2.0, 1e-1)


def test__einstein_radius_list_from__isothermal_elliptical__correct_einstein_radius():
    grid = ag.Grid2D.uniform(shape_native=(50, 50), pixel_scales=0.2)

    mp = ag.mp.Isothermal(
        centre=(0.0, 0.0), einstein_radius=2.0, ell_comps=(0.0, -0.25)
    )

    od = LensCalc.from_mass_obj(mp)
    einstein_radius_list = od.einstein_radius_list_from(grid=grid)

    assert einstein_radius_list[0] == pytest.approx(1.9360, 1e-1)


def test__einstein_radius_from__isothermal_sph__correct_einstein_radius():
    grid = ag.Grid2D.uniform(shape_native=(50, 50), pixel_scales=0.2)

    mp = ag.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=2.0)

    od = LensCalc.from_mass_obj(mp)
    einstein_radius = od.einstein_radius_from(grid=grid)

    assert einstein_radius == pytest.approx(2.0, 1e-1)


def test__einstein_radius_from__isothermal_elliptical__correct_einstein_radius():
    grid = ag.Grid2D.uniform(shape_native=(50, 50), pixel_scales=0.2)

    mp = ag.mp.Isothermal(
        centre=(0.0, 0.0), einstein_radius=2.0, ell_comps=(0.0, -0.25)
    )

    od = LensCalc.from_mass_obj(mp)
    einstein_radius = od.einstein_radius_from(grid=grid)

    assert einstein_radius == pytest.approx(1.9360, 1e-1)


def test__einstein_mass_angular_list_from():
    grid = ag.Grid2D.uniform(shape_native=(50, 50), pixel_scales=0.2)

    mp = ag.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=2.0)

    od = LensCalc.from_mass_obj(mp)
    einstein_mass_angular_list = od.einstein_mass_angular_list_from(grid=grid)

    assert einstein_mass_angular_list[0] == pytest.approx(np.pi * 2.0**2.0, 1e-1)


def test__einstein_mass_angular_from():
    grid = ag.Grid2D.uniform(shape_native=(50, 50), pixel_scales=0.2)

    mp = ag.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=2.0)

    od = LensCalc.from_mass_obj(mp)
    einstein_mass_angular = od.einstein_mass_angular_from(grid=grid)

    assert einstein_mass_angular == pytest.approx(np.pi * 2.0**2.0, 1e-1)


def test__jacobian_from():
    """
    The Jacobian is A = I - H, where H is the Hessian of the deflection angles.

    This test verifies the structure and values of `jacobian_from` by checking that:
    - it returns a 2x2 list of lists;
    - the convergence derived from its diagonal matches `convergence_2d_via_hessian_from`;
    - the magnification derived from its determinant matches `magnification_2d_via_hessian_from`.
    """
    grid = ag.Grid2DIrregular(values=[(1.0, 1.0), (2.0, 0.5)])

    mp = ag.mp.Isothermal(
        centre=(0.0, 0.0), ell_comps=(0.0, -0.111111), einstein_radius=2.0
    )

    od = LensCalc.from_mass_obj(mp)
    jacobian = od.jacobian_from(grid=grid)

    assert len(jacobian) == 2
    assert len(jacobian[0]) == 2 and len(jacobian[1]) == 2

    # convergence = 1 - 0.5 * (a11 + a22) should match convergence_2d_via_hessian_from
    convergence_via_jacobian = 1 - 0.5 * (jacobian[0][0] + jacobian[1][1])
    convergence_via_hessian = od.convergence_2d_via_hessian_from(grid=grid)

    assert convergence_via_jacobian == pytest.approx(
        np.array(convergence_via_hessian), rel=1e-6
    )

    # magnification = 1 / det(A) = 1 / (a11*a22 - a12*a21)
    det_A = jacobian[0][0] * jacobian[1][1] - jacobian[0][1] * jacobian[1][0]
    magnification_via_jacobian = 1 / det_A
    magnification_via_hessian = od.magnification_2d_via_hessian_from(grid=grid)

    assert magnification_via_jacobian == pytest.approx(
        np.array(magnification_via_hessian), rel=1e-6
    )


def test__einstein_radius_jit_from__method_exists_with_expected_signature():
    """
    `LensCalc.einstein_radius_jit_from` is the JIT-friendly Einstein-radius
    helper added for `Analysis.LATENT_BATCH_MODE='jit'` (see PyAutoFit). It
    must remain on the class, and `init_guess` must be *optional* — the jit
    path now finds its own Newton seed in-trace via
    `_seed_via_coarse_grid_argmin`, so callers no longer have to supply a
    static seed array. Callers with multi-curve models may still pass one.

    Runtime JAX behaviour is exercised in the workspace_test integration
    suite (no JAX in library unit tests per project policy).
    """
    import inspect

    assert hasattr(LensCalc, "einstein_radius_jit_from"), (
        "LensCalc.einstein_radius_jit_from missing — required by "
        "Analysis.LATENT_BATCH_MODE='jit' callers"
    )
    sig = inspect.signature(LensCalc.einstein_radius_jit_from)
    params = sig.parameters
    assert "init_guess" in params
    assert params["init_guess"].default is None, (
        "init_guess must be optional — the jit path finds its own seed "
        "in-trace with `_seed_via_coarse_grid_argmin` (a JAX-native argmin "
        "over a coarse eigen-value grid, no skimage)"
    )
    for kw in (
        "delta",
        "N",
        "pixel_scales",
        "tol",
        "max_newton",
        "seed_grid_shape",
        "seed_grid_extent",
    ):
        assert kw in params, f"einstein_radius_jit_from missing kwarg {kw!r}"


def test__seed_via_coarse_grid_argmin__centred_isothermal():
    """
    The in-trace seed finder returns the coarse-grid cell whose
    |tangential eigen value| is smallest. For an SIS of Einstein radius 1.0"
    centred on the origin the tangential critical curve is the circle of
    radius 1.0", so the seed must land within one coarse cell width of it.

    With the defaults the cell width is `2 * 3.0 / 25 = 0.24"`.

    The centre cell of the (odd) 25x25 grid sits exactly on the singular
    profile centre; the finite-mask in the helper is what stops the argmin
    following that NaN instead of the critical curve.
    """
    mp = ag.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=1.0)
    od = LensCalc.from_mass_obj(mp)

    seed = od._seed_via_coarse_grid_argmin(xp=np)

    assert seed.shape == (1, 2)
    assert np.all(np.isfinite(seed))

    cell_width = 2.0 * 3.0 / 25
    radius = np.hypot(seed[0, 0], seed[0, 1])
    assert abs(radius - 1.0) < cell_width


def test__seed_via_coarse_grid_argmin__off_centre_isothermal():
    """
    The seed search follows the model, not a hardcoded position. This is the
    case a fixed ±1" cardinal fan of seeds cannot handle: an SIE of Einstein
    radius 1.0" centred at (2.0, -1.5) has its tangential critical curve
    nowhere near any of `[[1,0], [0,1], [-1,0], [0,-1]]`, so a fan-seeded
    Newton solve starts from points 1.5-3.5" off the curve.

    `grid_extent=5.0` widens the coarse grid enough to contain the curve;
    the cell width is then `2 * 5.0 / 25 = 0.4"`.
    """
    mp = ag.mp.Isothermal(centre=(2.0, -1.5), ell_comps=(0.0, 0.0), einstein_radius=1.0)
    od = LensCalc.from_mass_obj(mp)

    seed = od._seed_via_coarse_grid_argmin(grid_extent=5.0, xp=np)

    assert seed.shape == (1, 2)
    assert np.all(np.isfinite(seed))

    cell_width = 2.0 * 5.0 / 25
    radius = np.hypot(seed[0, 0] - 2.0, seed[0, 1] - (-1.5))
    assert abs(radius - 1.0) < cell_width


def test__seed_via_coarse_grid_argmin__radial_kind__returns_finite_seed():
    """
    `kind="radial"` selects the `1 - kappa + |gamma|` eigen value. An SIS has
    no radial critical curve at all (its radial eigen value never reaches
    zero away from the singular centre), so there is no position to assert
    against — the point of this test is only that the radial branch runs,
    masks the singular centre cell, and returns a finite `(1, 2)` seed
    rather than raising or handing back NaN.

    A model with a genuine radial curve (e.g. `ag.mp.PowerLaw` with a core,
    or an NFW) is exercised on the JAX path in the integration suite.
    """
    mp = ag.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=1.0)
    od = LensCalc.from_mass_obj(mp)

    seed = od._seed_via_coarse_grid_argmin(kind="radial", xp=np)

    assert seed.shape == (1, 2)
    assert np.all(np.isfinite(seed))


def test__analysis_dataset__latent_batch_mode_is_jit():
    """
    PyAutoGalaxy's `AnalysisDataset` overrides PyAutoFit's default
    `LATENT_BATCH_MODE='vmap'` to `'jit'` because lensing latents call into
    `jax_zero_contour.ZeroSolver`, which upstream documents as vmap-
    incompatible. Inheriting analyses (`AnalysisImaging`,
    `AnalysisInterferometer`, the PyAutoLens variants, etc.) must therefore
    use jit-per-sample for their latent computation.
    """
    from autogalaxy.analysis.analysis.dataset import AnalysisDataset

    assert AnalysisDataset.LATENT_BATCH_MODE == "jit"


def test__zero_contour_cache__starts_empty_and_is_per_instance():
    """
    `LensCalc._zero_contour_cache` must be initialised fresh per instance
    so the closure cache reuse does not leak across LensCalc objects.
    The cache stores `(f, ZeroSolver)` keyed on the call parameters; if it
    were a class-level mutable default, mutating one instance's cache would
    appear in every other instance.
    """
    mp = ag.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=1.0)

    od_a = LensCalc.from_mass_obj(mp)
    od_b = LensCalc.from_mass_obj(mp)

    assert od_a._zero_contour_cache == {}
    assert od_b._zero_contour_cache == {}

    od_a._zero_contour_cache[("tangential", (0.05, 0.05), 1e-6, 5)] = (
        "f-stand-in",
        "solver-stand-in",
    )
    assert od_b._zero_contour_cache == {}


def _patch_missing_jax_zero_contour(monkeypatch):
    """
    Make ``importlib.import_module("jax_zero_contour")`` raise as if the
    package were not installed, while leaving all other imports intact.
    Used by the soft-fail tests below.
    """
    real_import = importlib.import_module

    def fake_import(name, *args, **kwargs):
        if name == "jax_zero_contour":
            raise ModuleNotFoundError(f"No module named '{name}'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(_lens_calc_module.importlib, "import_module", fake_import)


def test__maybe_optional_dep_warn__logs_only_once_per_name(monkeypatch, caplog):
    _lens_calc_module._OPTIONAL_DEP_WARNED.discard("test_feature_once")
    _patch_missing_jax_zero_contour(monkeypatch)

    with caplog.at_level(logging.WARNING, logger=_lens_calc_module.__name__):
        first = _lens_calc_module._maybe_optional_dep_warn(
            "jax_zero_contour", "test_feature_once"
        )
        second = _lens_calc_module._maybe_optional_dep_warn(
            "jax_zero_contour", "test_feature_once"
        )

    assert first is True
    assert second is True
    matching = [r for r in caplog.records if "test_feature_once" in r.message]
    assert len(matching) == 1


def test__einstein_radius_jit_from__missing_jax_zero_contour__returns_nan_and_warns(
    monkeypatch, caplog
):
    """
    When ``jax_zero_contour`` isn't installed, ``einstein_radius_jit_from``
    must soft-fail to NaN with a single warning per process — not raise
    ``ModuleNotFoundError``, which would kill the post-fit metric write of
    an otherwise-converged search.
    """
    _lens_calc_module._OPTIONAL_DEP_WARNED.discard("einstein_radius_jit_from")
    _patch_missing_jax_zero_contour(monkeypatch)

    mp = ag.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=2.0)
    od = LensCalc.from_mass_obj(mp)

    with caplog.at_level(logging.WARNING, logger=_lens_calc_module.__name__):
        result = od.einstein_radius_jit_from(init_guess=[[1.0, 0.0]])

    assert math.isnan(result)
    matching = [
        r for r in caplog.records if "einstein_radius_jit_from" in r.message
    ]
    assert len(matching) == 1


def test__einstein_radius_jit_from__missing_dep__no_init_guess__returns_nan_and_warns(
    monkeypatch, caplog
):
    """
    The soft-fail early-out precedes the seed search, so a call with no
    `init_guess` must behave exactly as the seeded call does when
    `jax_zero_contour` is missing: NaN back, one warning, and no attempt to
    import JAX or run `_seed_via_coarse_grid_argmin` (625 Hessians thrown
    away would be a silly way to reach the same NaN).
    """
    _lens_calc_module._OPTIONAL_DEP_WARNED.discard("einstein_radius_jit_from")
    _patch_missing_jax_zero_contour(monkeypatch)

    mp = ag.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=2.0)
    od = LensCalc.from_mass_obj(mp)

    def _fail(*args, **kwargs):
        raise AssertionError("seed search ran despite the missing-dependency early-out")

    monkeypatch.setattr(od, "_seed_via_coarse_grid_argmin", _fail)

    with caplog.at_level(logging.WARNING, logger=_lens_calc_module.__name__):
        result = od.einstein_radius_jit_from()

    assert math.isnan(result)
    matching = [r for r in caplog.records if "einstein_radius_jit_from" in r.message]
    assert len(matching) == 1


def test__tangential_critical_curve_list_via_zero_contour__missing_dep__returns_empty(
    monkeypatch, caplog
):
    """
    Parallel soft-fail check for the critical-curve helper. With
    ``jax_zero_contour`` missing, ``_critical_curve_list_via_zero_contour``
    returns ``[]`` (matching the existing ``ValueError → []`` early-out at
    line 1167) with a single warning per process.
    """
    _lens_calc_module._OPTIONAL_DEP_WARNED.discard(
        "critical_curve_list_via_zero_contour"
    )
    _patch_missing_jax_zero_contour(monkeypatch)

    mp = ag.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=2.0)
    od = LensCalc.from_mass_obj(mp)

    with caplog.at_level(logging.WARNING, logger=_lens_calc_module.__name__):
        result = od.tangential_critical_curve_list_via_zero_contour_from(
            init_guess=[[1.0, 0.0]]
        )

    assert result == []
    matching = [
        r
        for r in caplog.records
        if "critical_curve_list_via_zero_contour" in r.message
    ]
    assert len(matching) == 1


def test__eigen_value_from__product_is_the_determinant__gradient_is_finite_without_shear():
    from autogalaxy.operate.lens_calc import eigen_value_from

    # The components of a Jacobian with a rotation of 0.05.
    hessian = (0.3, 0.25, 0.15, 0.6)
    tangential, radial = (eigen_value_from(*hessian, sign=sign) for sign in (-1.0, 1.0))

    assert tangential * radial == pytest.approx(
        (1.0 - 0.3) * (1.0 - 0.6) - 0.25 * 0.15, abs=1.0e-14
    )
    assert eigen_value_from(0.3, 0.1, -0.1, 0.3, sign=-1.0) == pytest.approx(0.7)

    jax = pytest.importorskip("jax")

    gradient = jax.grad(
        lambda h: eigen_value_from(h, 0.0, 0.0, 0.3, sign=-1.0, xp=jax.numpy)
    )(0.3)
    assert np.isfinite(gradient)


def test__tangential_critical_curve__two_lens_planes__determinant_is_zero_on_the_curve():
    # The deflections of two lens planes have a rotation, so their Jacobian is not symmetric.
    foreground = ag.mp.Isothermal(ell_comps=(0.1, 0.05), einstein_radius=1.2)
    background = ag.mp.Isothermal(
        centre=(0.6, 0.9), ell_comps=(-0.1, 0.15), einstein_radius=0.4
    )

    def deflections_yx_2d_from(grid, xp=np):
        foreground_deflections = foreground.deflections_yx_2d_from(grid=grid).array
        grid_background = ag.Grid2DIrregular(
            values=np.array(grid) - 0.5 * foreground_deflections
        )
        return ag.VectorYX2DIrregular(
            values=foreground_deflections
            + background.deflections_yx_2d_from(grid=grid_background).array,
            grid=grid,
        )

    lens_calc = LensCalc(deflections_yx_2d_from=deflections_yx_2d_from)

    curve = max(
        lens_calc.tangential_critical_curve_list_from(
            grid=ag.Grid2D.uniform(shape_native=(120, 120), pixel_scales=0.04),
            pixel_scale=0.04,
        ),
        key=len,
    )

    hessian_yy, hessian_xy, hessian_yx, hessian_xx = lens_calc.hessian_from(
        grid=ag.Grid2DIrregular(values=curve)
    )
    determinant = (1.0 - hessian_yy) * (1.0 - hessian_xx) - hessian_xy * hessian_yx

    assert np.abs(hessian_xy - hessian_yx).max() > 1.0e-2
    assert np.median(np.abs(determinant)) < 1.0e-3


def _lens_calc_two_planes(foreground, background, scaling_factor=0.8):
    """The ``LensCalc`` of two lens planes, whose foreground deflects the background's grid by ``scaling_factor``."""

    def deflections_yx_2d_from(grid, xp=np):
        foreground_deflections = foreground.deflections_yx_2d_from(grid=grid).array
        grid_background = ag.Grid2DIrregular(
            values=np.array(grid) - scaling_factor * foreground_deflections
        )
        return ag.VectorYX2DIrregular(
            values=foreground_deflections
            + background.deflections_yx_2d_from(grid=grid_background).array,
            grid=grid,
        )

    return LensCalc(deflections_yx_2d_from=deflections_yx_2d_from)


@pytest.mark.parametrize("mask_centre", [(0.0, 0.0), (0.5, -0.5)])
def test__critical_curves__two_lens_planes__loops_with_complex_eigen_values_removed(
    mask_centre,
):
    lens_calc = _lens_calc_two_planes(
        foreground=ag.mp.Isothermal(ell_comps=(0.1, -0.1), einstein_radius=1.5),
        background=ag.mp.NFWSph(centre=(0.1, 0.4), kappa_s=0.37, scale_radius=2.6),
    )

    # There are two tangential contours. The small one has complex eigen values along most of its length.
    grid = ag.Grid2D.uniform(shape_native=(180, 180), pixel_scales=0.05)
    contour_list = lens_calc.contour_list_from(
        grid=grid, contour_array=lens_calc.tangential_eigen_value_from(grid=grid)
    )
    assert len(contour_list) == 2

    # The result does not depend on the mask, whose centre moves the evaluation grid.
    grid = ag.Grid2D.from_mask(
        ag.Mask2D.circular(
            shape_native=(100, 100), pixel_scales=0.1, radius=4.0, centre=mask_centre
        )
    )
    curve_list = lens_calc.tangential_critical_curve_list_from(grid=grid)
    assert len(curve_list) == 1
    assert len(curve_list[0]) == max(len(contour) for contour in contour_list)

    (einstein_radius,) = lens_calc.einstein_radius_list_from(grid=grid)
    assert lens_calc.einstein_radius_from(grid=grid) == einstein_radius

    # The radial critical curves cross the same region, but are real along most of their length.
    assert len(lens_calc.radial_critical_curve_list_from(grid=grid)) == 2


def _lens_calc_rotating():
    """
    Deflections with a convergence of ``1.2 - 0.4 r^2``, a shear of ``0.2 r^2`` and a constant rotation of 0.5.

    The convergence is one at ``r = 0.5 ** 0.5``, where the rotation exceeds the shear: the eigen values are complex
    and the determinant is 0.24. It is not zero anywhere, so there are no critical curves.
    """

    def deflections_yx_2d_from(grid, xp=np):
        values = grid.array if hasattr(grid, "array") else grid
        y, x = values[:, 0], values[:, 1]
        radial = 1.2 - 0.2 * (y**2 + x**2)
        deflections = xp.stack((radial * y + 0.5 * x, radial * x - 0.5 * y), axis=-1)
        if xp is np:
            return ag.VectorYX2DIrregular(values=deflections, grid=grid)
        return deflections

    return LensCalc(deflections_yx_2d_from=deflections_yx_2d_from)


def test__critical_curves__complex_eigen_values_everywhere__no_curves():
    lens_calc = _lens_calc_rotating()
    grid = ag.Grid2D.uniform(shape_native=(30, 30), pixel_scales=0.1)

    assert lens_calc.tangential_eigen_value_from(grid=grid).native.array.min() < 0.0
    assert lens_calc.tangential_critical_curve_list_from(grid=grid) == []
    assert lens_calc.radial_critical_curve_list_from(grid=grid) == []
    assert lens_calc.einstein_radius_from(grid=grid) == 0.0
    assert lens_calc.einstein_mass_angular_from(grid=grid) == 0.0


def test__critical_curves_via_zero_contour__complex_eigen_values_everywhere__no_curves():
    pytest.importorskip("jax_zero_contour")

    lens_calc = _lens_calc_rotating()

    init_guess = [[0.7, 0.0]]
    assert (
        lens_calc.tangential_critical_curve_list_via_zero_contour_from(
            init_guess=init_guess
        )
        == []
    )
    assert (
        lens_calc.einstein_radius_via_zero_contour_from(init_guess=init_guess) == 0.0
    )


def _galaxies_with_two_critical_curves():
    """Two isothermal lenses with separate critical curves. The larger is lower, so it is not found first."""
    return ag.Galaxies(
        galaxies=[
            ag.Galaxy(
                redshift=0.5,
                mass=ag.mp.IsothermalSph(centre=(3.0, 0.0), einstein_radius=0.6),
            ),
            ag.Galaxy(
                redshift=0.5,
                mass=ag.mp.IsothermalSph(centre=(-2.0, 0.0), einstein_radius=1.2),
            ),
        ]
    )


def test__einstein_radius_and_mass__several_critical_curves__largest_is_used():
    lens_calc = LensCalc.from_mass_obj(_galaxies_with_two_critical_curves())
    grid = ag.Grid2D.uniform(shape_native=(100, 100), pixel_scales=0.1)

    einstein_radius_list = lens_calc.einstein_radius_list_from(grid=grid)
    assert len(einstein_radius_list) == 2
    assert einstein_radius_list[0] < einstein_radius_list[1]

    einstein_radius = lens_calc.einstein_radius_from(grid=grid)
    assert einstein_radius == einstein_radius_list[1]
    assert lens_calc.einstein_mass_angular_from(grid=grid) == pytest.approx(
        np.pi * einstein_radius**2, rel=1.0e-12
    )


def test__einstein_radius_via_zero_contour__several_critical_curves__largest_is_used():
    pytest.importorskip("jax_zero_contour")

    lens_calc = LensCalc.from_mass_obj(_galaxies_with_two_critical_curves())
    grid = ag.Grid2D.uniform(shape_native=(100, 100), pixel_scales=0.1)

    einstein_radius = lens_calc.einstein_radius_from(grid=grid)

    # Two seeds are on the larger curve, which is only counted once.
    assert lens_calc.einstein_radius_via_zero_contour_from(
        init_guess=[[3.6, 0.0], [-0.8, 0.0], [-3.2, 0.0]]
    ) == pytest.approx(einstein_radius, rel=1.0e-2)
    assert float(
        lens_calc.einstein_radius_jit_from(seed_grid_extent=5.0)
    ) == pytest.approx(einstein_radius, rel=1.0e-2)


def test__einstein_radius_jit_from__agrees_with_marching_squares_and_has_a_gradient():
    pytest.importorskip("jax_zero_contour")
    jax = pytest.importorskip("jax")

    def lens_calc_from(einstein_radius):
        return LensCalc.from_mass_obj(
            ag.mp.Isothermal(
                centre=(0.0, 0.0),
                einstein_radius=einstein_radius,
                ell_comps=(0.1, 0.05),
            )
        )

    def einstein_radius_from(einstein_radius):
        return lens_calc_from(einstein_radius).einstein_radius_jit_from()

    value, gradient = jax.jit(jax.value_and_grad(einstein_radius_from))(1.5)

    grid = ag.Grid2D.uniform(shape_native=(100, 100), pixel_scales=0.05)
    assert float(value) == pytest.approx(
        lens_calc_from(1.5).einstein_radius_from(grid=grid), rel=1.0e-4
    )

    # The Einstein radius of an SIE is proportional to its `einstein_radius` parameter.
    assert float(gradient) == pytest.approx(float(value) / 1.5, rel=1.0e-3)


def test__area_within_padded_paths_from__closes_the_path_and_skips_nans():
    jnp = pytest.importorskip("jax.numpy")
    from autogalaxy.operate.lens_calc import area_within_padded_paths_from

    angles = np.linspace(0.0, 2.0 * np.pi, 100, endpoint=False)
    circle = 1.3 * np.stack((np.sin(angles), np.cos(angles)), axis=1) + 5.0
    delta = 2.0 * 1.3 * np.sin(np.pi / 100)

    paths = np.full((3, 120, 2), np.nan)
    paths[0, :100] = circle
    paths[1, 10:60] = circle[:50]
    paths[1, 65:115] = circle[50:]

    area = area_within_padded_paths_from(jnp.array(paths), delta=delta)

    assert np.asarray(area) == pytest.approx(
        [np.pi * 1.3**2, np.pi * 1.3**2, 0.0], rel=1.0e-5
    )


def test__seed_via_coarse_grid_argmin__several_critical_curves__seed_on_the_largest():
    # The cell with the smallest eigen value of the whole grid is next to the smaller curve.
    seed = LensCalc.from_mass_obj(
        _galaxies_with_two_critical_curves()
    )._seed_via_coarse_grid_argmin(grid_extent=5.0, xp=np)

    assert np.hypot(seed[0, 0] + 2.0, seed[0, 1]) < 2.0


def test__largest_region_boundary_from__ignores_smaller_regions_and_holes():
    from autogalaxy.operate.lens_calc import largest_region_boundary_from

    is_region = np.zeros((9, 12), dtype=bool)
    is_region[1:8, 1:8] = True
    is_region[3:6, 3:6] = False  # a hole
    is_region[2:4, 9:11] = True  # a smaller region

    expected = np.zeros((9, 12), dtype=bool)
    expected[1:8, 1:8] = True
    expected[2:7, 2:7] = False
    expected[0, 1:8] = expected[8, 1:8] = True
    expected[1:8, 0] = expected[1:8, 8] = True

    assert (largest_region_boundary_from(is_region) == expected).all()
    assert not largest_region_boundary_from(np.zeros((4, 4), dtype=bool)).any()


@pytest.mark.parametrize(
    "mass",
    [
        ag.mp.Isothermal(
            centre=(0.1, -0.05), ell_comps=(0.2, 0.1), einstein_radius=1.2
        ),
        ag.mp.NFW(ell_comps=(0.1, 0.2), kappa_s=0.2, scale_radius=5.0),
        ag.mp.PowerLaw(ell_comps=(0.1, 0.05), einstein_radius=1.1, slope=1.8),
    ],
)
@pytest.mark.parametrize("uniform", [True, False])
def test__hessian_from__jax__matches_the_derivative_of_every_point_alone(mass, uniform):
    """
    The JAX Hessian differentiates the deflections of the whole grid at once. It equals the Jacobian of the
    deflections of each coordinate evaluated on its own, for uniform and irregular grids and under `jax.jit`.
    """
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    grid = ag.Grid2D.uniform(shape_native=(6, 5), pixel_scales=0.37)
    if not uniform:
        grid = ag.Grid2DIrregular(values=np.array(grid.array))

    lens_calc = LensCalc.from_mass_obj(mass)

    hessian = jax.jit(lambda: lens_calc.hessian_from(grid=grid, xp=jnp))()

    # Compiled once and called with one coordinate at a time.
    jacobian_from = jax.jit(
        jax.jacfwd(
            lambda y, x: lens_calc.deflections_yx_scalar(y, x, (0.37, 0.37)),
            argnums=(0, 1),
        )
    )

    for i, (y, x) in enumerate(np.array(grid.array)):
        (yy, xy), (yx, xx) = np.array(jacobian_from(jnp.array(y), jnp.array(x)))

        assert [float(component[i]) for component in hessian] == pytest.approx(
            [yy, xy, yx, xx], rel=1.0e-10, abs=1.0e-12
        )
