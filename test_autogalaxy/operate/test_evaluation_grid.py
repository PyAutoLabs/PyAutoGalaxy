"""Physical field invariants for capped LensCalc evaluation grids."""

import numpy as np
import pytest

import autoarray as aa
import autogalaxy as ag
from autonerves import conf
from autogalaxy.operate.lens_calc import LensCalc, evaluation_grid


@evaluation_grid
def capture_grid(_, grid, pixel_scale):
    return grid, pixel_scale


def set_cap(monkeypatch, cap):
    monkeypatch.setitem(conf.instance["general"]["grid"], "max_evaluation_grid_size", cap)


def test_cluster_field_is_preserved_at_the_cap(monkeypatch):
    set_cap(monkeypatch, 1000)
    grid = aa.Grid2D.uniform(
        shape_native=(120, 120), pixel_scales=0.5, respect_small_datasets=False
    )
    result, spacing = capture_grid(None, grid, pixel_scale=0.05)
    assert result.shape_native == (1000, 1000)
    assert spacing == pytest.approx(0.06)
    assert result.pixel_scales == pytest.approx((0.06, 0.06))
    assert result.geometry.shape_native_scaled == pytest.approx((60.0, 60.0))
    assert result.origin == (0.0, 0.0)


@pytest.mark.parametrize("shape", [(4, 5), (5, 4), (8, 11), (11, 8)])
def test_both_axes_bounded_without_cropping_effective_zoom(monkeypatch, shape):
    set_cap(monkeypatch, 20)
    grid = aa.Grid2D.uniform(
        shape_native=shape, pixel_scales=1.0, respect_small_datasets=False
    )
    zoom = aa.Zoom2D(mask=grid.mask)
    wanted = np.array(zoom.shape_native) * grid.pixel_scale
    result, spacing = capture_grid(None, grid, pixel_scale=0.2)
    actual = np.array(result.geometry.shape_native_scaled)
    assert max(result.shape_native) == 20
    assert np.all(actual >= wanted - 1e-12)
    assert np.all(actual - wanted < spacing + 1e-12)
    assert result.origin == zoom.offset_scaled
    assert result.pixel_scales == pytest.approx((spacing, spacing))
    assert max(actual) == pytest.approx(max(wanted))


def test_masked_shifted_zoom_keeps_effective_centre_when_capped(monkeypatch):
    mask_values = np.ones((9, 11), dtype=bool)
    mask_values[1:6, 5:9] = False
    mask = aa.Mask2D(mask=mask_values, pixel_scales=0.3, origin=(1.2, -0.7))
    grid = aa.Grid2D.from_mask(mask=mask)
    zoom = aa.Zoom2D(mask=mask)
    set_cap(monkeypatch, 100)
    uncapped, _ = capture_grid(None, grid, pixel_scale=0.03)
    set_cap(monkeypatch, 20)
    capped, spacing = capture_grid(None, grid, pixel_scale=0.03)
    # The unmasked pixels are rows 1 to 5 and columns 5 to 8, which are offset by (0.3, 0.45) from the mask's centre.
    assert zoom.offset_scaled == pytest.approx((0.3, 0.45))
    assert capped.origin == uncapped.origin
    assert capped.origin == pytest.approx((1.5, -0.25))
    actual = np.array(capped.geometry.shape_native_scaled)
    wanted = np.array(zoom.shape_native) * grid.pixel_scale
    assert max(capped.shape_native) == 20
    assert np.all(actual >= wanted - 1e-12)
    assert np.all(actual - wanted < spacing + 1e-12)


def test_below_cap_keeps_requested_spacing_and_existing_rounding(monkeypatch):
    set_cap(monkeypatch, 1000)
    grid = aa.Grid2D.uniform(
        shape_native=(5, 4), pixel_scales=0.3, respect_small_datasets=False
    )
    result, spacing = capture_grid(None, grid, pixel_scale=0.2)
    assert result.shape_native == (7, 5)
    assert spacing == 0.2
    assert result.pixel_scales == (0.2, 0.2)
    assert result.is_evaluation_grid


def test_existing_evaluation_grid_is_passed_through(monkeypatch):
    set_cap(monkeypatch, 2)
    grid = aa.Grid2D.uniform(
        shape_native=(5, 5), pixel_scales=0.3, respect_small_datasets=False
    )
    grid.is_evaluation_grid = True
    result, spacing = capture_grid(None, grid, pixel_scale=0.05)
    assert result is grid
    assert spacing == 0.05


@pytest.mark.parametrize("centre", [(0.0, 0.0), (0.1, 0.1), (0.3, -0.2), (1.0, 1.0)])
def test_caustics_do_not_depend_on_where_the_mask_is_centred(monkeypatch, centre):
    """
    The zoom of a mask which is not centred on (0.0, 0.0) puts the evaluation grid at a non-zero origin. The critical
    curves must include this origin: if they are offset from the lens they are ray-traced to the wrong caustics, whose
    semi-axes are too large.
    """
    set_cap(monkeypatch, 1000)

    lens_calc = LensCalc.from_mass_obj(
        ag.mp.Isothermal(
            centre=(0.1, 0.1), einstein_radius=1.2, ell_comps=(0.10, 0.124)
        )
    )

    grid = aa.Grid2D.uniform(shape_native=(100, 100), pixel_scales=0.1)
    masked_grid = aa.Grid2D.from_mask(
        mask=aa.Mask2D.circular(
            shape_native=(100, 100), pixel_scales=0.1, radius=3.5, centre=centre
        )
    )

    def extent_from(curve_list):
        assert len(curve_list) == 1
        y, x = np.array(curve_list[0].array).T
        return y.min(), y.max(), x.min(), x.max()

    for curve_list_from in (
        lens_calc.tangential_critical_curve_list_from,
        lens_calc.tangential_caustic_list_from,
    ):
        assert extent_from(curve_list_from(grid=masked_grid)) == pytest.approx(
            extent_from(curve_list_from(grid=grid)), abs=1.0e-3
        )


def grid_centred_on(centre, via_extent):
    if via_extent:
        y, x = centre
        return aa.Grid2D.from_extent(
            extent=(x - 2.95, x + 2.95, y - 2.95, y + 2.95), shape_native=(60, 60)
        )
    return aa.Grid2D.uniform(
        shape_native=(60, 60),
        pixel_scales=0.1,
        origin=centre,
        respect_small_datasets=False,
    )


@pytest.mark.parametrize("via_extent", [False, True])
def test_critical_curves_move_with_the_origin_of_the_grid(monkeypatch, via_extent):
    """
    A grid which is itself centred away from (0.0, 0.0), either with an origin or as a `Grid2D.from_extent` grid (whose
    origin is recorded as (0.0, 0.0)), is evaluated around its own centre and not around (0.0, 0.0).
    """
    set_cap(monkeypatch, 1000)

    def extent_from(centre):
        lens_calc = LensCalc.from_mass_obj(
            ag.mp.Isothermal(
                centre=centre, einstein_radius=1.2, ell_comps=(0.10, 0.124)
            )
        )
        (curve,) = lens_calc.tangential_critical_curve_list_from(
            grid=grid_centred_on(centre=centre, via_extent=via_extent)
        )
        offsets = np.array(curve.array) - centre
        return [*offsets.min(axis=0), *offsets.max(axis=0)]

    assert extent_from((2.5, 2.5)) == pytest.approx(
        extent_from((0.0, 0.0)), abs=1.0e-3
    )


def test_evaluation_grid_of_a_centred_extent_grid_has_no_rounding_shift(monkeypatch):
    set_cap(monkeypatch, 1000)
    result, _ = capture_grid(
        None, grid_centred_on(centre=(0.0, 0.0), via_extent=True), pixel_scale=0.05
    )
    assert result.origin == (0.0, 0.0)


def masked_grid_from(radius):
    return aa.Grid2D.from_mask(
        mask=aa.Mask2D.circular(
            shape_native=(200, 200), pixel_scales=0.05, radius=radius
        )
    )


@pytest.fixture
def sie():
    return ag.mp.Isothermal(
        centre=(0.0, 0.0), einstein_radius=1.5, ell_comps=(0.1, 0.05)
    )


@pytest.mark.parametrize("radius", [1.8, 1.6, 1.5, 1.4, 0.6])
def test_curves_cut_by_the_mask_are_completed(monkeypatch, sie, radius):
    """
    The critical curve reaches further than 1.6" from the centre, so the smaller masks cut it into open arcs, or are
    entirely inside it. The curve, its caustic and its Einstein radius must be those of a mask which contains it.
    """
    set_cap(monkeypatch, 1000)

    def curves_from(radius):
        lens_calc = LensCalc.from_mass_obj(sie)
        grid = masked_grid_from(radius=radius)
        (curve,) = lens_calc.tangential_critical_curve_list_from(grid=grid)
        (caustic,) = lens_calc.tangential_caustic_list_from(grid=grid)
        return (
            np.array(curve.array),
            np.array(caustic.array),
            lens_calc.einstein_radius_from(grid=grid),
            lens_calc.einstein_mass_angular_from(grid=grid),
        )

    for value, expected in zip(curves_from(radius), curves_from(3.5)):
        assert value == pytest.approx(expected, abs=1.0e-8)


def test_radial_curves_cut_by_the_mask_are_completed(monkeypatch):
    set_cap(monkeypatch, 1000)

    lens_calc = LensCalc.from_mass_obj(
        ag.mp.IsothermalCore(einstein_radius=1.5, core_radius=0.2, ell_comps=(0.1, 0.0))
    )

    def areas_from(radius):
        grid = masked_grid_from(radius=radius)
        return [
            *lens_calc.radial_critical_curve_area_list_from(grid=grid, pixel_scale=0.05),
            *lens_calc.area_within_curve_list_from(
                lens_calc.radial_caustic_list_from(grid=grid)
            ),
        ]

    expected = areas_from(radius=3.5)

    assert len(expected) == 2
    assert areas_from(radius=0.4) == pytest.approx(expected, rel=1.0e-8)


def test_curves_entirely_outside_the_mask_are_not_added(monkeypatch, sie):
    """
    The grid extends to 2.8" when the 1.4" mask cuts the curve of the main lens, and then contains the curve of a
    satellite 2.4" away, which the mask does not reach.
    """
    set_cap(monkeypatch, 1000)

    satellite = ag.mp.Isothermal(centre=(2.4, 0.0), einstein_radius=0.1)
    lens_calc = LensCalc.from_mass_obj(
        ag.Galaxies(
            galaxies=[ag.Galaxy(redshift=0.5, mass=sie, satellite=satellite)]
        )
    )

    everything = lens_calc.einstein_radius_list_from(grid=masked_grid_from(radius=3.5))
    cut = lens_calc.einstein_radius_list_from(grid=masked_grid_from(radius=1.4))

    assert len(everything) == 2
    assert cut == pytest.approx([max(everything)], rel=1.0e-8)


def test_closed_curves_do_not_extend_the_grid(monkeypatch, sie):
    set_cap(monkeypatch, 1000)

    lens_calc = LensCalc.from_mass_obj(sie)
    shapes = []
    hessian_from = lens_calc.hessian_from

    def recorded_hessian_from(grid, xp=np):
        shapes.append(grid.shape_native)
        return hessian_from(grid=grid, xp=xp)

    monkeypatch.setattr(lens_calc, "hessian_from", recorded_hessian_from)

    lens_calc.einstein_radius_from(grid=masked_grid_from(radius=1.8))
    assert shapes == [(72, 72)]


@pytest.mark.parametrize("cap, radius", [(100, 1.4), (1000, 0.2)])
def test_curves_which_cannot_be_completed_give_a_warning(monkeypatch, sie, cap, radius):
    """Either the extended grid would exceed the maximum size, or four times the size is not enough."""
    set_cap(monkeypatch, cap)

    with pytest.warns(UserWarning, match="tangential critical curves extend beyond"):
        LensCalc.from_mass_obj(sie).einstein_radius_from(
            grid=masked_grid_from(radius=radius)
        )


def lens_calc_with_neighbour_from(einstein_radius, neighbour_centre):
    return LensCalc.from_mass_obj(
        ag.Galaxies(
            galaxies=[
                ag.Galaxy(
                    redshift=0.5,
                    mass=ag.mp.IsothermalSph(einstein_radius=einstein_radius),
                    neighbour=ag.mp.IsothermalSph(
                        centre=neighbour_centre, einstein_radius=1.5
                    ),
                )
            ]
        )
    )


def test_neighbour_in_the_corner_outside_a_circular_mask_is_ignored(monkeypatch):
    """
    The curve of the neighbour is cut by the corner of the square around the mask, but does not reach the mask. The
    Einstein radius is that of the lens and not that of the larger neighbour.
    """
    set_cap(monkeypatch, 1000)

    lens_calc = lens_calc_with_neighbour_from(
        einstein_radius=0.8, neighbour_centre=(3.8, 3.8)
    )
    grid = masked_grid_from(radius=3.0)

    assert lens_calc.einstein_radius_list_from(grid=grid) == pytest.approx(
        [0.97], abs=1.0e-3
    )
    assert lens_calc.einstein_radius_from(grid=grid) == pytest.approx(0.97, abs=1.0e-3)


def test_neighbour_partly_inside_the_mask_is_used_with_a_warning(monkeypatch):
    set_cap(monkeypatch, 1000)

    lens_calc = lens_calc_with_neighbour_from(
        einstein_radius=0.8, neighbour_centre=(0.0, 4.6)
    )

    expected = lens_calc.einstein_radius_from(
        grid=aa.Grid2D.uniform(shape_native=(300, 300), pixel_scales=0.05)
    )

    with pytest.warns(UserWarning, match="may be that of a neighbouring galaxy"):
        einstein_radius = lens_calc.einstein_radius_from(grid=masked_grid_from(3.0))

    assert einstein_radius == pytest.approx(expected, rel=1.0e-8)


def test_completed_curve_which_starts_at_a_pixel_of_zero_is_kept(monkeypatch, sie):
    """The first point of the contour is then on this pixel, which is in no region of negative eigen value."""
    from skimage import measure

    set_cap(monkeypatch, 1000)

    lens_calc = LensCalc.from_mass_obj(sie)
    eigen_value_from = lens_calc.tangential_eigen_value_from

    def eigen_value_with_zero_from(grid, xp=np):
        values = np.array(eigen_value_from(grid=grid).native.array)
        if values.shape[0] > 60:
            y, x = np.rint(measure.find_contours(values, 0)[0][0]).astype(int)
            values[y, x] = 0.0
            start = measure.find_contours(values, 0)[0][0]
            assert np.array_equal(start, np.rint(start))
        return aa.Array2D(values=values, mask=grid.mask)

    monkeypatch.setattr(
        lens_calc, "tangential_eigen_value_from", eigen_value_with_zero_from
    )

    assert lens_calc.einstein_radius_from(
        grid=masked_grid_from(radius=1.4)
    ) == pytest.approx(1.4906, abs=1.0e-2)
