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
