"""
The NumPy eigen values compute the lensing Hessian once, and a `LensCalc` reuses it across calls on the same
evaluation grid. The outputs must be bit-identical to the original two-Hessian, uncached path, and the JAX path
must be untouched.
"""
import numpy as np
import pytest

import autoarray as aa
import autogalaxy as ag
from autogalaxy.operate.lens_calc import LensCalc
from autogalaxy.util import plot_utils


def _tangential_eigen_value_uncached(self, grid, xp=np):
    # The original implementation: two Hessians, no cache.
    convergence = self.convergence_2d_via_hessian_from(grid=grid, xp=xp)
    shear_yx = self.shear_yx_2d_via_hessian_from(grid=grid, xp=xp)
    return aa.Array2D(values=1 - convergence - shear_yx.magnitudes, mask=grid.mask)


def _radial_eigen_value_uncached(self, grid, xp=np):
    convergence = self.convergence_2d_via_hessian_from(grid=grid, xp=xp)
    shear = self.shear_yx_2d_via_hessian_from(grid=grid, xp=xp)
    return aa.Array2D(values=1 - convergence + shear.magnitudes, mask=grid.mask)


@pytest.fixture(name="grid")
def make_grid():
    # Resampled by the evaluation_grid decorator to 0.05" pixels (160 x 160). Its 0.2" pixel scale is the
    # threshold of the radial-curve area check, which the fixture galaxy's radial curve (0.39") passes.
    return ag.Grid2D.uniform(shape_native=(40, 40), pixel_scales=0.2)


@pytest.fixture(name="galaxy")
def make_galaxy():
    # A cored isothermal plus shear has both a tangential and a radial critical curve.
    return ag.Galaxy(
        redshift=0.5,
        mass=ag.mp.IsothermalCore(
            centre=(0.05, -0.03),
            ell_comps=(0.1, 0.05),
            einstein_radius=1.2,
            core_radius=0.3,
        ),
        shear=ag.mp.ExternalShear(gamma_1=0.02, gamma_2=-0.01),
    )


@pytest.fixture(name="galaxies")
def make_galaxies(galaxy):
    return ag.Galaxies(
        galaxies=[
            galaxy,
            ag.Galaxy(
                redshift=0.5,
                mass=ag.mp.IsothermalSph(centre=(1.0, 1.0), einstein_radius=0.3),
            ),
        ]
    )


@pytest.fixture(name="count_hessians")
def make_count_hessians(monkeypatch):
    calls = []
    original = LensCalc.hessian_from

    def hessian_from(self, grid, xp=np):
        calls.append(xp)
        return original(self, grid, xp=xp)

    monkeypatch.setattr(LensCalc, "hessian_from", hessian_from)
    return calls


@pytest.fixture(name="marching_squares")
def make_marching_squares(monkeypatch):
    monkeypatch.setattr(plot_utils, "_critical_curves_method", lambda: "marching_squares")


def _uncached(monkeypatch):
    monkeypatch.setattr(
        LensCalc, "tangential_eigen_value_from", _tangential_eigen_value_uncached
    )
    monkeypatch.setattr(LensCalc, "radial_eigen_value_from", _radial_eigen_value_uncached)


def _assert_curve_lists_equal(list_a, list_b):
    if list_a is None or list_b is None:
        assert list_a is None and list_b is None
        return
    assert len(list_a) == len(list_b)
    for a, b in zip(list_a, list_b):
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test__eigen_values__one_hessian_each__bit_identical_to_two_hessian_path(
    galaxy, count_hessians
):
    grid = ag.Grid2D.uniform(shape_native=(20, 20), pixel_scales=0.1)
    lens_calc = LensCalc.from_mass_obj(galaxy)

    tangential = lens_calc.tangential_eigen_value_from(grid=grid)
    radial = lens_calc.radial_eigen_value_from(grid=grid)

    # Not an evaluation grid, so no caching: one Hessian per eigen value.
    assert len(count_hessians) == 2

    assert np.array_equal(
        tangential.array, _tangential_eigen_value_uncached(lens_calc, grid).array
    )
    assert np.array_equal(
        radial.array, _radial_eigen_value_uncached(lens_calc, grid).array
    )
    assert isinstance(tangential, aa.Array2D)


def test__evaluation_grid__hessian_reused_across_curves_and_area(
    galaxy, grid, count_hessians
):
    lens_calc = LensCalc.from_mass_obj(galaxy)

    lens_calc.tangential_critical_curve_list_from(grid=grid)
    lens_calc.radial_critical_curve_area_list_from(grid=grid)
    lens_calc.radial_critical_curve_list_from(grid=grid)
    lens_calc.tangential_caustic_list_from(grid=grid)
    lens_calc.radial_caustic_list_from(grid=grid)

    assert len(count_hessians) == 1

    # A different evaluation grid is computed afresh.
    lens_calc.tangential_critical_curve_list_from(grid=grid, pixel_scale=0.1)
    assert len(count_hessians) == 2

    # A new LensCalc has its own cache.
    LensCalc.from_mass_obj(galaxy).tangential_critical_curve_list_from(grid=grid)
    assert len(count_hessians) == 3


def test__evaluation_grid__same_key_different_values__not_reused(galaxy, count_hessians):
    lens_calc = LensCalc.from_mass_obj(galaxy)

    grid_0 = ag.Grid2D.uniform(shape_native=(10, 10), pixel_scales=0.1)
    grid_0.is_evaluation_grid = True

    shifted = np.asarray(grid_0.array) + 1.0e-3
    grid_1 = ag.Grid2D(values=shifted, mask=grid_0.mask)
    grid_1.is_evaluation_grid = True

    lens_calc.tangential_eigen_value_from(grid=grid_0)
    lens_calc.tangential_eigen_value_from(grid=grid_1)

    assert len(count_hessians) == 2


@pytest.mark.parametrize("mass_obj_name", ["galaxy", "galaxies"])
def test__curves_and_caustics__equal_uncached_path(
    mass_obj_name, grid, request, monkeypatch
):
    mass_obj = request.getfixturevalue(mass_obj_name)

    lens_calc = LensCalc.from_mass_obj(mass_obj)
    tangential = lens_calc.tangential_eigen_value_from(grid=grid)
    tan_cc = lens_calc.tangential_critical_curve_list_from(grid=grid)
    rad_cc = lens_calc.radial_critical_curve_list_from(grid=grid)
    tan_ca = lens_calc.tangential_caustic_list_from(grid=grid)
    rad_ca = lens_calc.radial_caustic_list_from(grid=grid)

    assert len(tan_cc) > 0
    assert len(rad_cc) > 0

    _uncached(monkeypatch)
    lens_calc_uncached = LensCalc.from_mass_obj(mass_obj)

    assert np.array_equal(
        tangential.array, lens_calc_uncached.tangential_eigen_value_from(grid=grid).array
    )
    _assert_curve_lists_equal(
        tan_cc, lens_calc_uncached.tangential_critical_curve_list_from(grid=grid)
    )
    _assert_curve_lists_equal(
        rad_cc, lens_calc_uncached.radial_critical_curve_list_from(grid=grid)
    )
    _assert_curve_lists_equal(
        tan_ca, lens_calc_uncached.tangential_caustic_list_from(grid=grid)
    )
    _assert_curve_lists_equal(
        rad_ca, lens_calc_uncached.radial_caustic_list_from(grid=grid)
    )


@pytest.mark.parametrize("mass_obj_name", ["galaxy", "galaxies"])
def test__critical_curves_and_caustics_from__one_hessian__equals_separate_helpers(
    mass_obj_name, grid, request, monkeypatch, marching_squares, count_hessians
):
    mass_obj = request.getfixturevalue(mass_obj_name)

    tan_cc, rad_cc, tan_ca, rad_ca = plot_utils._critical_curves_and_caustics_from(
        mass_obj, grid
    )

    assert len(count_hessians) == 1
    assert len(tan_cc) > 0
    assert rad_cc is not None and len(rad_cc) > 0

    _uncached(monkeypatch)
    expected_tan_cc, expected_rad_cc = plot_utils._critical_curves_from(mass_obj, grid)
    expected_tan_ca, expected_rad_ca = plot_utils._caustics_from(mass_obj, grid)

    _assert_curve_lists_equal(tan_cc, expected_tan_cc)
    _assert_curve_lists_equal(rad_cc, expected_rad_cc)
    _assert_curve_lists_equal(tan_ca, expected_tan_ca)
    _assert_curve_lists_equal(rad_ca, expected_rad_ca)


def test__critical_curves_and_caustics_from__radial_area_gate_kept(
    galaxy, marching_squares
):
    # On 1" pixels the 0.39" radial curve fails the area check: _critical_curves_from returns None for
    # it, while _caustics_from still traces it.
    grid = ag.Grid2D.uniform(shape_native=(8, 8), pixel_scales=1.0)

    tan_cc, rad_cc, tan_ca, rad_ca = plot_utils._critical_curves_and_caustics_from(
        galaxy, grid
    )

    expected_tan_cc, expected_rad_cc = plot_utils._critical_curves_from(galaxy, grid)
    expected_tan_ca, expected_rad_ca = plot_utils._caustics_from(galaxy, grid)

    assert expected_rad_cc is None
    assert len(expected_rad_ca) > 0

    _assert_curve_lists_equal(tan_cc, expected_tan_cc)
    _assert_curve_lists_equal(rad_cc, expected_rad_cc)
    _assert_curve_lists_equal(tan_ca, expected_tan_ca)
    _assert_curve_lists_equal(rad_ca, expected_rad_ca)


def test__critical_curves_and_caustics_from__fast_plots(galaxy, grid, monkeypatch):
    monkeypatch.setenv("PYAUTO_FAST_PLOTS", "1")

    assert plot_utils._critical_curves_and_caustics_from(galaxy, grid) == (
        [],
        [],
        [],
        [],
    )


def test__separate_helpers__one_hessian_each(
    galaxy, grid, marching_squares, count_hessians
):
    plot_utils._critical_curves_from(galaxy, grid)
    assert len(count_hessians) == 1

    plot_utils._caustics_from(galaxy, grid)
    assert len(count_hessians) == 2


def test__jax_path__unchanged__no_cache(galaxy, count_hessians):
    jnp = pytest.importorskip("jax.numpy")

    grid = ag.Grid2D.uniform(shape_native=(4, 4), pixel_scales=0.3)
    grid.is_evaluation_grid = True
    lens_calc = LensCalc.from_mass_obj(galaxy)

    tangential = lens_calc.tangential_eigen_value_from(grid=grid, xp=jnp)
    radial = lens_calc.radial_eigen_value_from(grid=grid, xp=jnp)

    # The JAX path still calls hessian_from from both the convergence and the shear, and never caches.
    assert count_hessians == [jnp] * 4
    assert lens_calc._evaluation_grid_hessian is None

    hessian_yy, hessian_xy, hessian_yx, hessian_xx = lens_calc.hessian_from(
        grid=grid, xp=jnp
    )
    convergence = 0.5 * (hessian_yy + hessian_xx)
    shear = jnp.sqrt(hessian_xy**2 + (0.5 * (hessian_xx - hessian_yy)) ** 2)

    assert np.allclose(np.asarray(tangential), np.asarray(1 - convergence - shear))
    assert np.allclose(np.asarray(radial), np.asarray(1 - convergence + shear))
    assert not isinstance(tangential, aa.Array2D)
