"""
`LensCalc.hessian_from` keeps a small content-keyed cache: a repeat call for the same mass-object content,
`LensCalc` configuration, grid and `xp` returns the same values without recomputing them, even through a different
`LensCalc` or a separately built but equal mass object. Any change of content misses, results are bit-identical to
the uncached calculation, and under `jax.jit` the cache is bypassed.
"""
import numpy as np
import pytest

import autoarray as aa
import autogalaxy as ag
from autogalaxy.operate import lens_calc as lens_calc_module
from autogalaxy.operate.lens_calc import LensCalc, _HessianCache, hessian_cache_clear


def _galaxy(einstein_radius=1.2, redshift=0.5, centre=(0.05, -0.03), gamma_1=0.02):
    return ag.Galaxy(
        redshift=redshift,
        mass=ag.mp.IsothermalCore(
            centre=centre,
            ell_comps=(0.1, 0.05),
            einstein_radius=einstein_radius,
            core_radius=0.3,
        ),
        shear=ag.mp.ExternalShear(gamma_1=gamma_1, gamma_2=-0.01),
    )


@pytest.fixture(name="grid")
def make_grid():
    return aa.Grid2DIrregular(values=[(0.5, 1.0), (-1.1, 0.3), (0.9, -0.7)])


@pytest.fixture(name="computes")
def make_computes(monkeypatch):
    """Counts the real (uncached) Hessian calculations."""
    calls = []
    richardson = LensCalc._hessian_via_richardson
    via_jax = LensCalc._hessian_via_jax

    def _richardson(self, grid, *args, **kwargs):
        calls.append("np")
        return richardson(self, grid, *args, **kwargs)

    def _via_jax(self, grid, xp):
        calls.append("jax")
        return via_jax(self, grid, xp)

    monkeypatch.setattr(LensCalc, "_hessian_via_richardson", _richardson)
    monkeypatch.setattr(LensCalc, "_hessian_via_jax", _via_jax)
    return calls


def _uncached(lens_calc, grid, xp=np):
    if xp is np:
        return lens_calc._hessian_via_richardson(grid=grid)
    return lens_calc._hessian_via_jax(grid=grid, xp=xp)


def _assert_identical(hessian_a, hessian_b):
    for a, b in zip(hessian_a, hessian_b):
        a, b = np.asarray(a), np.asarray(b)
        assert a.dtype == b.dtype
        assert np.array_equal(a, b)


def test__equal_content_separate_objects__hit__bit_identical(grid, computes):
    hessian = LensCalc.from_mass_obj(_galaxy()).hessian_from(grid=grid)
    repeat = LensCalc.from_mass_obj(_galaxy()).hessian_from(grid=grid)

    assert computes == ["np"]
    _assert_identical(hessian, repeat)
    _assert_identical(hessian, _uncached(LensCalc.from_mass_obj(_galaxy()), grid))


def test__returned_numpy_arrays_are_copies(grid):
    lens_calc = LensCalc.from_mass_obj(_galaxy())
    hessian = lens_calc.hessian_from(grid=grid)
    expected = [np.array(h, copy=True) for h in hessian]

    hessian[0][:] = 1.0e9

    _assert_identical(lens_calc.hessian_from(grid=grid), expected)


def test__jacobian_and_magnification_share_one_hessian(grid, computes):
    lens_calc = LensCalc.from_mass_obj(_galaxy())

    lens_calc.jacobian_from(grid=grid)
    LensCalc.from_mass_obj(_galaxy()).magnification_2d_via_hessian_from(grid=grid)

    assert computes == ["np"]


@pytest.mark.parametrize(
    "changed",
    [
        dict(einstein_radius=1.2000000001),
        dict(redshift=0.6),
        dict(centre=(0.05, -0.0300001)),
        dict(gamma_1=-0.02),
    ],
)
def test__each_parameter_change__misses(grid, computes, changed):
    LensCalc.from_mass_obj(_galaxy()).hessian_from(grid=grid)
    LensCalc.from_mass_obj(_galaxy(**changed)).hessian_from(grid=grid)

    assert computes == ["np", "np"]


def test__in_place_parameter_change__misses(grid, computes):
    galaxy = _galaxy()
    lens_calc = LensCalc.from_mass_obj(galaxy)
    lens_calc.hessian_from(grid=grid)

    galaxy.mass.einstein_radius = 1.3
    hessian = lens_calc.hessian_from(grid=grid)

    assert computes == ["np", "np"]
    _assert_identical(hessian, _uncached(LensCalc.from_mass_obj(_galaxy(1.3)), grid))


def test__negative_zero_parameter__misses(grid, computes):
    LensCalc.from_mass_obj(_galaxy(centre=(0.0, 0.0))).hessian_from(grid=grid)
    LensCalc.from_mass_obj(_galaxy(centre=(-0.0, 0.0))).hessian_from(grid=grid)

    assert computes == ["np", "np"]


def test__grid_change__misses(grid, computes):
    lens_calc = LensCalc.from_mass_obj(_galaxy())
    lens_calc.hessian_from(grid=grid)

    shifted = aa.Grid2DIrregular(values=np.asarray(grid.array) + 1.0e-12)
    lens_calc.hessian_from(grid=shifted)

    uniform = ag.Grid2D.uniform(shape_native=(3, 3), pixel_scales=0.1)
    lens_calc.hessian_from(grid=uniform)
    # Same coordinate values, different pixel scales.
    other_pixel_scales = ag.Grid2D(
        values=np.asarray(uniform.array),
        mask=ag.Mask2D.all_false(shape_native=(3, 3), pixel_scales=0.2),
    )
    lens_calc.hessian_from(grid=other_pixel_scales)

    assert computes == ["np", "np", "np", "np"]


def test__mass_object_type_and_method__key(grid, computes):
    galaxy = _galaxy()
    LensCalc.from_mass_obj(galaxy).hessian_from(grid=grid)
    LensCalc.from_mass_obj(ag.Galaxies(galaxies=[galaxy])).hessian_from(grid=grid)
    LensCalc.from_mass_obj(galaxy.mass).hessian_from(grid=grid)

    assert computes == ["np", "np", "np"]


def test__galaxy_id_and_label__ignored(grid, computes):
    galaxy_0 = _galaxy()
    galaxy_1 = _galaxy()
    assert galaxy_0.id != galaxy_1.id

    LensCalc.from_mass_obj(galaxy_0).hessian_from(grid=grid)
    LensCalc.from_mass_obj(galaxy_1).hessian_from(grid=grid)

    assert computes == ["np"]


def test__unkeyable_callable__not_cached(grid, computes):
    galaxy = _galaxy()
    lens_calc = LensCalc(
        deflections_yx_2d_from=lambda grid, xp=np, **kwargs: galaxy.deflections_yx_2d_from(
            grid=grid, xp=xp, **kwargs
        )
    )

    assert lens_calc._hessian_cache_key(grid=grid, xp=np) is None

    lens_calc.hessian_from(grid=grid)
    lens_calc.hessian_from(grid=grid)

    assert computes == ["np", "np"]
    assert len(lens_calc_module._hessian_cache) == 0


def test__multi_plane__plane_j_and_redshift__key(grid, computes):
    from functools import partial

    class _TwoGalaxies:
        """Stands in for a tracer: a multi-plane deflection callable bound with plane_i / plane_j."""

        def __init__(self, redshift):
            self.galaxies = [_galaxy(redshift=0.3), _galaxy(einstein_radius=0.5, redshift=redshift)]

        def deflections_between_planes_from(self, grid, xp=np, plane_i=0, plane_j=-1):
            galaxies = self.galaxies[plane_i : len(self.galaxies) if plane_j == -1 else plane_j]
            return sum(g.deflections_yx_2d_from(grid=grid, xp=xp) for g in galaxies)

    def lens_calc(redshift, plane_j):
        return LensCalc(
            deflections_yx_2d_from=partial(
                _TwoGalaxies(redshift).deflections_between_planes_from,
                plane_i=0,
                plane_j=plane_j,
            )
        )

    lens_calc(0.5, -1).hessian_from(grid=grid)
    lens_calc(0.5, -1).hessian_from(grid=grid)
    assert computes == ["np"]

    lens_calc(0.5, 1).hessian_from(grid=grid)
    lens_calc(0.6, -1).hessian_from(grid=grid)
    assert computes == ["np", "np", "np"]


def test__lru_bound__entries_and_bytes():
    cache = _HessianCache(max_entries=2, max_bytes=10_000)
    small = tuple(np.zeros(10) for _ in range(4))  # 320 bytes

    cache.put("a", small)
    cache.put("b", small)
    assert cache.get("a") is not None  # "a" is now the most recently used
    cache.put("c", small)

    assert len(cache) == 2
    assert cache.get("b") is None
    assert cache.get("a") is not None and cache.get("c") is not None

    large = tuple(np.zeros(1000) for _ in range(4))  # 32,000 bytes > max_bytes: never cached
    cache.put("large", large)
    assert cache.get("large") is None

    medium = tuple(np.zeros(250) for _ in range(4))  # 8,000 bytes: evicts until the total fits
    cache.put("medium", medium)
    assert cache.nbytes <= 10_000
    assert cache.get("medium") is not None


def test__module_cache__bounded(grid):
    hessian_cache_clear()
    max_entries = lens_calc_module._hessian_cache.max_entries
    for i in range(max_entries + 5):
        LensCalc.from_mass_obj(_galaxy(einstein_radius=1.0 + 0.01 * i)).hessian_from(
            grid=grid
        )
    assert len(lens_calc_module._hessian_cache) == max_entries


def test__jax_eager__cached__bit_identical(grid, computes):
    jnp = pytest.importorskip("jax.numpy")

    hessian = LensCalc.from_mass_obj(_galaxy()).hessian_from(grid=grid, xp=jnp)
    repeat = LensCalc.from_mass_obj(_galaxy()).hessian_from(grid=grid, xp=jnp)
    numpy_path = LensCalc.from_mass_obj(_galaxy()).hessian_from(grid=grid, xp=np)

    # xp is part of the key: the NumPy call is a separate calculation.
    assert computes == ["jax", "np"]
    _assert_identical(hessian, repeat)
    _assert_identical(hessian, _uncached(LensCalc.from_mass_obj(_galaxy()), grid, xp=jnp))
    assert not isinstance(numpy_path[0], type(hessian[0]))


def test__jax_jit__traced_inputs__bypassed(grid, computes):
    jax = pytest.importorskip("jax")
    jnp = jax.numpy

    def magnification(einstein_radius):
        galaxy = ag.Galaxy(
            redshift=0.5,
            mass=ag.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=einstein_radius),
        )
        return LensCalc.from_mass_obj(galaxy).magnification_2d_via_hessian_from(
            grid=grid, xp=jnp
        )

    jitted = jax.jit(magnification)
    traced = jitted(1.2)

    assert computes == ["jax"]
    assert len(lens_calc_module._hessian_cache) == 0

    eager = magnification(1.2)
    assert np.allclose(np.asarray(traced), np.asarray(eager))
    # The eager call is cached; a further jit trace of a new value still bypasses it.
    assert len(lens_calc_module._hessian_cache) == 1
    jitted(1.3)
    assert len(lens_calc_module._hessian_cache) == 1


def test__jax_jit__traced_grid__bypassed(computes):
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    lens_calc = LensCalc.from_mass_obj(_galaxy())

    def hessian_yy(values):
        # A raw (traced) array: the grid's coordinates are the traced input.
        return lens_calc.hessian_from(grid=values, xp=jnp)[0]

    jax.jit(hessian_yy)(jnp.array([[0.5, 1.0], [-1.1, 0.3]]))

    assert computes == ["jax"]
    assert len(lens_calc_module._hessian_cache) == 0
