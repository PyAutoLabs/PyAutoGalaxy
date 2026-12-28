"""
`profile_stack.deflections_yx_2d_stacked_sum_from` returns the per-profile sum of the deflections, with dPIEs of the
same class evaluated in one batched call.

The reference throughout is `profile_sum.deflections_yx_2d_sum_from`, on JAX. For the values and derivatives it is
called with one profile at a time and the results are added here: a program of one profile is compiled once and used by
every test, where a program of the whole list would be compiled again in each of them.
"""

import contextlib
import functools
import importlib.util

import numpy as np
import pytest

import autogalaxy as ag
from autogalaxy.profiles.mass.abstract import (
    deflections_memo,
    profile_stack,
    profile_sum,
)

pytestmark = [
    pytest.mark.skipif(
        importlib.util.find_spec("jax") is None,
        reason="requires jax (installed via the [optional] extras; absent on the NumPy-only matrix env)",
    ),
    pytest.mark.usefixtures("fast_jax_compiles"),
]

# Differences are quoted relative to the largest value of the compared array: the stacked and per-profile sums add
# the same terms in a different order, so a component which cancels to near zero carries the round-off of its terms.
RTOL = 1.0e-12

CLASSES = [
    ag.mp.dPIEMassB0,
    ag.mp.dPIEMassB0Sph,
    ag.mp.dPIEMass,
    ag.mp.dPIEMassSph,
    ag.mp.dPIEMassSigma0,
    ag.mp.dPIEMassSigma0Sph,
]

# The column of the core radius in `_parameters`.
CORE = {
    ag.mp.dPIEMassB0: 4,
    ag.mp.dPIEMassB0Sph: 2,
    ag.mp.dPIEMass: 5,
    ag.mp.dPIEMassSph: 3,
    ag.mp.dPIEMassSigma0: 5,
    ag.mp.dPIEMassSigma0Sph: 3,
}


def _profile_from(cls, p):
    centre = (p[0], p[1])
    if cls is ag.mp.dPIEMassB0:
        return cls(centre=centre, ell_comps=(p[2], p[3]), ra=p[4], rs=p[5], b0=p[6])
    if cls is ag.mp.dPIEMassB0Sph:
        return cls(centre=centre, ra=p[2], rs=p[3], b0=p[4])
    sigma_name = "sigma_0" if "Sigma0" in cls.__name__ else "sigma"
    if cls in (ag.mp.dPIEMass, ag.mp.dPIEMassSigma0):
        return cls(
            centre=centre,
            ellipticity=p[2],
            angle_pos=p[3],
            r_core=p[5],
            r_cut=p[6],
            **{sigma_name: p[4]},
        )
    return cls(centre=centre, r_core=p[3], r_cut=p[4], **{sigma_name: p[2]})


def _parameters(cls, n, seed=0):
    rng = np.random.default_rng(seed)
    centre = rng.uniform(-20.0, 20.0, (n, 2))
    core = rng.uniform(0.05, 0.5, (n, 1))
    cut = rng.uniform(3.0, 20.0, (n, 1))
    if cls is ag.mp.dPIEMassB0:
        columns = [rng.uniform(-0.3, 0.3, (n, 2)), core, cut, rng.uniform(0.2, 3.0, (n, 1))]
    elif cls is ag.mp.dPIEMassB0Sph:
        columns = [core, cut, rng.uniform(0.2, 3.0, (n, 1))]
    elif cls in (ag.mp.dPIEMass, ag.mp.dPIEMassSigma0):
        columns = [
            rng.uniform(0.05, 0.6, (n, 1)),
            rng.uniform(0.0, 180.0, (n, 1)),
            rng.uniform(80.0, 400.0, (n, 1)),
            core,
            cut,
        ]
    else:
        columns = [rng.uniform(80.0, 400.0, (n, 1)), core, cut]
    return np.concatenate([centre] + columns, axis=1)


def _grid(n=30, seed=1):
    return np.random.default_rng(seed).uniform(-25.0, 25.0, (n, 2))


def _loop_sum(profile_list, grid):
    import jax.numpy as jnp

    return profile_sum.deflections_yx_2d_sum_from(profile_list, grid, xp=jnp)


SUMS = {
    "loop": _loop_sum,
    "stacked": profile_stack.deflections_yx_2d_stacked_sum_from,
}


def _assert_close(stacked, loop):
    stacked, loop = np.asarray(stacked), np.asarray(loop)
    assert np.isfinite(loop).all()
    np.testing.assert_allclose(stacked, loop, rtol=0.0, atol=RTOL * np.abs(loop).max())


# Each compares its own derivative, and "parameters_forward" the deflections too.
QUANTITIES = ["parameters_forward", "parameters_reverse", "hessian"]


def _function_from(sum_from, profile_list_from, quantity):
    """The function of `(params, points)` which returns `quantity` of the summed deflections, to be jitted."""
    import jax
    import jax.numpy as jnp

    def deflections(params, points):
        grid = ag.Grid2DIrregular(values=points, xp=jnp)
        return sum_from(profile_list_from(params), grid).array

    def deflections_twice(params, points):
        values = deflections(params, points)
        return values, values

    # `hessian_from` traces the coordinates itself, one 1-point `Grid2D` at a time.
    def hessian(params, points):
        profile_list = profile_list_from(params)
        lens_calc = ag.LensCalc(
            deflections_yx_2d_from=lambda grid, xp=np: sum_from(profile_list, grid)
        )
        # The bare array: a `Grid2DIrregular` of traced coordinates cannot be read by `hessian_from`.
        return jnp.stack(lens_calc.hessian_from(grid=points, xp=jnp))

    return {
        "parameters_forward": jax.jacfwd(deflections_twice, has_aux=True),
        "parameters_reverse": jax.grad(
            lambda params, points: jnp.sum(jnp.sin(deflections(params, points)))
        ),
        "hessian": hessian,
    }[quantity]


@functools.lru_cache(maxsize=None)
def _profile_program(profile_from):
    """
    The jitted function of `(row, points)` which returns the deflections, their Jacobian with respect to `row` and
    their Hessian for the single profile `profile_from(row)`, evaluated by `profile_sum`.
    """
    import jax

    forward, hessian = (
        _function_from(SUMS["loop"], lambda row: [profile_from(row)], quantity)
        for quantity in ("parameters_forward", "hessian")
    )

    @jax.jit
    def evaluate(row, points):
        jacobian, values = forward(row, points)
        return values, jacobian, hessian(row, points)

    return evaluate


@functools.lru_cache(maxsize=None)
def _stacked_program(profile_list_from, quantity):
    """
    The jitted function of `(params, points)` for `quantity` of the stacked sum, and the list of the numbers of
    profiles in the batched calls made when it was traced.
    """
    import jax

    sizes = []
    function = _function_from(SUMS["stacked"], profile_list_from, quantity)

    @jax.jit
    def evaluate(params, points):
        with _sizes_recorded_in(sizes):
            return function(params, points)

    return evaluate, sizes


def _compare(
    quantity, profile_list_from, params, points, profile_from_list, rows, jacobians_from
):
    """
    `quantity` of the stacked sum of `profile_list_from(params)` against the per-profile sum of the same profiles,
    `profile_from(row)` for each of `profile_from_list` and `rows`. Every value is checked to be finite.

    `jacobians_from` gives the expected Jacobian with respect to each leaf of `params`, from the list of Jacobians
    of the deflections with respect to each of `rows`.

    Returns the stacked result and the number of profiles in every batched call.
    """
    import jax
    import jax.numpy as jnp

    with jax.enable_x64(True):
        points = jnp.asarray(points, dtype=float)
        params = jax.tree_util.tree_map(jnp.asarray, params)

        evaluate, sizes = _stacked_program(profile_list_from, quantity)
        stacked = jax.tree_util.tree_map(np.asarray, evaluate(params, points))

        values_list, jacobian_list, hessian_list = zip(
            *[
                map(np.asarray, _profile_program(profile_from)(jnp.asarray(row), points))
                for profile_from, row in zip(profile_from_list, rows)
            ]
        )

    values = sum(values_list)

    if quantity == "hessian":
        _assert_close(stacked, sum(hessian_list))
        return stacked, sizes

    jacobians = jacobians_from(jacobian_list)

    if quantity == "parameters_reverse":
        # The gradient of sum(sin(deflections)).
        expected = [np.tensordot(np.cos(values), j, axes=2) for j in jacobians]
        gradients = jax.tree_util.tree_leaves(stacked)
    else:
        _assert_close(stacked[1], values)
        expected = jacobians
        gradients = jax.tree_util.tree_leaves(stacked[0])

    assert len(gradients) == len(expected)
    for gradient, reference in zip(gradients, expected):
        assert gradient.shape == reference.shape
        _assert_close(gradient, reference)

    return stacked, sizes


@contextlib.contextmanager
def _sizes_recorded_in(sizes):
    """Appends the number of profiles in every batched call to `sizes`."""
    original = profile_stack._stacked_deflections_yx_2d_from

    def recorded(profile_list, circular, grid):
        sizes.append(len(profile_list))
        return original(profile_list=profile_list, circular=circular, grid=grid)

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(profile_stack, "_stacked_deflections_yx_2d_from", recorded)
        yield


@pytest.fixture(name="stack_sizes")
def make_stack_sizes():
    """The number of profiles in every batched call made during the test."""
    sizes = []
    with _sizes_recorded_in(sizes):
        yield sizes


@functools.lru_cache(maxsize=None)
def _profile_from_row(cls):
    return functools.partial(_profile_from, cls)


@functools.lru_cache(maxsize=None)
def _profile_list_from_rows(cls):
    return lambda rows: [_profile_from(cls, row) for row in rows]


def _compare_same_class(quantity, cls, rows, points):
    return _compare(
        quantity,
        _profile_list_from_rows(cls),
        rows,
        points,
        profile_from_list=[_profile_from_row(cls)] * len(rows),
        rows=rows,
        jacobians_from=lambda jacobians: [np.stack(jacobians, axis=2)],
    )


@pytest.mark.parametrize("quantity", QUANTITIES)
@pytest.mark.parametrize("cls", CLASSES)
def test__same_class__matches_per_profile_sum(cls, quantity):
    _, sizes = _compare_same_class(quantity, cls, _parameters(cls, 3), _grid(10))

    assert set(sizes) == {3}


class Subclass(ag.mp.dPIEMassB0):
    """Not exactly a stackable class, so its deflections may be anything."""

    def deflections_yx_2d_from(self, grid, xp=np, **kwargs):
        return ag.mp.ExternalShear(
            gamma_1=self.b0, gamma_2=self.centre[0]
        ).deflections_yx_2d_from(grid=grid, xp=xp)


def _point_mass_from(row):
    return ag.mp.PointMass(centre=(row[0], row[1]), einstein_radius=row[2])


def _shear_from(row):
    return ag.mp.ExternalShear(gamma_1=row[0], gamma_2=row[1])


def _subclass_from(row):
    return Subclass(centre=(row[0], row[1]), b0=row[2])


def _mixed_profile_from_list():
    # `dPIEMassSph` is a subclass of `dPIEMassB0Sph`, but is never in a group with it.
    counts = {ag.mp.dPIEMassB0: 3, ag.mp.dPIEMassSph: 1, ag.mp.dPIEMassB0Sph: 4}
    pairs = [
        (_profile_from_row(cls), row)
        for cls, n in counts.items()
        for row in _parameters(cls, n, seed=n)
    ]
    pairs.insert(2, (_point_mass_from, np.array([1.0, 2.0, 1.5])))
    pairs.insert(5, (_shear_from, np.array([0.03, 0.05])))
    pairs.append((_subclass_from, np.array([3.0, 1.0, 1.5])))
    pairs.append((_subclass_from, np.array([-3.0, 1.0, 1.5])))
    return pairs


@pytest.mark.parametrize("quantity", QUANTITIES)
def test__mixed_classes__each_stacked_with_its_own_and_others_per_profile(quantity):
    profile_from_list, rows = map(list, zip(*_mixed_profile_from_list()))

    _, sizes = _compare(
        quantity,
        lambda rows: [
            profile_from(row) for profile_from, row in zip(profile_from_list, rows)
        ],
        rows,
        _grid(10),
        profile_from_list=profile_from_list,
        rows=rows,
        jacobians_from=lambda jacobians: jacobians,
    )

    # In order of first appearance; the single `dPIEMassSph` and the two of the subclass are never in a group.
    assert sizes[:2] == [3, 4]
    assert set(sizes) == {3, 4}


@pytest.mark.parametrize("quantity", QUANTITIES)
@pytest.mark.parametrize("cls", CLASSES)
def test__zero_core_and_point_on_a_centre(cls, quantity):
    params = _parameters(cls, 3)
    params[1, CORE[cls]] = 0.0

    # Exactly on the singular centre and on a cored one, and around the singular one down to 1e-9".
    points = np.concatenate(
        [
            params[1:2, :2],
            params[:1, :2],
            params[1, :2] + [[1e-9, 0.0], [0.0, 1e-3], [0.1, 0.1]],
            _grid(5),
        ]
    )
    # `_compare` checks that the values and every derivative are finite.
    stacked, sizes = _compare_same_class(quantity, cls, params, points)

    assert set(sizes) == {3}

    if quantity == "parameters_forward":
        # On its singular centre a profile contributes zero deflection.
        others = [_profile_from(cls, params[0]), _profile_from(cls, params[2])]
        expected = profile_sum.deflections_yx_2d_sum_from(
            others, ag.Grid2DIrregular(values=points[:1])
        )
        np.testing.assert_allclose(stacked[1][:1], expected.array, rtol=1e-11)


def test__group_of_one_and_empty_list__per_profile(stack_sizes):
    for cls in CLASSES:
        profile_list = [_profile_from(cls, p) for p in _parameters(cls, 1)]
        grid = ag.Grid2DIrregular(values=_grid(4))
        np.testing.assert_array_equal(
            SUMS["stacked"](profile_list, grid).array,
            SUMS["loop"](profile_list, grid).array,
        )

    assert stack_sizes == []
    assert profile_stack.deflections_yx_2d_stacked_sum_from([], _grid(4)) == 0


@pytest.mark.parametrize("quantity", QUANTITIES)
@pytest.mark.parametrize(
    "cls, traced",
    [(cls, "one_profile") for cls in CLASSES]
    + [
        (cls, traced)
        for cls in (ag.mp.dPIEMassB0, ag.mp.dPIEMassB0Sph)
        for traced in ("last", "centre")
    ],
)
def test__traced_and_concrete_parameters(cls, traced, quantity):
    values = _parameters(cls, 3)
    # A concrete zero core among the traced ones, with a coordinate exactly on its centre.
    values[1, CORE[cls]] = 0.0

    def profile_list_from(params):
        rows = [[float(v) for v in row] for row in values]
        if traced == "last":
            for row, p in zip(rows, params):
                row[-1] = p
        elif traced == "centre":
            for row, p in zip(rows, params):
                row[0] = p
        else:
            rows[2] = list(params)
        return [_profile_from(cls, row) for row in rows]

    params = {
        "last": values[:, -1],
        "centre": values[:, 0],
        "one_profile": values[2],
    }[traced]

    def jacobians_from(jacobians):
        if traced == "one_profile":
            return [jacobians[2]]
        column = {"last": -1, "centre": 0}[traced]
        return [np.stack([jacobian[..., column] for jacobian in jacobians], axis=2)]

    _, sizes = _compare(
        quantity,
        profile_list_from,
        params,
        np.concatenate([_grid(9), values[1:2, :2]]),
        profile_from_list=[_profile_from_row(cls)] * 3,
        rows=values,
        jacobians_from=jacobians_from,
    )

    # The grid is traced in every call, so the wholly concrete profiles of "one_profile" are stacked too.
    assert set(sizes) == {3}


def _circular_from(row):
    """A profile with a traced centre and `b0`, and concrete `ell_comps = (0, 0)`."""
    return ag.mp.dPIEMassB0(centre=(row[0], row[1]), ra=0.1, rs=8.0, b0=row[2])


@pytest.mark.parametrize("quantity", QUANTITIES)
def test__concrete_zero_ell_comps__not_nudged(quantity):
    """
    `convert._nudge_off_origin` moves traced `ell_comps = (0, 0)` by 1e-8 and leaves concrete ones alone, so
    concrete circular members are stacked apart from the rest, with their `ell_comps` kept concrete.
    """
    b0 = np.array([1.0, 0.7, 1.3, 2.0, 0.4])
    ell_comps_list = [(0.0, 0.0), (0.1, 0.0), (0, 0.0), (0.0, -0.2), "traced_zeros"]

    def profile_list_from(b0):
        return [
            ag.mp.dPIEMassB0(
                centre=(float(i), -1.0),
                ell_comps=(
                    (0.0 * b0[i], 0.0 * b0[i])
                    if ell_comps == "traced_zeros"
                    else ell_comps
                ),
                ra=0.1,
                rs=8.0,
                b0=b0[i],
            )
            for i, ell_comps in enumerate(ell_comps_list)
        ]

    # Per profile the elliptical components are concrete for the circular members, and traced for the others.
    elliptical_from = _profile_from_row(ag.mp.dPIEMassB0)
    pairs = [
        (_circular_from, [0.0, -1.0, b0[0]]),
        (elliptical_from, [1.0, -1.0, 0.1, 0.0, 0.1, 8.0, b0[1]]),
        (_circular_from, [2.0, -1.0, b0[2]]),
        (elliptical_from, [3.0, -1.0, 0.0, -0.2, 0.1, 8.0, b0[3]]),
        (elliptical_from, [4.0, -1.0, 0.0, 0.0, 0.1, 8.0, b0[4]]),
    ]

    _, sizes = _compare(
        quantity,
        profile_list_from,
        b0,
        _grid(10),
        profile_from_list=[profile_from for profile_from, _ in pairs],
        rows=[row for _, row in pairs],
        jacobians_from=lambda jacobians: [
            np.stack([jacobian[..., -1] for jacobian in jacobians], axis=2)
        ],
    )

    assert sorted(set(sizes)) == [2, 3]
    assert len(sizes) % 2 == 0


def test__concrete_profiles_on_a_concrete_grid__folded_at_trace_time(stack_sizes):
    import jax
    import jax.numpy as jnp

    values = _parameters(ag.mp.dPIEMassB0Sph, 5)

    with jax.enable_x64(True):
        grid = ag.Grid2DIrregular(values=_grid())
        deflections_memo.memo_clear()

        def deflections(b0):
            profile_list = [
                _profile_from(ag.mp.dPIEMassB0Sph, [float(v) for v in row])
                for row in values
            ]
            profile_list[0].b0 = b0
            profile_list[1].b0 = 2.0 * b0
            return profile_stack.deflections_yx_2d_stacked_sum_from(
                profile_list, grid
            ).array

        jax.jit(deflections)(1.0)

    assert stack_sizes == [2]
    assert deflections_memo.memo_stats()["jax_folds"] == 3


def test__vmap_over_models():
    import jax
    import jax.numpy as jnp

    cls = ag.mp.dPIEMass
    models = np.stack([_parameters(cls, 4, seed=seed) for seed in range(3)])

    with jax.enable_x64(True):

        def deflections(params, sum_from):
            grid = ag.Grid2DIrregular(values=jnp.asarray(_grid()), xp=jnp)
            return sum_from([_profile_from(cls, p) for p in params], grid).array

        stacked, loop = (
            jax.jit(jax.vmap(lambda params: deflections(params, sum_from)))(
                jnp.asarray(models)
            )
            for sum_from in (SUMS["stacked"], SUMS["loop"])
        )

    assert stacked.shape == (3, 30, 2)
    _assert_close(stacked, loop)


@pytest.mark.parametrize("grid_cls", ["irregular", "uniform"])
def test__output_type_of_per_profile_sum(grid_cls):
    import jax.numpy as jnp

    if grid_cls == "irregular":
        grid = ag.Grid2DIrregular(values=_grid(), xp=jnp)
    else:
        grid = ag.Grid2D.uniform(shape_native=(4, 5), pixel_scales=0.5, over_sample_size=1)

    with deflections_memo.memo_disabled():
        profile_list = [
            _profile_from(ag.mp.dPIEMassB0, p)
            for p in _parameters(ag.mp.dPIEMassB0, 3)
        ]
        stacked = SUMS["stacked"](profile_list, grid)
        loop = SUMS["loop"](profile_list, grid)

    assert type(stacked) is type(loop)
    assert stacked.shape == loop.shape


def _n_equations(jaxpr):
    """The number of equations of a jaxpr, including those of its nested jaxprs."""
    import jax

    n = 0
    for eqn in jaxpr.eqns:
        n += 1
        for value in eqn.params.values():
            for item in value if isinstance(value, (tuple, list)) else [value]:
                if isinstance(item, jax.extend.core.ClosedJaxpr):
                    item = item.jaxpr
                if isinstance(item, jax.extend.core.Jaxpr):
                    n += _n_equations(item)
    return n


@pytest.mark.parametrize("traced_parameters", [True, False])
@pytest.mark.parametrize("cls", CLASSES)
def test__jaxpr_does_not_grow_with_the_number_of_profiles(cls, traced_parameters):
    """
    The deflections are traced once whatever the number of profiles, and each traced parameter is gathered into
    its stack in one equation. (The constructors of `dPIEMass` and `dPIEMassSph`, which convert the Lenstool
    parameters of each profile to `b0` before the sum is asked for, are not counted.)
    """
    import jax
    import jax.extend.core
    import jax.numpy as jnp

    def size(n, sum_from):
        n_columns = _parameters(cls, 1).shape[1]

        def profile_list_from(rows):
            if not traced_parameters:
                rows = _parameters(cls, n).tolist()
            return [_profile_from(cls, row) for row in rows]

        def deflections(rows, points):
            grid = ag.Grid2DIrregular(values=points, xp=jnp)
            return sum_from(profile_list_from(rows), grid).array

        def constructors(rows, points):
            return [(p.ell_comps, p.b0) for p in profile_list_from(rows)]

        # Every parameter is its own argument, so reading it adds no equation.
        args = ([[np.float64(1.0)] * n_columns] * n, jnp.asarray(_grid()))
        return _n_equations(jax.make_jaxpr(deflections)(*args).jaxpr) - _n_equations(
            jax.make_jaxpr(constructors)(*args).jaxpr
        )

    with jax.enable_x64(True):
        stacked = size(5, SUMS["stacked"]), size(50, SUMS["stacked"])
        loop = size(5, SUMS["loop"]), size(50, SUMS["loop"])

    assert loop[1] > 9 * loop[0]
    assert loop[0] > stacked[0]
    assert stacked[1] == stacked[0]
