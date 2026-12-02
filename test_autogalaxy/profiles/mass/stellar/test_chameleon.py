import numpy as np
import pytest

import autogalaxy as ag

grid = ag.Grid2DIrregular([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [2.0, 4.0]])


def test__deflections_2d_via_analytic_from():
    mp = ag.mp.Chameleon(
        centre=(-0.4, -0.2),
        ell_comps=(-0.07142, -0.085116),
        intensity=5.0,
        core_radius_0=0.2,
        core_radius_1=0.4,
        mass_to_light_ratio=3.0,
    )

    deflections = mp.deflections_2d_via_analytic_from(
        grid=ag.Grid2DIrregular([[0.1625, 0.1625]])
    )

    assert deflections[0, 0] == pytest.approx(2.12608, 1e-3)
    assert deflections[0, 1] == pytest.approx(1.55252, 1e-3)


@pytest.mark.parametrize(
    "profile_cls",
    [
        ag.mp.Chameleon,
        ag.mp.ChameleonSph,
    ],
    ids=["chameleon", "chameleon_sph"],
)
def test__deflections_yx_2d_from__matches_analytic(profile_cls):
    mp = profile_cls()

    deflections = mp.deflections_yx_2d_from(grid=ag.Grid2DIrregular([[1.0, 0.0]]))
    deflections_via_analytic = mp.deflections_2d_via_analytic_from(
        grid=ag.Grid2DIrregular([[1.0, 0.0]])
    )

    assert deflections == pytest.approx(deflections_via_analytic.array, 1.0e-4)


@pytest.mark.parametrize(
    "func",
    ["deflections_yx_2d_from", "convergence_2d_from"],
    ids=["deflections", "convergence"],
)
def test__elliptical_vs_spherical(func):
    elliptical = ag.mp.Chameleon(
        centre=(0.0, 0.0),
        ell_comps=(0.0, 0.0),
        intensity=1.0,
        mass_to_light_ratio=1.0,
    )

    spherical = ag.mp.ChameleonSph(
        centre=(0.0, 0.0), intensity=1.0, mass_to_light_ratio=1.0
    )

    assert getattr(elliptical, func)(grid=grid).array == pytest.approx(
        getattr(spherical, func)(grid=grid).array, 1.0e-4
    )


# fmt: off
# kwargs, point, expected, rel
@pytest.mark.parametrize(
    "kwargs, point, expected, rel",
    [
        (dict(ell_comps=(0.0, 0.0), intensity=1.0, core_radius_0=0.1, core_radius_1=0.3, mass_to_light_ratio=2.0), [0.0, 1.0], 2.0 * 0.018605, 1e-3),
        (dict(ell_comps=(0.5, 0.0), intensity=3.0, core_radius_0=0.2, core_radius_1=0.4, mass_to_light_ratio=1.0), [0.0, 1.5], 0.007814, 1e-3),
    ],
    ids=["chameleon_config_1", "chameleon_config_2"],
)
# fmt: on
def test__convergence_2d_from(kwargs, point, expected, rel):
    mp = ag.mp.Chameleon(**kwargs)

    convergence = mp.convergence_2d_from(grid=ag.Grid2DIrregular([point]))

    assert convergence == pytest.approx(expected, rel)


def _potential_gradient_from(mp, points, h=1.0e-4):
    def potential(shift):
        return np.asarray(mp.potential_2d_from(grid=ag.Grid2DIrregular(points + shift)))

    gradient_y = (potential([h, 0.0]) - potential([-h, 0.0])) / (2.0 * h)
    gradient_x = (potential([0.0, h]) - potential([0.0, -h])) / (2.0 * h)

    return np.stack([gradient_y, gradient_x], axis=-1)


_potential_points = np.array([[0.7, 0.3], [-0.5, 0.9], [1.2, -1.0], [2.5, 1.5]])

_potential_profiles = [
    ag.mp.Chameleon(ell_comps=(0.2, -0.1), intensity=1.0),
    ag.mp.ChameleonSph(intensity=1.0),
    ag.mp.Chameleon(
        centre=(0.1, -0.2),
        ell_comps=(0.2, -0.1),
        intensity=1.0,
        core_radius_0=0.1,
        core_radius_1=0.5,
        mass_to_light_ratio=2.0,
    ),
]


@pytest.mark.parametrize("mp", _potential_profiles)
def test__potential_2d_from__gradient_matches_deflections(mp):
    deflections = np.asarray(
        mp.deflections_yx_2d_from(grid=ag.Grid2DIrregular(_potential_points))
    )

    gradient = _potential_gradient_from(mp=mp, points=_potential_points)

    assert np.max(np.abs(gradient - deflections)) < 1.0e-4 * np.max(np.abs(deflections))


@pytest.mark.parametrize("mp", _potential_profiles)
def test__potential_2d_from__laplacian_is_twice_convergence(mp):
    h = 1.0e-3

    def potential(shift):
        return np.asarray(
            mp.potential_2d_from(grid=ag.Grid2DIrregular(_potential_points + shift))
        )

    laplacian = (
        potential([h, 0.0])
        + potential([-h, 0.0])
        + potential([0.0, h])
        + potential([0.0, -h])
        - 4.0 * potential([0.0, 0.0])
    ) / h**2

    convergence = np.asarray(
        mp.convergence_2d_from(grid=ag.Grid2DIrregular(_potential_points))
    )

    assert laplacian == pytest.approx(2.0 * convergence, rel=1.0e-3)


def test__potential_2d_from():
    mp = ag.mp.Chameleon(
        centre=(-0.4, -0.2),
        ell_comps=(-0.07142, -0.085116),
        intensity=5.0,
        core_radius_0=0.2,
        core_radius_1=0.4,
        mass_to_light_ratio=3.0,
    )

    potential = mp.potential_2d_from(
        grid=ag.Grid2DIrregular([[-0.4, -0.2], [0.1625, 0.1625]])
    )

    assert potential[0] == pytest.approx(0.0, abs=1.0e-8)
    assert potential[1] == pytest.approx(1.68326, 1e-4)


def test__jit_over_ell_comps_matches_numpy():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    with jax.enable_x64(True):
        grid = ag.Grid2DIrregular(_potential_points)

        def mp_from(ell_comps):
            return ag.mp.Chameleon(
                centre=(0.1, -0.2), ell_comps=ell_comps, intensity=1.0
            )

        @jax.jit
        def f(e):
            mp = mp_from(ell_comps=(e[0], e[1]))
            return (
                mp.deflections_yx_2d_from(grid=grid, xp=jnp).array,
                mp.potential_2d_from(grid=grid, xp=jnp).array,
            )

        deflections, potential = f(jnp.asarray([0.2, -0.1]))

        mp = mp_from(ell_comps=(0.2, -0.1))

        assert np.asarray(deflections) == pytest.approx(
            np.asarray(mp.deflections_yx_2d_from(grid=grid)), abs=1.0e-12
        )
        assert np.asarray(potential) == pytest.approx(
            np.asarray(mp.potential_2d_from(grid=grid)), abs=1.0e-12
        )


# Deflections of Chameleon(centre=(0.1, -0.2), intensity=0.7, mass_to_light_ratio=1.3) from a 50-digit
# mpmath evaluation of the closed form (at ell_comps = (0, 0), of its exact circular limit
# alpha = M/L I sum_i sign_i (y, x) / (sqrt(s_i^2 + r^2) + s_i)), at radii 1e-3, 1, 30 and 1e4 times
# core_radius_1, |ell_comps| = 0, 0.1, 0.5 and 0.9.
# fmt: off
_deflection_references = [
    ((0.0, 0.0), 0.01, 0.02, [
            ([0.10000778836684618, -0.19998157878011996], [0.00017718503567677006, 0.00041908201887792904]),
            ([0.11927116370834387, -0.19465002342750826], [0.17871748457343486, 0.04961477002805774]),
            ([0.24354959752838945, -0.7825748990897543], [0.0035379309357831948, -0.01435817162422064]),
            ([0.1, 199.8], [0.0, 4.549658750001066e-05]),
            ([200.1, -0.19999999999998777], [4.549658750001066e-05, 2.7844386640142193e-21]),
            ([-151.26049906158565, -130.92872417272238], [-3.4431930948003564e-05, -2.9738554190445117e-05]),
    ]),
    ((0.0, 0.0), 0.2, 0.4, [
            ([0.10015576733692347, -0.19963157560239886], [0.00017718503567677006, 0.00041908201887811845]),
            ([0.48542327416687725, -0.09300046855016507], [0.1787174845734349, 0.04961477002805768]),
            ([2.970991950567789, -11.851497981795086], [0.0035379309357831948, -0.01435817162422064]),
            ([0.1, 3999.8], [0.0, 4.549658750001066e-05]),
            ([4000.1, -0.19999999999975507], [4.549658750001067e-05, 2.7860171439824813e-21]),
            ([-3027.109981231713, -2614.7744834544474], [-3.443193094800357e-05, -2.9738554190445117e-05]),
    ]),
    ((0.05, 0.0866025403784439), 0.01, 0.02, [
            ([0.10000778836684618, -0.19998157878011996], [0.00017157564483185508, 0.00037392929371828364]),
            ([0.11927116370834387, -0.19465002342750826], [0.18163658709220215, 0.03881310113530535]),
            ([0.24354959752838945, -0.7825748990897543], [0.0035682136794042913, -0.014215552917886416]),
            ([0.1, 199.8], [-3.6926363135338615e-10, 4.504190948994676e-05]),
            ([200.1, -0.19999999999998777], [4.504132525582636e-05, -3.105305671732206e-10]),
            ([-151.26049906158565, -130.92872417272238], [-3.408811864748403e-05, -2.9440748981697717e-05]),
    ]),
    ((-0.3, 0.4), 0.2, 0.4, [
            ([0.10015576733692347, -0.19963157560239886], [0.0003737830493205642, 0.000304604467886024]),
            ([0.48542327416687725, -0.09300046855016507], [0.14123643417598009, 0.04268925505984694]),
            ([2.970991950567789, -11.851497981795086], [0.002599635433201189, -0.010909885103404635]),
            ([0.1, 3999.8], [2.2889356980132603e-09, 3.412328280059707e-05]),
            ([4000.1, -0.19999999999975507], [3.4121335851146163e-05, 1.0722881852272866e-09]),
            ([-3027.109981231713, -2614.7744834544474], [-2.5824014913848594e-05, -2.2302272603898592e-05]),
    ]),
    ((0.9, 0.0), 0.05, 1.0, [
            ([0.10038941834230866, -0.19907893900599713], [-0.003795154466817401, 0.004927858758174613]),
            ([1.063558185417193, 0.06749882862458734], [0.09682767254823951, -0.01588469839760963]),
            ([7.277479876419473, -29.328744954487714], [0.0013583852579801305, -0.005147378631144418]),
            ([0.1, 9999.8], [-1.1535409877351586e-09, 1.64243398418865e-05]),
            ([10000.1, -0.1999999999993877], [1.6424339841886495e-05, -1.1535409877341527e-09]),
            ([-7567.924953079281, -6536.63620863612], [-1.2431612340891519e-05, -1.0735325928655428e-05]),
    ]),
    ((-0.5, -0.7483314773547883), 0.01, 0.02, [
            ([0.10000778836684618, -0.19998157878011996], [0.0002541030435338619, 0.0008211886146738394]),
            ([0.11927116370834387, -0.19465002342750826], [0.026669598231394854, 0.030424107558096353]),
            ([0.24354959752838945, -0.7825748990897543], [0.0005997904766757429, -0.002702128142753734]),
            ([0.1, 199.8], [3.5645807519704655e-10, 8.64382113078743e-06]),
            ([200.1, -0.19999999999998777], [8.644636911328515e-06, 1.1581973445401e-09]),
            ([-151.26049906158565, -130.92872417272238], [-6.541340376662508e-06, -5.650564733048278e-06]),
    ]),
]
# fmt: on


def _max_relative_error(deflections, expected):
    deflections = np.asarray(deflections)
    expected = np.asarray(expected)
    return np.max(
        np.linalg.norm(deflections - expected, axis=1)
        / np.linalg.norm(expected, axis=1)
    )


@pytest.mark.parametrize(
    "ell_comps, core_radius_0, core_radius_1, references", _deflection_references
)
def test__deflections_yx_2d_from__matches_mpmath_reference(
    ell_comps, core_radius_0, core_radius_1, references
):
    mp = ag.mp.Chameleon(
        centre=(0.1, -0.2),
        ell_comps=ell_comps,
        intensity=0.7,
        core_radius_0=core_radius_0,
        core_radius_1=core_radius_1,
        mass_to_light_ratio=1.3,
    )
    points = [point for point, _ in references]
    expected = [deflection for _, deflection in references]

    deflections = mp.deflections_yx_2d_from(grid=ag.Grid2DIrregular(points))

    assert _max_relative_error(deflections.array, expected) < 1.0e-14


@pytest.mark.parametrize(
    "ell_comps, core_radius_0, core_radius_1, references", _deflection_references
)
def test__deflections_yx_2d_from__matches_mpmath_reference__jax(
    ell_comps, core_radius_0, core_radius_1, references
):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    with jax.enable_x64(True):
        points = [point for point, _ in references]
        expected = [deflection for _, deflection in references]
        mp = ag.mp.Chameleon(
            centre=(0.1, -0.2),
            ell_comps=ell_comps,
            intensity=0.7,
            core_radius_0=core_radius_0,
            core_radius_1=core_radius_1,
            mass_to_light_ratio=1.3,
        )

        # The grid is traced, the parameters are not: traced ell_comps at exactly (0, 0) are
        # nudged off the origin by 1e-8 (`convert._nudge_off_origin`), which moves the value.
        @jax.jit
        def f(points):
            grid = ag.Grid2DIrregular(points)
            return mp.deflections_yx_2d_from(grid=grid, xp=jnp).array

        deflections = f(jnp.asarray(points))

        assert _max_relative_error(deflections, expected) < 1.0e-14


def test__spherical__is_exact_circular_limit():
    # No axis-ratio clamp: ChameleonSph is the circular profile to round-off.
    mp = ag.mp.ChameleonSph(intensity=1.0, core_radius_0=0.01, core_radius_1=0.02)

    deflections = mp.deflections_yx_2d_from(grid=ag.Grid2DIrregular([[0.3, 0.4]]))

    # (y, x) sum_i sign_i / (sqrt(s_i^2 + r^2) + s_i), 50-digit mpmath (the pre-clamp-removal
    # value was off by 3.1e-7).
    expected = [[0.011640179848952827, 0.015520239798603772]]

    assert _max_relative_error(deflections.array, expected) < 1.0e-14


def test__deflections__zero_core_centre_is_zero():
    mp = ag.mp.Chameleon(
        centre=(0.1, -0.2),
        ell_comps=(0.2, -0.1),
        intensity=1.0,
        core_radius_0=0.0,
        core_radius_1=0.3,
    )

    deflections = mp.deflections_yx_2d_from(
        grid=ag.Grid2DIrregular([[0.1, -0.2], [0.7, 0.3]])
    )

    assert deflections.array[0] == pytest.approx([0.0, 0.0], abs=1.0e-15)
    assert np.all(np.isfinite(deflections.array))


def test__deflections__ell_comps_gradient_finite_at_circular():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    with jax.enable_x64(True):
        grid = ag.Grid2DIrregular(_potential_points)

        def total(e):
            mp = ag.mp.Chameleon(
                centre=(0.1, -0.2), ell_comps=(e[0], e[1]), intensity=1.0
            )
            return jnp.sum(mp.deflections_yx_2d_from(grid=grid, xp=jnp).array)

        gradient = jax.grad(total)(jnp.asarray([0.0, 0.0]))

        assert np.all(np.isfinite(np.asarray(gradient)))
