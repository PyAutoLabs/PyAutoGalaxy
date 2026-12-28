import functools
import importlib.util

import numpy as np
import pytest

import autogalaxy as ag

# The `vmapped_deflections_from` path is jax-backed; these tests need jax
# installed to run (it ships via the `[optional]` extras). The NumPy-only
# Python-version matrix has no jax, so skip there rather than fail.
requires_jax = pytest.mark.skipif(
    importlib.util.find_spec("jax") is None,
    reason="requires jax (installed via the [optional] extras; absent on the NumPy-only matrix env)",
)


def test__zero_interaction_limit_matches_nfw():
    kaplinghat = ag.mp.KaplinghatCoredNFWSph(
        centre=(0.1, -0.2),
        kappa_s=0.2,
        scale_radius=2.0,
        sigma_over_m=0.0,
        t_age=10.0,
    )
    nfw = ag.mp.NFWSph(centre=(0.1, -0.2), kappa_s=0.2, scale_radius=2.0)

    grid = ag.Grid2DIrregular([[0.5, 0.2], [1.0, -0.2], [2.0, 1.0]])

    assert kaplinghat.convergence_2d_from(grid=grid) == pytest.approx(
        nfw.convergence_2d_from(grid=grid).array,
        rel=1.0e-8,
    )
    assert kaplinghat.deflections_yx_2d_from(grid=grid) == pytest.approx(
        nfw.deflections_yx_2d_from(grid=grid).array,
        rel=1.0e-8,
    )


def test__density_and_mass_match_nfw_at_interaction_radius():
    profile = ag.mp.KaplinghatCoredNFWSph(
        kappa_s=0.2,
        scale_radius=2.0,
        interaction_radius=0.4,
    )

    eps = 1.0e-5
    density_inside = profile.density_3d_func(ag.ArrayIrregular([0.4 * (1.0 - eps)]))[0]
    density_outside = profile.density_3d_func(ag.ArrayIrregular([0.4 * (1.0 + eps)]))[0]

    assert density_inside == pytest.approx(density_outside, rel=1.0e-3)


def test__lensing_quantities_are_finite_and_positive():
    profile = ag.mp.KaplinghatCoredNFWSph(
        kappa_s=0.2,
        scale_radius=2.0,
        interaction_radius=0.5,
    )
    grid = ag.Grid2DIrregular([[0.0, 0.0], [0.2, 0.0], [1.0, 0.0]])

    convergence = np.asarray(profile.convergence_2d_from(grid=grid).array)
    deflections = np.asarray(profile.deflections_yx_2d_from(grid=grid).array)
    potential = np.asarray(profile.potential_2d_from(grid=grid).array)

    assert np.isfinite(convergence).all()
    assert np.isfinite(deflections).all()
    assert np.isfinite(potential).all()
    assert (convergence > 0.0).all()
    assert deflections[0] == pytest.approx(np.array([0.0, 0.0]), abs=1.0e-8)


@requires_jax
def test__vmapped_deflections_match_instance_path_for_zero_interaction():
    profile = ag.mp.KaplinghatCoredNFWSph(
        centre=(0.1, -0.2),
        kappa_s=0.2,
        scale_radius=2.0,
        interaction_radius=0.0,
    )
    grid = np.array([[0.5, 0.2], [1.0, -0.2], [2.0, 1.0]])

    params = np.array(
        [
            [
                profile.centre[0],
                profile.centre[1],
                profile.kappa_s,
                profile.scale_radius,
                profile.interaction_radius,
                profile.central_density,
                profile.isothermal_radius,
            ]
        ]
    )
    mask = np.array([True])

    vmapped = ag.mp.KaplinghatCoredNFWSph.vmapped_deflections_from(
        grid=grid,
        params_batch=params,
        mask=mask,
    )

    np.testing.assert_allclose(
        np.asarray(vmapped),
        profile.deflections_yx_2d_from(grid=ag.Grid2DIrregular(grid)).array,
        rtol=1.0e-6,
        atol=1.0e-8,
    )


@requires_jax
def test__vmapped_deflections_match_instance_path_for_sidm_core():
    profile = ag.mp.KaplinghatCoredNFWSph(
        centre=(0.1, -0.2),
        kappa_s=0.2,
        scale_radius=2.0,
        interaction_radius=0.5,
    )
    grid = np.array([[0.5, 0.2], [1.0, -0.2], [2.0, 1.0]])

    params = np.array(
        [
            [
                profile.centre[0],
                profile.centre[1],
                profile.kappa_s,
                profile.scale_radius,
                profile.interaction_radius,
                profile.central_density,
                profile.isothermal_radius,
            ]
        ]
    )
    mask = np.array([True])

    vmapped = ag.mp.KaplinghatCoredNFWSph.vmapped_deflections_from(
        grid=grid,
        params_batch=params,
        mask=mask,
    )

    np.testing.assert_allclose(
        np.asarray(vmapped),
        profile.deflections_yx_2d_from(grid=ag.Grid2DIrregular(grid)).array,
        rtol=1.0e-12,
        atol=0.0,
    )


def test__mcr_constructor_reduces_to_nfw_when_interaction_is_zero():
    kaplinghat = ag.mp.KaplinghatCoredNFWMCRLudlowSph(
        centre=(1.0, 2.0),
        mass_at_200=1.0e9,
        sigma_over_m=0.0,
        t_age=10.0,
        redshift_object=0.6,
        redshift_source=2.5,
    )
    nfw = ag.mp.NFWSph(
        centre=(1.0, 2.0),
        kappa_s=kaplinghat.kappa_s,
        scale_radius=kaplinghat.scale_radius,
    )

    grid = ag.Grid2DIrregular([[1.0, 1.0], [2.0, 2.0]])

    assert kaplinghat.interaction_radius == 0.0
    assert kaplinghat.deflections_yx_2d_from(grid=grid) == pytest.approx(
        nfw.deflections_yx_2d_from(grid=grid).array,
        rel=1.0e-8,
    )


def test__mcr_constructor_with_nonzero_scattering_sets_interaction_radius():
    profile = ag.mp.KaplinghatCoredNFWMCRLudlowSph(
        mass_at_200=1.0e9,
        sigma_over_m=10.0,
        t_age=10.0,
        redshift_object=0.6,
        redshift_source=2.5,
    )

    assert profile.interaction_radius > 0.0
    assert profile.isothermal_radius > 0.0
    assert np.isfinite(profile.central_density)


# Pinned references (PyAutoGalaxy#778), generated in float64 from the profile's own density (the
# linearly interpolated Lane-Emden table inside the interaction radius, NFW outside) with a 16-point
# Gauss-Legendre rule on every table segment, where the interpolant is smooth, using
#
#     kappa(R) = kappa_NFW(R) + 2 int_R^r_int (rho - rho_NFW) r dr / sqrt(r^2 - R^2)
#     alpha(R) = alpha_NFW(R) + (4 / R) int_0^r_int r^2 (rho - rho_NFW) [1 - sqrt(1 - R^2 / r^2)] dr
#     psi(R) = psi_NFW(R) + 4 int_0^r_int r^2 (rho - rho_NFW) F(R / r) dr
#
# (square roots 0 for r < R; F(u) = ln((1 + sqrt(1 - u^2)) / 2) + 1 - sqrt(1 - u^2) for u < 1 and
# 1 - ln 2 + ln u above), with the NFW terms in closed form and the line of sight untruncated.
KAPLINGHAT_REFERENCES = [
    (
        {},
        [1e-4, 0.01, 0.05, 0.09, 0.2, 1.0, 5.0],
        [
            0.34852316161408203,
            0.3447592681880035,
            0.2791866084664253,
            0.2129364864292412,
            0.13955242450613808,
            0.03333333333333333,
            0.003001935649693914,
        ],
        [
            3.485233526168553e-05,
            0.0034663217251334594,
            0.015506518053249813,
            0.023548382545532008,
            0.03711818090035333,
            0.06137056361510569,
            0.04783304698332359,
        ],
        [
            1.742617240591523e-09,
            1.7378738210145616e-05,
            0.00040992699348042213,
            0.0012023358517775373,
            0.0046084885173891515,
            0.04798827438285029,
            0.2714379978676862,
        ],
    ),
    (
        {"kappa_s": 0.2, "scale_radius": 2.0, "interaction_radius": 0.5},
        [1e-3, 0.05, 0.2, 0.49, 0.6, 3.0],
        [
            1.0180046120519601,
            1.0037804770021723,
            0.8344215930525428,
            0.48964989434535516,
            0.4238669657072861,
            0.07927209969468561,
        ],
        [
            0.0010180075038441878,
            0.05054287666696613,
            0.1838234939594693,
            0.32759721188511276,
            0.3582792147817187,
            0.49556544712075107,
        ],
        [
            5.090044748722188e-07,
            0.001268026572071246,
            0.01931995102988351,
            0.09659113532353794,
            0.13437427659318696,
            1.2580471048362425,
        ],
    ),
]

# The quadrature's error against the references: ~1e-8, set by the kinks of the interpolated table.
RTOL_REFERENCE = 1.0e-7


def _radial_quantities(profile, radii, xp=np):
    grid = ag.Grid2DIrregular([(0.0, r) for r in radii])
    convergence = profile.convergence_2d_from(grid=grid, xp=xp)
    deflections = profile.deflections_yx_2d_from(grid=grid, xp=xp)
    potential = profile.potential_2d_from(grid=grid, xp=xp)
    return tuple(
        np.asarray(getattr(value, "array", value))
        for value in (convergence, deflections[:, 1], potential)
    )


@pytest.mark.parametrize(
    "kwargs, radii, kappa, alpha, psi",
    KAPLINGHAT_REFERENCES,
    ids=["defaults", "large_core"],
)
def test__lensing_quantities_match_references(kwargs, radii, kappa, alpha, psi):
    profile = ag.mp.KaplinghatCoredNFWSph(**kwargs)

    for value, reference in zip(
        _radial_quantities(profile, radii), (kappa, alpha, psi)
    ):
        assert value == pytest.approx(reference, rel=RTOL_REFERENCE, abs=0.0)


def test__constructor_matches_brentq_matching():
    """
    The isothermal core matching (now a traceable bisection) reproduces the values of the scipy
    brentq root finder it replaced, including the clamp at the end of the Lane-Emden table.
    """
    profile = ag.mp.KaplinghatCoredNFWSph()

    assert profile.interaction_radius == pytest.approx(1.0 / 11.0, rel=1.0e-15)
    assert profile.central_density == pytest.approx(1.5823743804663104, rel=1.0e-12)
    assert profile.isothermal_radius == pytest.approx(0.027345891489842407, rel=1.0e-12)

    clamped = ag.mp.KaplinghatCoredNFWSph(scale_radius=3.0, interaction_radius=9.0)

    assert clamped.isothermal_radius == pytest.approx(9.0 / 200.0, rel=1.0e-15)


def test__mcr_interaction_radius_matches_brentq():
    from autogalaxy.profiles.mass.dark.ludlow16 import ludlow16_concentration

    # The Ludlow concentration for the matter density of Planck15 rounded to 0.3089, which these values were
    # computed with. It is now that of the cosmology, which differs by 1e-5.
    concentration = ludlow16_concentration(
        1.0e9 * 0.6774,
        0.6,
        h=0.6774,
        Om0=0.3089,
        Ob0=0.0486,
        Tcmb0=2.7255,
        sigma8=0.8159,
        ns=0.9667,
    )

    kwargs = dict(
        mass_at_200=1.0e9,
        sigma_over_m=10.0,
        t_age=10.0,
        redshift_object=0.6,
        redshift_source=2.5,
        cosmology=ag.cosmo.Planck15(),
    )
    profile = ag.mp.KaplinghatCoredNFWM200Sph(c200=concentration, **kwargs)

    # The scipy brentq root of rate(r) * t_age = 1 before PyAutoGalaxy#778 (in arcsec), and the
    # core matched to it.
    assert profile.interaction_radius == pytest.approx(0.27023961781381534, rel=1.0e-10)
    assert profile.central_density == pytest.approx(0.13018121097355084, rel=1.0e-10)
    assert profile.isothermal_radius == pytest.approx(0.04098976100197656, rel=1.0e-10)

    profile = ag.mp.KaplinghatCoredNFWMCRLudlowSph(**kwargs)
    assert profile.interaction_radius == pytest.approx(0.27023961781381534, rel=1.0e-5)


@requires_jax
@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"kappa_s": 0.2, "scale_radius": 2.0, "interaction_radius": 0.5},
        {"sigma_over_m": 0.0},
    ],
    ids=["defaults", "large_core", "nfw_limit"],
)
def test__numpy_and_jax_agree(kwargs):
    import jax
    import jax.numpy as jnp

    profile = ag.mp.KaplinghatCoredNFWSph(centre=(0.1, -0.2), **kwargs)
    radii = [0.0, 1.0e-9, 1.0e-4, 0.03, 0.2, 1.0, 4.0]

    with jax.enable_x64(True):
        values_jax = _radial_quantities(profile, radii, xp=jnp)
    values_np = _radial_quantities(profile, radii)

    for value_np, value_jax in zip(values_np, values_jax):
        np.testing.assert_allclose(value_jax, value_np, rtol=1.0e-12, atol=0.0)


LENSING_QUANTITIES = ["deflections_yx", "convergence", "potential"]


def _summed_lensing(cls, names, quantity, xp):
    """
    A weighted sum of the convergence, deflections or potential at a few points (one on the centre, except for the
    convergence) of ``cls(**dict(zip(names, theta)))``, with ``cy`` / ``cx`` the centre.
    """
    points = [(0.3, 0.7), (-0.5, 0.2), (0.01, -0.02), (1.5, -2.0), (0.1, -0.2)]
    grid = ag.Grid2DIrregular(points[:4] if quantity == "convergence" else points)

    def summed(theta):
        kwargs = {name: theta[i] for i, name in enumerate(names)}
        if "cy" in kwargs:
            kwargs["centre"] = (kwargs.pop("cy"), kwargs.pop("cx"))
        value = getattr(cls(**kwargs), f"{quantity}_2d_from")(grid=grid, xp=xp)
        value = getattr(value, "array", value)
        weights = 0.1 * np.arange(1, value.size + 1).reshape(value.shape)
        return xp.sum(value * weights)

    return summed


@functools.lru_cache(maxsize=None)
def _gradient_program(cls, names, quantity):
    """The jitted gradient of ``_summed_lensing``, compiled once for all the tests which use it."""
    import jax
    import jax.numpy as jnp

    return jax.jit(jax.grad(_summed_lensing(cls, names, quantity, jnp)))


def gradient_from(cls, names, quantity, theta):
    import jax

    with jax.enable_x64(True):
        return np.asarray(
            _gradient_program(cls, names, quantity)(np.asarray(theta, dtype=float))
        )


@functools.lru_cache(maxsize=None)
def _native_program(cls, names, native_names):
    """
    The jitted function of the physical parameters ``names`` of ``cls`` which returns its attributes
    ``native_names``, and their Jacobian.
    """
    import jax
    import jax.numpy as jnp

    def native(theta):
        profile = cls(**{name: theta[i] for i, name in enumerate(names)})
        values = jnp.stack([getattr(profile, name) for name in native_names])
        return values, values

    return jax.jit(jax.jacrev(native, has_aux=True))


def finite_differences_from(cls, names, quantity, theta):
    theta = np.asarray(theta, dtype=float)
    summed = _summed_lensing(cls, names, quantity, np)
    finite_differences = []
    for i in range(theta.size):
        step = 1.0e-5 * max(abs(theta[i]), 1.0e-2)
        up, down = theta.copy(), theta.copy()
        up[i] += step
        down[i] -= step
        finite_differences.append((summed(up) - summed(down)) / (2.0 * step))
    return finite_differences


def assert_grad_matches_finite_differences(cls, names, quantity, theta, rtol):
    gradient = gradient_from(cls, names, quantity, theta)

    assert np.all(np.isfinite(gradient))
    np.testing.assert_allclose(
        gradient,
        finite_differences_from(cls, names, quantity, theta),
        rtol=rtol,
        atol=0.0,
    )


def assert_physical_grad_matches_finite_differences(
    cls, names, native_cls, native_names, quantity, theta, rtol
):
    """
    The gradient of a class whose constructor converts physical parameters to those of ``native_cls``, its parent.

    It is the gradient of ``native_cls`` times the Jacobian of the constructor, by the chain rule, because their
    joint program takes several times longer to compile. The finite differences are of ``cls`` itself.
    """
    import jax

    # It has the lensing calculations of its parent, so only the constructor is differentiated below.
    assert cls.__mro__[1] is native_cls
    assert [name for name in vars(cls) if name.endswith("_from")] == []

    with jax.enable_x64(True):
        jacobian, native = _native_program(cls, names, native_names[2:])(
            np.asarray(theta, dtype=float)
        )

    native_gradient = gradient_from(
        native_cls, native_names, quantity, np.concatenate([[0.0, 0.0], native])
    )
    gradient = native_gradient[2:] @ np.asarray(jacobian)

    assert np.all(np.isfinite(gradient))
    np.testing.assert_allclose(
        gradient,
        finite_differences_from(cls, names, quantity, theta),
        rtol=rtol,
        atol=0.0,
    )


def assert_native_parameters_match_numpy(cls, names, native_names, theta):
    import jax

    theta = np.asarray(theta, dtype=float)

    with jax.enable_x64(True):
        _, native = _native_program(cls, names, native_names[2:])(theta)

    profile = cls(**dict(zip(names, theta)))
    expected = [getattr(profile, name) for name in native_names[2:]]

    np.testing.assert_allclose(native, expected, rtol=1.0e-10, atol=0.0)


SIGMA_NAMES = ("cy", "cx", "kappa_s", "scale_radius", "sigma_over_m", "t_age")
RADIUS_NAMES = ("cy", "cx", "kappa_s", "scale_radius", "interaction_radius")


@requires_jax
@pytest.mark.usefixtures("fast_jax_compiles")
@pytest.mark.parametrize("quantity", LENSING_QUANTITIES)
@pytest.mark.parametrize(
    "names, theta",
    [
        (SIGMA_NAMES, [0.05, -0.1, 0.1, 1.2, 2.0, 10.0]),
        (RADIUS_NAMES, [0.05, -0.1, 0.1, 1.2, 0.3]),
    ],
    ids=["sigma_over_m", "interaction_radius"],
)
def test__jax_grad_matches_finite_differences(names, theta, quantity):
    assert_grad_matches_finite_differences(
        cls=ag.mp.KaplinghatCoredNFWSph,
        names=names,
        quantity=quantity,
        theta=theta,
        rtol=1.0e-6,
    )


MCR_NAMES = (
    "mass_at_200",
    "sigma_over_m",
    "t_age",
    "redshift_object",
    "redshift_source",
)
MCR_THETA = [1.0e9, 10.0, 10.0, 0.6, 2.5]


@requires_jax
@pytest.mark.usefixtures("fast_jax_compiles")
def test__mcr__native_parameters_match_numpy():
    assert_native_parameters_match_numpy(
        cls=ag.mp.KaplinghatCoredNFWMCRLudlowSph,
        names=MCR_NAMES,
        native_names=RADIUS_NAMES,
        theta=MCR_THETA,
    )


@requires_jax
@pytest.mark.usefixtures("fast_jax_compiles")
@pytest.mark.parametrize("quantity", LENSING_QUANTITIES)
def test__mcr__jax_grad_matches_finite_differences(quantity):
    assert_physical_grad_matches_finite_differences(
        cls=ag.mp.KaplinghatCoredNFWMCRLudlowSph,
        names=MCR_NAMES,
        native_cls=ag.mp.KaplinghatCoredNFWSph,
        native_names=RADIUS_NAMES,
        quantity=quantity,
        theta=MCR_THETA,
        rtol=1.0e-6,
    )


@requires_jax
@pytest.mark.usefixtures("fast_jax_compiles")
@pytest.mark.parametrize("quantity", LENSING_QUANTITIES)
@pytest.mark.parametrize(
    "names, theta",
    [
        (SIGMA_NAMES, [0.0, 0.0, 0.1, 1.2, 0.0, 10.0]),
        (RADIUS_NAMES, [0.0, 0.0, 0.1, 1.2, 0.0]),
    ],
    ids=["sigma_over_m", "interaction_radius"],
)
def test__jax_grad_finite_in_nfw_limit(names, theta, quantity):
    gradient = gradient_from(ag.mp.KaplinghatCoredNFWSph, names, quantity, theta)

    assert np.all(np.isfinite(gradient))


@requires_jax
@pytest.mark.usefixtures("fast_jax_compiles")
def test__jit_constructs_profile_from_traced_parameters():
    import jax
    import jax.numpy as jnp

    grid = ag.Grid2DIrregular([(0.3, 0.7), (-0.5, 0.2), (0.0, 0.0)])

    def deflections(kappa_s, scale_radius, sigma_over_m):
        profile = ag.mp.KaplinghatCoredNFWSph(
            centre=(0.0, 0.0),
            kappa_s=kappa_s,
            scale_radius=scale_radius,
            sigma_over_m=sigma_over_m,
        )
        return profile.deflections_yx_2d_from(grid=grid, xp=jnp).array

    with jax.enable_x64(True):
        jitted = np.asarray(jax.jit(deflections)(0.1, 1.2, 2.0))

    expected = ag.mp.KaplinghatCoredNFWSph(
        kappa_s=0.1, scale_radius=1.2, sigma_over_m=2.0
    ).deflections_yx_2d_from(grid=grid)

    np.testing.assert_allclose(jitted, np.asarray(expected), rtol=1.0e-12, atol=0.0)
