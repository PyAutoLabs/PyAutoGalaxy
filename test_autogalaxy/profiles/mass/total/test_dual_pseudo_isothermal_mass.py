import importlib.util

import numpy as np
import pytest

import autogalaxy as ag
from autogalaxy.profiles.mass.total import dual_pseudo_isothermal_mass as dpie

requires_jax = pytest.mark.skipif(
    importlib.util.find_spec("jax") is None,
    reason="requires jax",
)

grid = ag.Grid2DIrregular([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [2.0, 4.0]])


# The elliptical case is the first deviation from the potential profile, due to ellipticity.
# fmt: off
# profile_cls, kwargs, point, deflection_y, deflection_x, rel
@pytest.mark.parametrize(
    "profile_cls, kwargs, point, deflection_y, deflection_x, rel",
    [
        (ag.mp.dPIEMassB0Sph, dict(centre=(-0.7, 0.5), b0=5.2, ra=2.0, rs=3.0), [0.1875, 0.1625], 1.033080741, -0.39286169026, 1e-4),
        (ag.mp.dPIEMassB0Sph, dict(centre=(-0.1, 0.1), b0=20.0, ra=2.0, rs=3.0), [0.1875, 0.1625], 1.4212977207, 0.308977765378, 1e-4),
        (ag.mp.dPIEMassB0, dict(centre=(0, 0), ell_comps=(0.0, 0.333333), b0=4.0, ra=2.0, rs=3.0), [0.1625, 0.1625], 0.21461366, 0.10753914, 1e-3),
    ],
    ids=["sph_config_1", "sph_config_2", "elliptical"],
)
# fmt: on
def test__deflections_yx_2d_from(
    profile_cls, kwargs, point, deflection_y, deflection_x, rel
):
    mp = profile_cls(**kwargs)

    deflections = mp.deflections_yx_2d_from(grid=ag.Grid2DIrregular([point]))

    assert deflections[0, 0] == pytest.approx(deflection_y, rel)
    assert deflections[0, 1] == pytest.approx(deflection_x, rel)


def test__deflections_yx_2d_from__elliptical_vs_spherical():
    # |e| ~ 1e-6 moves the deflections by O(1e-6) relative to the spherical profile; before
    # PyAutoGalaxy#777 ellipticities below 1e-5 were clamped to 1e-5, so this could only be loose.
    elliptical = ag.mp.dPIEMassB0(
        centre=(1.1, 1.1), ell_comps=(0.000001, 0.0000001), b0=12.0, ra=2.0, rs=3.0
    )
    spherical = ag.mp.dPIEMassB0Sph(centre=(1.1, 1.1), b0=12.0, ra=2.0, rs=3.0)

    assert elliptical.deflections_yx_2d_from(grid=grid).array == pytest.approx(
        spherical.deflections_yx_2d_from(grid=grid).array, 1e-5
    )


def _kk_eq_4_1_2(x, y, eps, rcore):
    """
    Kassiola & Kovner (1993) Eq. 4.1.2 as written, zci * log(znum / zden): the expression `_ci05`
    evaluated before PyAutoGalaxy#777, accurate away from the centre for eps >= 1e-5.
    """
    sqe = np.sqrt(eps)
    q = (1.0 - eps) / (1.0 + eps)
    rem2 = x**2 / (1.0 + eps) ** 2 + y**2 / (1.0 - eps) ** 2
    znum = q * x + 1j * (2.0 * sqe * np.sqrt(rcore**2 + rem2) - y / q)
    zden = x + 1j * (2.0 * rcore * sqe - y)
    return -0.5j * (1.0 - eps**2) / sqe * np.log(znum / zden)


def _kk_eq_4_1_2_cut(x, y, eps, rcore, rcut):
    """The dPIE difference of `_kk_eq_4_1_2`, as one logarithm of the ratio (Lenstool ci05f)."""
    sqe = np.sqrt(eps)
    q = (1.0 - eps) / (1.0 + eps)
    rem2 = x**2 / (1.0 + eps) ** 2 + y**2 / (1.0 - eps) ** 2

    def zis(r):
        znum = q * x + 1j * (2.0 * sqe * np.sqrt(r**2 + rem2) - y / q)
        zden = x + 1j * (2.0 * r * sqe - y)
        return znum / zden

    return -0.5j * (1.0 - eps**2) / sqe * np.log(zis(rcore) / zis(rcut))


@pytest.mark.parametrize("eps", [1.0e-5, 1.0e-3, 0.1, 0.5, 0.9])
def test__ci05__unchanged_from_eq_4_1_2_above_former_clamp(eps):
    """
    The eps = 0 regular form of `_ci05` / `_ci05f` (PyAutoGalaxy#777) is the same function as
    Eq. 4.1.2 where the latter is accurate (eps >= 1e-5, away from the centre).
    """
    rng = np.random.default_rng(1)
    y, x = rng.uniform(-3.0, 3.0, (2, 200))
    y = np.concatenate([y, [0.0, 0.3, -2.0]])
    x = np.concatenate([x, [0.3, 0.0, 0.0]])

    assert dpie._ci05(x, y, eps, 0.05) == pytest.approx(
        _kk_eq_4_1_2(x, y, eps, 0.05), rel=1.0e-10, abs=0.0
    )
    assert dpie._ci05f(x, y, eps, 0.05, 5.0) == pytest.approx(
        _kk_eq_4_1_2_cut(x, y, eps, 0.05, 5.0), rel=1.0e-10, abs=0.0
    )


def _circular_grid():
    return ag.Grid2DIrregular(
        [(0.0, 0.0), (1.0e-9, 0.0), (0.3, 0.7), (-0.5, 0.2), (2.0, -1.0), (0.0, 4.0)]
    )


def _backends():
    return [
        pytest.param("numpy", id="numpy"),
        pytest.param("jax", id="jax", marks=requires_jax),
    ]


def _deflections(profile, grid, backend):
    if backend == "numpy":
        return np.asarray(profile.deflections_yx_2d_from(grid=grid))

    import jax
    import jax.numpy as jnp

    with jax.enable_x64(True):
        return np.asarray(profile.deflections_yx_2d_from(grid=grid, xp=jnp).array)


@pytest.mark.parametrize("backend", _backends())
def test__deflections_yx_2d_from__zero_ellipticity_is_exactly_spherical(backend):
    """
    At ell_comps = (0, 0) the elliptical profiles are the circular ones, with no 1e-5 clamp
    (PyAutoGalaxy#777): dPIEMassB0 equals dPIEMassB0Sph, PIEMass the circular PIE
    b0 (sqrt(r^2 + ra^2) - ra) / r^2 (x, y), and both are 0 at the centre.
    """
    grid = _circular_grid()

    elliptical = ag.mp.dPIEMassB0(ell_comps=(0.0, 0.0), ra=0.05, rs=5.0, b0=0.3)
    spherical = ag.mp.dPIEMassB0Sph(ra=0.05, rs=5.0, b0=0.3)

    assert _deflections(elliptical, grid, backend) == pytest.approx(
        _deflections(spherical, grid, backend), rel=1.0e-13, abs=1.0e-300
    )

    y, x = np.asarray(grid.array).T
    r2 = x**2 + y**2
    factor = 0.3 / (np.sqrt(np.where(r2 == 0, 1.0, r2) + 0.05**2) + 0.05)
    pie = ag.mp.PIEMass(ell_comps=(0.0, 0.0), ra=0.05, b0=0.3)

    assert _deflections(pie, grid, backend) == pytest.approx(
        np.stack([factor * y, factor * x], axis=1), rel=1.0e-13, abs=1.0e-300
    )


NEAR_CIRCULAR_POINTS = np.array(
    [[0.7, -1.1], [1.9, 0.4], [-0.03, 0.02], [0.0, 1.3], [6.0, -9.0]]
)

# At, below and just above the potential's 1e-5 ellipticity clamp.
NEAR_CIRCULAR_ELL_COMPS = [
    (0.0, 0.0),
    (1.0e-8, 0.0),
    (-6.0e-8, 8.0e-8),
    (3.0e-6, -4.0e-6),
    (0.0, -9.9e-6),
    (1.0e-5, 0.0),
    (1.0e-5, 2.0e-5),
]


def _dpie_near_circular(ell_comps):
    return ag.mp.dPIEMassB0(ell_comps=ell_comps, ra=0.05, rs=5.0, b0=1.3)


@pytest.mark.parametrize("backend", _backends())
@pytest.mark.parametrize("ell_comps", NEAR_CIRCULAR_ELL_COMPS)
def test__potential_2d_from__near_circular_is_line_integral_of_deflections(
    ell_comps, backend
):
    """
    The potential is the integral of the deflections (exact through ell_comps = (0, 0)) along the ray
    from the centre. Below its 1e-5 ellipticity clamp it was that of a 1e-5 ellipse, 1e-5 off.
    """
    nodes, weights = np.polynomial.legendre.leggauss(200)
    t = 0.5 * (nodes + 1.0)
    u, du = t**4, 0.5 * weights * 4.0 * t**3  # nodes clustered at the core

    profile = _dpie_near_circular(ell_comps)
    ray = (u[:, None, None] * NEAR_CIRCULAR_POINTS[None]).reshape(-1, 2)
    deflections = _deflections(profile, ag.Grid2DIrregular(ray), "numpy").reshape(
        len(u), -1, 2
    )
    reference = np.einsum("u,ugc,gc->g", du, deflections, NEAR_CIRCULAR_POINTS)

    grid = ag.Grid2DIrregular(NEAR_CIRCULAR_POINTS)
    if backend == "numpy":
        potential = np.asarray(profile.potential_2d_from(grid=grid))
    else:
        import jax
        import jax.numpy as jnp

        with jax.enable_x64(True):
            potential = np.asarray(profile.potential_2d_from(grid=grid, xp=jnp).array)

    assert potential == pytest.approx(reference, rel=1.0e-9, abs=0.0)


@requires_jax
@pytest.mark.parametrize("mode", ["jacfwd", "jacrev"])
def test__potential_2d_from__near_circular_ell_comps_gradient(mode):
    """
    The JAX gradient of the potential with respect to ell_comps at and near (0, 0). Below the 1e-5
    clamp the ellipse was held at 1e-5 while its position angle still followed ell_comps, so the
    gradient was too large by 1e-5 / |ell_comps|: a factor of 1000 at (0, 0), where
    `convert._nudge_off_origin` sets |ell_comps| = 1e-8.

    The potential is smooth through (0, 0), so the reference is a fourth-order central difference of
    NumPy values, whose steps of 1e-3 and 2e-3 are far above the clamp.
    """
    import jax
    import jax.numpy as jnp

    grid = ag.Grid2DIrregular(NEAR_CIRCULAR_POINTS)

    def func(e, xp=np):
        potential = _dpie_near_circular((e[0], e[1])).potential_2d_from(
            grid=grid, xp=xp
        )
        return potential.array

    step = 1.0e-3

    with jax.enable_x64(True):
        jacobian = jax.jit(getattr(jax, mode)(lambda e: func(e, xp=jnp)))

        for ell_comps in NEAR_CIRCULAR_ELL_COMPS:
            e = np.array(ell_comps)
            reference = np.stack(
                [
                    (
                        8.0 * (func(e + step * d) - func(e - step * d))
                        - (func(e + 2.0 * step * d) - func(e - 2.0 * step * d))
                    )
                    / (12.0 * step)
                    for d in np.eye(2)
                ],
                axis=-1,
            )
            error = np.abs(np.asarray(jacobian(jnp.asarray(e))) - reference)

            assert np.all(
                error < 1.0e-3 * np.max(np.abs(reference), axis=1, keepdims=True)
            ), ell_comps


def test__convergence_func__matches_private_helper():
    """Regression: dPIEMassB0 must override the abstract `convergence_func`
    so MGEDecomposer.decompose_convergence_via_mge (which walks the
    convergence radially during MGE potential decomposition) doesn't
    fall through to the abstract NotImplementedError. The shim delegates
    to the existing `_convergence` radial helper that `convergence_2d_from`
    already uses."""

    import numpy as np

    mp = ag.mp.dPIEMassB0(centre=(0.0, 0.0), b0=5.2, ra=2.0, rs=3.0)

    # Scalar radius: equals the _convergence formula directly.
    assert mp.convergence_func(1.5) == pytest.approx(mp._convergence(1.5), 1e-12)

    # 1-D array of radii: shape preserved, element-wise equality.
    radii = np.array([0.1, 0.5, 1.0, 2.5, 5.0])
    expected = mp._convergence(radii)
    actual = mp.convergence_func(radii)
    assert actual.shape == radii.shape
    assert actual == pytest.approx(expected, 1e-12)

    # dPIEMassB0Sph inherits the override from dPIEMassB0.
    sph = ag.mp.dPIEMassB0Sph(centre=(0.0, 0.0), b0=5.2, ra=2.0, rs=3.0)
    assert sph.convergence_func(1.5) == pytest.approx(sph._convergence(1.5), 1e-12)


def test__from_lenstool__b0_conversion__matches_isothermal_relation():
    # b0 = 6 * 648000 * (sigma_LT / c)^2 * (D_LS / D_S); cross-checked via the independent
    # cosmology.velocity_dispersion_from (isothermal theta_E -> sigma_0), which must
    # recover the central dispersion sigma_0 = sqrt(3/2) * sigma_LT.

    cosmology = ag.cosmo.Planck15()

    mp = ag.mp.dPIEMassB0Sph.from_lenstool(
        sigma=1000.0,
        r_core=0.1,
        r_cut=20.0,
        redshift_object=0.5,
        redshift_source=2.0,
        cosmology=cosmology,
    )

    sigma_0 = cosmology.velocity_dispersion_from(
        redshift_0=0.5, redshift_1=2.0, einstein_radius=mp.b0
    )

    assert sigma_0 == pytest.approx(1000.0 * (1.5**0.5), rel=1e-6)


def test__from_lenstool__b0_explicit_value():
    # Pure prefactor check with the distance ratio divided out:
    # b0 / (D_LS / D_S) = 6 * 648000 * (sigma / c)^2.

    cosmology = ag.cosmo.Planck15()

    mp = ag.mp.dPIEMassB0Sph.from_lenstool(
        sigma=250.0,
        redshift_object=0.3,
        redshift_source=1.5,
        cosmology=cosmology,
    )

    d_s = cosmology.angular_diameter_distance_to_earth_in_kpc_from(redshift=1.5)
    d_ls = cosmology.angular_diameter_distance_between_redshifts_in_kpc_from(
        redshift_0=0.3, redshift_1=1.5
    )

    assert mp.b0 / (d_ls / d_s) == pytest.approx(
        6.0 * 648000.0 * (250.0 / 299792.458) ** 2, rel=1e-8
    )


def test__from_lenstool__ellipticity_conversion__matches_lenstool_internal():
    # Lenstool converts emass = (a^2-b^2)/(a^2+b^2) to epot = (1 - sqrt(1 - emass^2)) / emass
    # (set_lens.c) and passes epot to ci05f; the port's _ellip() = |ell_comps| must equal it.

    emass = 0.4

    mp = ag.mp.dPIEMassB0.from_lenstool(ellipticity=emass, angle_pos=0.0)

    epot_lenstool = (1.0 - (1.0 - emass**2) ** 0.5) / emass

    assert mp._ellip() == pytest.approx(epot_lenstool, rel=1e-10)

    axis_ratio = ((1.0 - emass) / (1.0 + emass)) ** 0.5

    assert mp._ellip() == pytest.approx(
        (1.0 - axis_ratio) / (1.0 + axis_ratio), rel=1e-10
    )


def test__from_lenstool__angle_and_radii_passthrough():
    mp = ag.mp.dPIEMassB0.from_lenstool(
        centre=(0.1, -0.2),
        ellipticity=0.3,
        angle_pos=45.0,
        sigma=200.0,
        r_core=0.15,
        r_cut=12.0,
    )

    assert mp.centre == (0.1, -0.2)
    assert mp.ra == 0.15
    assert mp.rs == 12.0

    axis_ratio = ((1.0 - 0.3) / (1.0 + 0.3)) ** 0.5
    ell_comps = ag.convert.ell_comps_from(axis_ratio=axis_ratio, angle=45.0)

    assert mp.ell_comps[0] == pytest.approx(ell_comps[0], rel=1e-10)
    assert mp.ell_comps[1] == pytest.approx(ell_comps[1], rel=1e-10)


def test__from_lenstool__sph_matches_elliptical_zero_ellipticity():
    kwargs = dict(
        sigma=300.0, r_core=0.2, r_cut=15.0, redshift_object=0.4, redshift_source=1.8
    )

    sph = ag.mp.dPIEMassB0Sph.from_lenstool(**kwargs)
    ell = ag.mp.dPIEMassB0.from_lenstool(ellipticity=0.0, angle_pos=0.0, **kwargs)

    grid_check = ag.Grid2DIrregular([[0.5, 0.8], [1.5, -0.3]])

    sph_deflections = sph.deflections_yx_2d_from(grid=grid_check)
    ell_deflections = ell.deflections_yx_2d_from(grid=grid_check)

    assert sph_deflections[0, 0] == pytest.approx(ell_deflections[0, 0], rel=1e-4)
    assert sph_deflections[1, 1] == pytest.approx(ell_deflections[1, 1], rel=1e-4)


def test__from_lenstool__isothermal_limit_deflection_equals_b0():
    # ra -> 0, rs -> inf, e = 0: the dPIE tends to a SIS whose deflection magnitude is b0
    # everywhere, so b0 is the Einstein radius in this limit.

    mp = ag.mp.dPIEMassB0Sph.from_lenstool(
        sigma=800.0, r_core=1e-5, r_cut=1e6, redshift_object=0.5, redshift_source=2.0
    )

    deflections = mp.deflections_yx_2d_from(grid=ag.Grid2DIrregular([[0.0, 3.0]]))

    assert deflections[0, 1] == pytest.approx(mp.b0, rel=1e-3)


def test__potential_2d_from__gradient_matches_deflections():
    # The analytic potential (Lenstool pi05 port) must be exactly consistent with the
    # ci05f deflections: finite-difference grad(psi) = alpha, including rotation.

    mp = ag.mp.dPIEMassB0(
        centre=(0.1, -0.3), ell_comps=(0.15, 0.1), ra=1.5, rs=30.0, b0=10.0
    )

    eps_fd = 1e-6
    y, x = 0.8, 1.3

    grid_fd = ag.Grid2DIrregular(
        [
            [y, x + eps_fd],
            [y, x - eps_fd],
            [y + eps_fd, x],
            [y - eps_fd, x],
        ]
    )

    psi = mp.potential_2d_from(grid=grid_fd)

    alpha_fd_x = (psi[0] - psi[1]) / (2 * eps_fd)
    alpha_fd_y = (psi[2] - psi[3]) / (2 * eps_fd)

    alpha = mp.deflections_yx_2d_from(grid=ag.Grid2DIrregular([[y, x]]))

    assert alpha_fd_y == pytest.approx(alpha[0, 0], rel=1e-5)
    assert alpha_fd_x == pytest.approx(alpha[0, 1], rel=1e-5)


def test__potential_2d_from__spherical_limit_matches_quadrature():
    # For a near-circular profile psi(R) = 2 * int_0^R kappa(r) r ln(R/r) dr + ... ;
    # simpler and equivalent: d(psi)/dR must equal the spherical deflection alpha(R).

    import numpy as np

    mp = ag.mp.dPIEMassB0Sph(centre=(0.0, 0.0), ra=2.0, rs=20.0, b0=5.0)

    eps_fd = 1e-6
    R = 4.0

    psi = mp.potential_2d_from(
        grid=ag.Grid2DIrregular([[0.0, R + eps_fd], [0.0, R - eps_fd]])
    )
    alpha_fd = (psi[0] - psi[1]) / (2 * eps_fd)

    alpha = mp.deflections_yx_2d_from(grid=ag.Grid2DIrregular([[0.0, R]]))

    assert alpha_fd == pytest.approx(alpha[0, 1], rel=1e-5)


def test__default_class__matches_from_lenstool_classmethod():
    # The default (Lenstool-native parameterized) class must produce the identical
    # profile to the dPIEMassB0.from_lenstool classmethod converter.

    kwargs = dict(
        centre=(0.1, -0.2),
        ellipticity=0.3,
        angle_pos=45.0,
        sigma=350.0,
        r_core=0.15,
        r_cut=12.0,
        redshift_object=0.4,
        redshift_source=1.8,
    )

    wrapper = ag.mp.dPIEMass(**kwargs)
    constructed = ag.mp.dPIEMassB0.from_lenstool(**kwargs)

    assert wrapper.b0 == pytest.approx(constructed.b0, rel=1e-10)
    assert wrapper.ra == constructed.ra
    assert wrapper.rs == constructed.rs
    assert wrapper.ell_comps[0] == pytest.approx(constructed.ell_comps[0], rel=1e-10)
    assert wrapper.ell_comps[1] == pytest.approx(constructed.ell_comps[1], rel=1e-10)

    grid_check = ag.Grid2DIrregular([[0.5, 0.8]])

    assert wrapper.deflections_yx_2d_from(grid=grid_check)[0, 0] == pytest.approx(
        constructed.deflections_yx_2d_from(grid=grid_check)[0, 0], rel=1e-10
    )

    sph_kwargs = {
        k: v for k, v in kwargs.items() if k not in ("ellipticity", "angle_pos")
    }

    wrapper_sph = ag.mp.dPIEMassSph(**sph_kwargs)
    constructed_sph = ag.mp.dPIEMassB0Sph.from_lenstool(**sph_kwargs)

    assert wrapper_sph.b0 == pytest.approx(constructed_sph.b0, rel=1e-10)


def test__default_class__supports_model_composition():
    # Fitting in Lenstool parameters: af.Model must resolve priors for every __init__
    # arg from the config. The redshifts and cosmology are Constant by default, so
    # only the Lenstool free parameters remain (centre_0, centre_1, ellipticity,
    # angle, sigma, r_core, r_cut), and setting them by hand still overrides the
    # defaults.

    import autofit as af

    model = af.Model(ag.mp.dPIEMass)

    assert model.prior_count == 7

    model.redshift_object = 0.5
    model.redshift_source = 2.0
    model.H0 = 70.0
    model.Om0 = 0.3

    assert model.prior_count == 7

    with pytest.warns(FutureWarning, match="`H0` and `Om0` of the dPIE mass profiles"):
        instance = model.instance_from_unit_vector([0.5] * model.prior_count)

    assert isinstance(instance, ag.mp.dPIEMass)
    assert instance.b0 > 0.0
    assert instance.redshift_source == 2.0
    assert instance.H0 == 70.0
    assert instance.Om0 == 0.3

    model_sph = af.Model(ag.mp.dPIEMassSph)

    assert model_sph.prior_count == 5


@pytest.mark.parametrize(
    "cls, cls_lenstool, kwargs",
    [
        (
            ag.mp.dPIEMassSigma0,
            ag.mp.dPIEMass,
            {"ellipticity": 0.4, "angle_pos": 35.0},
        ),
        (ag.mp.dPIEMassSigma0Sph, ag.mp.dPIEMassSph, {}),
    ],
)
@pytest.mark.parametrize(
    "cosmology", [None, ag.cosmo.FlatLambdaCDM(H0=70.0, Om0=0.3, m_nu=0.0)]
)
def test__sigma_0_classes__match_lenstool_classes(cls, cls_lenstool, kwargs, cosmology):
    kwargs = dict(
        kwargs,
        centre=(0.2, -0.3),
        r_core=0.15,
        r_cut=12.0,
        redshift_object=0.4,
        redshift_source=2.0,
        cosmology=cosmology,
    )

    mp = cls(sigma_0=np.sqrt(1.5) * 250.0, **kwargs)
    mp_lenstool = cls_lenstool(sigma=250.0, **kwargs)

    assert mp.deflections_yx_2d_from(grid=grid).array == pytest.approx(
        mp_lenstool.deflections_yx_2d_from(grid=grid).array, rel=1.0e-12, abs=1.0e-12
    )
    assert mp.convergence_2d_from(grid=grid).array == pytest.approx(
        mp_lenstool.convergence_2d_from(grid=grid).array, rel=1.0e-12
    )
    assert mp.sigma == pytest.approx(250.0, rel=1.0e-12)


def test__sigma_0_classes__b0_is_that_of_an_isothermal_profile():
    cosmology = ag.cosmo.Planck15()

    mp = ag.mp.dPIEMassSigma0Sph(
        sigma_0=250.0, redshift_object=0.4, redshift_source=2.0, cosmology=cosmology
    )

    assert cosmology.velocity_dispersion_from(
        redshift_0=0.4, redshift_1=2.0, einstein_radius=mp.b0
    ) == pytest.approx(250.0, rel=1.0e-6)


@pytest.mark.parametrize(
    "cls, prior_count", [(ag.mp.dPIEMassSigma0, 7), (ag.mp.dPIEMassSigma0Sph, 5)]
)
def test__sigma_0_classes__support_model_composition(cls, prior_count):
    import autofit as af

    model = af.Model(cls)

    assert model.prior_count == prior_count
    assert dict(zip(model.parameter_names, model.parameter_labels))["sigma_0"] == (
        r"\sigma_{\rm 0}"
    )

    model.sigma_0 = af.GaussianPrior(mean=300.0, sigma=20.0)
    instance = model.instance_from_prior_medians()

    assert isinstance(instance, cls)
    assert instance.sigma_0 == pytest.approx(300.0)
    assert instance.b0 == pytest.approx(cls(sigma_0=300.0).b0, rel=1.0e-12)


def test__ra_rs_have_notation_labels_not_the_first_letter_fallback():
    # With no notation entry autofit labels a parameter by its first letter,
    # which renders both `ra` and `rs` as "r" in corner plots and tables.
    import autofit as af

    labels = dict(
        zip(
            af.Model(ag.mp.dPIEPotential).parameter_names,
            af.Model(ag.mp.dPIEPotential).parameter_labels,
        )
    )

    assert labels["ra"] == r"r_{\rm a}"
    assert labels["rs"] == r"r_{\rm s}"


def test__from_b0__returns_internal_parameterization():
    # The non-standard construction path: dPIEMass.from_b0 / dPIEMassSph.from_b0
    # return the internal (ra, rs, b0) classes with the inputs passed through.

    mp = ag.mp.dPIEMass.from_b0(
        centre=(0.1, -0.2), ell_comps=(0.1, 0.05), ra=0.5, rs=10.0, b0=1.3
    )

    assert isinstance(mp, ag.mp.dPIEMassB0)
    assert mp.centre == (0.1, -0.2)
    assert mp.ra == 0.5
    assert mp.rs == 10.0
    assert mp.b0 == 1.3

    sph = ag.mp.dPIEMassSph.from_b0(centre=(0.0, 0.0), ra=0.5, rs=10.0, b0=1.3)

    assert isinstance(sph, ag.mp.dPIEMassB0Sph)
    assert sph.b0 == 1.3


@pytest.mark.parametrize("backend", _backends())
@pytest.mark.parametrize("ell_comps", [(0.1, 0.05), (3.0e-6, 2.0e-6), (0.0, 0.0)])
def test__potential_2d_from__zero_core_is_line_integral_of_deflections(
    ell_comps, backend
):
    """
    The default core radius of `dPIEMassB0` is zero, for which the potential was NaN everywhere.
    """
    points = np.array(
        [[1.0, 0.5], [-0.3, 2.0], [0.0, 1.0], [1.0, 0.0], [-3.0, -4.0], [0.0, 0.0]]
    )
    grid = ag.Grid2DIrregular(points)

    profile = ag.mp.dPIEMassB0(ell_comps=ell_comps, rs=2.0, b0=1.3)
    assert profile.ra == 0.0

    if backend == "numpy":
        potential = np.asarray(profile.potential_2d_from(grid=grid).array)
    else:
        import jax
        import jax.numpy as jnp

        with jax.enable_x64(True):
            potential = np.asarray(
                jax.jit(lambda: profile.potential_2d_from(grid=grid, xp=jnp).array)()
            )

    nodes, weights = np.polynomial.legendre.leggauss(100)
    reference = sum(
        0.5
        * weight
        * np.sum(
            np.asarray(
                profile.deflections_yx_2d_from(
                    grid=ag.Grid2DIrregular(0.5 * (node + 1.0) * points)
                ).array
            )
            * points,
            axis=1,
        )
        for node, weight in zip(nodes, weights)
    )

    assert potential == pytest.approx(reference, abs=1.0e-9)
    assert potential[-1] == 0.0

    # The potential tends to it as ra ln(ra).
    small_core = ag.mp.dPIEMassB0(ell_comps=ell_comps, ra=1.0e-9, rs=2.0, b0=1.3)

    assert potential == pytest.approx(
        np.asarray(small_core.potential_2d_from(grid=grid).array), abs=1.0e-7
    )
