import numpy as np
import pytest

from autogalaxy.profiles.mass import MGEDecomposer

import autogalaxy as ag


# fmt: off
# kwargs, radii_min_divisor, total_sigmas, deflections_via_integral
@pytest.mark.parametrize(
    "kwargs, radii_min_divisor, total_sigmas, deflections_via_integral",
    [
        (dict(centre=(0.0, 0.0), kappa_s=1.0, ell_comps=ag.convert.ell_comps_from(axis_ratio=0.3, angle=100.0), inner_slope=0.5, scale_radius=8.0), 2000.0, 20, [0.26604, 0.58988]),
        (dict(centre=(0.3, 0.2), kappa_s=2.5, ell_comps=ag.convert.ell_comps_from(axis_ratio=0.5, angle=100.0), inner_slope=1.5, scale_radius=4.0), 20000.0, 30, [-5.99032, -4.02541]),
    ],
    ids=["config_1__inner_slope_05", "config_2__inner_slope_15"],
)
# fmt: on
def test__gnfw_deflections_yx_2d_via_mge(
    kwargs, radii_min_divisor, total_sigmas, deflections_via_integral
):
    nfw = ag.mp.gNFW(**kwargs)

    radii_min = nfw.scale_radius / radii_min_divisor
    radii_max = nfw.scale_radius * 30.0
    log_sigmas = np.linspace(np.log(radii_min), np.log(radii_max), total_sigmas)
    sigmas = np.exp(log_sigmas)

    deflections_via_integral = np.array([deflections_via_integral])

    mge_decomp = ag.mp.MGEDecomposer(mass_profile=nfw)

    deflections_via_mge = mge_decomp.deflections_2d_via_mge_from(
        grid=ag.Grid2DIrregular([[0.1875, 0.1625]]),
        xp=np,
        sigma_log_list=sigmas,
        ellipticity_convention="major",
        three_D=True,
    )

    assert deflections_via_integral == pytest.approx(deflections_via_mge, 1.0e-3)


# fmt: off
# kwargs, deflections_via_integral
@pytest.mark.parametrize(
    "kwargs, deflections_via_integral",
    [
        (dict(centre=(-0.4, -0.2), ell_comps=(-0.07142, -0.085116), intensity=5.0, effective_radius=0.2, sersic_index=2.0, mass_to_light_ratio=1.0), [1.1446, 0.79374]),
        (dict(centre=(-0.4, -0.2), ell_comps=(-0.07142, -0.085116), intensity=10.0, effective_radius=0.2, sersic_index=3.0, mass_to_light_ratio=1.0), [2.6134, 1.80719]),
    ],
    ids=["sersic_index_2", "sersic_index_3"],
)
# fmt: on
def test__sersic_deflections_yx_2d_via_mge(kwargs, deflections_via_integral):
    mp = ag.mp.Sersic(**kwargs)

    radii_min = mp.effective_radius / 100.0
    radii_max = mp.effective_radius * 20.0
    log_sigmas = np.linspace(np.log(radii_min), np.log(radii_max), 20)
    sigmas = np.exp(log_sigmas)

    deflections_via_integral = np.array([deflections_via_integral])

    mge_decomp = ag.mp.MGEDecomposer(mass_profile=mp)

    deflections_via_mge = mge_decomp.deflections_2d_via_mge_from(
        grid=ag.Grid2DIrregular([[0.1625, 0.1625]]),
        xp=np,
        sigma_log_list=sigmas,
        ellipticity_convention="circularised",
        three_D=False,
    )

    assert deflections_via_integral == pytest.approx(deflections_via_mge, 1.0e-3)


# fmt: off
# profile_cls, kwargs, radius_attr, radii_min_divisor, radii_max_factor, total_sigmas, three_D, point, rel
@pytest.mark.parametrize(
    "profile_cls, kwargs, radius_attr, radii_min_divisor, radii_max_factor, total_sigmas, three_D, point, rel",
    [
        (ag.mp.cNFWSph, dict(centre=(0.3, 0.2), kappa_s=0.05, scale_radius=1.1, core_radius=0.01), "scale_radius", 1000.0, 200.0, 20, True, [0.1875, 0.1625], 1.0e-3),
        (ag.mp.PowerLaw, dict(centre=(-0.4, -0.2), ell_comps=(0.17142, -0.285116), einstein_radius=0.2, slope=1.8), "einstein_radius", 10000.0, 1000.0, 30, False, [0.1875, 0.1625], 1.0e-2),
        (ag.mp.Chameleon, dict(centre=(-0.4, -0.2), ell_comps=(0.17142, -0.285116), intensity=2.8), "core_radius_0", 10000.0, 10000.0, 30, False, [-0.1875, 0.1625], 1.0e-3),
    ],
    ids=["cnfw", "powerlaw", "chameleon"],
)
# fmt: on
def test__deflections_yx_2d_via_mge__matches_analytic(
    profile_cls,
    kwargs,
    radius_attr,
    radii_min_divisor,
    radii_max_factor,
    total_sigmas,
    three_D,
    point,
    rel,
):
    mp = profile_cls(**kwargs)

    radii_min = getattr(mp, radius_attr) / radii_min_divisor
    radii_max = getattr(mp, radius_attr) * radii_max_factor
    log_sigmas = np.linspace(np.log(radii_min), np.log(radii_max), total_sigmas)
    sigmas = np.exp(log_sigmas)

    deflections_analytic = mp.deflections_yx_2d_from(
        grid=ag.Grid2DIrregular([point]), xp=np
    )

    mge_decomp = ag.mp.MGEDecomposer(mass_profile=mp)

    deflections_via_mge = mge_decomp.deflections_2d_via_mge_from(
        grid=ag.Grid2DIrregular([point]),
        xp=np,
        sigma_log_list=sigmas,
        ellipticity_convention="major",
        three_D=three_D,
    )

    assert deflections_analytic == pytest.approx(deflections_via_mge, rel)


# fmt: off
# profile_cls, kwargs, point, expected
@pytest.mark.parametrize(
    "profile_cls, kwargs, point, expected",
    [
        (ag.mp.DevVaucouleurs, dict(ell_comps=(0.0, 0.333333), intensity=3.0, effective_radius=2.0, mass_to_light_ratio=1.0), [1.0, 0.0], 5.6697),
        (ag.mp.DevVaucouleurs, dict(ell_comps=(0.0, -0.333333), intensity=2.0, effective_radius=3.0, mass_to_light_ratio=1.0), [0.0, 1.0], 7.4455),
        (ag.mp.DevVaucouleurs, dict(ell_comps=(0.0, -0.333333), intensity=4.0, effective_radius=3.0, mass_to_light_ratio=1.0), [0.0, 1.0], 2.0 * 7.4455),
        (ag.mp.DevVaucouleurs, dict(ell_comps=(0.0, -0.333333), intensity=2.0, effective_radius=3.0, mass_to_light_ratio=2.0), [0.0, 1.0], 2.0 * 7.4455),
        (ag.mp.DevVaucouleurs, dict(centre=(0.0, 0.0), intensity=1.0, effective_radius=0.6, mass_to_light_ratio=1.0), [0.0, 1.0], 0.351797),
        (ag.mp.Exponential, dict(ell_comps=(0.0, 0.333333), intensity=3.0, effective_radius=2.0, mass_to_light_ratio=1.0), [1.0, 0.0], 4.9047),
        (ag.mp.Exponential, dict(ell_comps=(0.0, -0.333333), intensity=2.0, effective_radius=3.0, mass_to_light_ratio=1.0), [0.0, 1.0], 4.8566),
        (ag.mp.Exponential, dict(ell_comps=(0.0, -0.333333), intensity=4.0, effective_radius=3.0, mass_to_light_ratio=1.0), [0.0, 1.0], 2.0 * 4.8566),
        (ag.mp.Exponential, dict(ell_comps=(0.0, -0.333333), intensity=2.0, effective_radius=3.0, mass_to_light_ratio=2.0), [0.0, 1.0], 2.0 * 4.8566),
        (ag.mp.Sersic, dict(centre=(0.0, 0.0), intensity=3.0, effective_radius=2.0, sersic_index=2.0, mass_to_light_ratio=1.0), [0.0, 1.5], 4.90657319276),
        (ag.mp.Sersic, dict(centre=(0.0, 0.0), intensity=6.0, effective_radius=2.0, sersic_index=2.0, mass_to_light_ratio=1.0), [0.0, 1.5], 2.0 * 4.90657319276),
        (ag.mp.Sersic, dict(centre=(0.0, 0.0), intensity=3.0, effective_radius=2.0, sersic_index=2.0, mass_to_light_ratio=2.0), [0.0, 1.5], 2.0 * 4.90657319276),
        (ag.mp.Sersic, dict(centre=(0.0, 0.0), ell_comps=(0.0, 0.333333), intensity=3.0, effective_radius=2.0, sersic_index=2.0, mass_to_light_ratio=1.0), [1.0, 0.0], 5.38066670129),
    ],
    ids=[
        "dev_vaucouleurs_config_1", "dev_vaucouleurs_config_2", "dev_vaucouleurs_intensity_4",
        "dev_vaucouleurs_mass_to_light_2", "dev_vaucouleurs_small_effective_radius",
        "exponential_config_1", "exponential_config_2", "exponential_intensity_4",
        "exponential_mass_to_light_2",
        "sersic_intensity_3", "sersic_intensity_6", "sersic_mass_to_light_2", "sersic_elliptical",
    ],
)
# fmt: on
def test__light_profile_convergence_2d_via_mge_from(
    profile_cls, kwargs, point, expected
):
    mp = profile_cls(**kwargs)

    radii_min = mp.effective_radius / 100.0
    radii_max = mp.effective_radius * 20.0
    log_sigmas = np.linspace(np.log(radii_min), np.log(radii_max), 20)
    sigmas = np.exp(log_sigmas)

    mge_decomp = MGEDecomposer(mass_profile=mp)

    convergence = mge_decomp.convergence_2d_via_mge_from(
        grid=ag.Grid2DIrregular([point]),
        sigma_log_list=sigmas,
        ellipticity_convention="circularised",
        three_D=False,
    )

    assert convergence == pytest.approx(expected, 1e-3)


# fmt: off
# profile_cls, kwargs, point, expected, rel
@pytest.mark.parametrize(
    "profile_cls, kwargs, point, expected, rel",
    [
        (ag.mp.NFWSph, dict(centre=(0.0, 0.0), kappa_s=1.0, scale_radius=1.0), [2.0, 0.0], 0.263600141, 1e-2),
        (ag.mp.NFWSph, dict(centre=(0.0, 0.0), kappa_s=1.0, scale_radius=1.0), [0.5, 0.0], 1.388511, 1e-2),
        (ag.mp.NFWSph, dict(centre=(0.0, 0.0), kappa_s=2.0, scale_radius=1.0), [0.5, 0.0], 2.0 * 1.388511, 1e-2),
        (ag.mp.NFWSph, dict(centre=(0.0, 0.0), kappa_s=1.0, scale_radius=2.0), [1.0, 0.0], 1.388511, 1e-2),
        (ag.mp.NFW, dict(centre=(0.0, 0.0), ell_comps=(0.0, 0.333333), kappa_s=1.0, scale_radius=1.0), [0.25, 0.0], 1.388511, 1e-3),
    ],
    ids=["grid_2", "grid_05", "kappa_s_2", "scale_radius_2", "elliptical"],
)
# fmt: on
def test__nfw_convergence_2d_via_mge_from(profile_cls, kwargs, point, expected, rel):
    nfw = profile_cls(**kwargs)

    radii_min = nfw.scale_radius / 2000.0
    radii_max = nfw.scale_radius * 30.0
    log_sigmas = np.linspace(np.log(radii_min), np.log(radii_max), 20)
    sigmas = np.exp(log_sigmas)

    mge_decomp = MGEDecomposer(mass_profile=nfw)

    convergence = mge_decomp.convergence_2d_via_mge_from(
        grid=ag.Grid2DIrregular([point]),
        sigma_log_list=sigmas,
        ellipticity_convention="major",
        three_D=True,
    )

    assert convergence == pytest.approx(expected, rel)


def test__wofz__numpy_path_is_scipy__weideman_path_agrees_to_1e_10():
    """The numpy path is `scipy.special.wofz` itself (max relative error 1.3e-14 against
    an mpmath reference at dps 40); the Weideman (1994) series kept for JAX is accurate
    to ~1.9e-13 on the MGE input domain against the same reference."""
    from scipy.special import wofz

    from autogalaxy.profiles.mass.abstract.mge import _wofz_weideman

    z_list = [
        20.0 + 1j * 0.001,
        7.0 + 1j * 0.1,
        7.0 + 1j * 1e-11,
        2.0 + 1j * 0.001,
        2.0 + 1j * 1.0,
        1.0 + 1j * 0.001,
    ]

    for z in z_list:
        assert MGEDecomposer.wofz(z) == pytest.approx(wofz(z), rel=1.0e-12)
        assert _wofz_weideman(z) == pytest.approx(wofz(z), rel=1.0e-10)


def test__deflections_2d_via_mge_from__spherical_case__is_radial_and_matches_elliptical_limit(
    monkeypatch,
):
    """A profile whose *unclamped* axis ratio is exactly 1 takes the exact radial closed
    form on the numpy path, instead of an elliptical Faddeeva sum at the q = 0.9999 clamp.

    The deflection of a circular profile is exactly radial (no cross-axis component on
    the axes; the clamped elliptical path leaves a spurious ~1e-8 one), and it matches
    the elliptical form in its q -> 1 limit. Reaching that limit needs the 0.9999 clamp
    lifted -- the clamp *is* the ~6e-5 bias the branch removes -- so it is monkeypatched
    away for the comparison only.
    """
    gnfw_sph = ag.mp.gNFWSph(
        centre=(0.0, 0.0), kappa_s=0.2, inner_slope=1.5, scale_radius=10.0
    )

    grid_axes = ag.Grid2DIrregular([[1.0, 0.0], [0.0, 2.5], [-1.7, 0.0], [0.0, 0.0]])

    deflections = gnfw_sph.deflections_yx_2d_from(grid=grid_axes)

    assert deflections[0, 1] == 0.0
    assert deflections[1, 0] == 0.0
    assert deflections[2, 1] == 0.0
    assert deflections[3, 0] == 0.0 and deflections[3, 1] == 0.0

    monkeypatch.setattr(
        MGEDecomposer,
        "axis_ratio",
        lambda self, xp=np: self.mass_profile.axis_ratio(xp=xp),
    )

    ell_comps = ag.convert.ell_comps_from(axis_ratio=0.999999, angle=0.0)

    gnfw_ell = ag.mp.gNFW(
        centre=(0.0, 0.0),
        ell_comps=(float(ell_comps[0]), float(ell_comps[1])),
        kappa_s=0.2,
        inner_slope=1.5,
        scale_radius=10.0,
    )

    grid = ag.Grid2DIrregular([[0.5, 1.0], [-2.0, 0.3], [1.5, -1.5], [0.05, 0.05]])

    deflections_sph = np.asarray(gnfw_sph.deflections_yx_2d_from(grid=grid).array)
    deflections_ell = np.asarray(gnfw_ell.deflections_yx_2d_from(grid=grid).array)

    assert deflections_sph == pytest.approx(deflections_ell, rel=1.0e-5)
