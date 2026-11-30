import numpy as np
import pytest

import autogalaxy as ag

grid = ag.Grid2DIrregular([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [2.0, 4.0]])


# fmt: off
# profile_cls, kwargs, point, deflection_y, deflection_x, rel
@pytest.mark.parametrize(
    "profile_cls, kwargs, point, deflection_y, deflection_x, rel",
    [
        (ag.mp.PowerLawSph, dict(centre=(0.2, 0.2), einstein_radius=1.0, slope=2.0), [0.1875, 0.1625], -0.31622, -0.94868, 1e-3),
        (ag.mp.PowerLawSph, dict(centre=(0.2, 0.2), einstein_radius=1.0, slope=2.5), [0.1875, 0.1625], -1.59054, -4.77162, 1e-3),
        (ag.mp.PowerLawSph, dict(centre=(0.2, 0.2), einstein_radius=1.0, slope=1.5), [0.1875, 0.1625], -0.06287, -0.18861, 1e-3),
        (ag.mp.PowerLaw, dict(centre=(0, 0), ell_comps=(0.0, 0.333333), einstein_radius=1.0, slope=2.0), [0.1625, 0.1625], 0.79421, 0.50734, 1e-3),
        (ag.mp.PowerLaw, dict(centre=(0, 0), ell_comps=(0.0, 0.333333), einstein_radius=1.0, slope=2.5), [0.1625, 0.1625], 1.29641, 0.99629, 1e-3),
        (ag.mp.PowerLaw, dict(centre=(0, 0), ell_comps=(0.0, 0.333333), einstein_radius=1.0, slope=1.5), [0.1625, 0.1625], 0.48036, 0.26729, 1e-3),
    ],
    ids=["power_law_sph_slope_2", "power_law_sph_slope_25", "power_law_sph_slope_15", "power_law_ell_slope_2", "power_law_ell_slope_25", "power_law_ell_slope_15"],
)
# fmt: on
def test__deflections_yx_2d_from(
    profile_cls, kwargs, point, deflection_y, deflection_x, rel
):
    mp = profile_cls(**kwargs)

    deflections = mp.deflections_yx_2d_from(grid=ag.Grid2DIrregular([point]))

    assert deflections[0, 0] == pytest.approx(deflection_y, rel)
    assert deflections[0, 1] == pytest.approx(deflection_x, rel)


def test__deflections_yx_2d_from__power_law_ell_slope_19():
    mp = ag.mp.PowerLaw(
        centre=(-0.7, 0.5),
        ell_comps=(0.152828, -0.088235),
        einstein_radius=1.3,
        slope=1.9,
    )

    deflections = mp.deflections_yx_2d_from(grid=ag.Grid2DIrregular([[0.1625, 0.1625]]))

    # assert deflections[0, 0] == pytest.approx(1.12841, 1e-3)
    # assert deflections[0, 1] == pytest.approx(-0.60205, 1e-3)


@pytest.mark.parametrize(
    "func",
    ["deflections_yx_2d_from", "convergence_2d_from", "potential_2d_from"],
    ids=["deflections", "convergence", "potential"],
)
def test__elliptical_vs_spherical(func):
    elliptical = ag.mp.PowerLaw(
        centre=(1.1, 1.1),
        ell_comps=(0.0, 0.0),
        einstein_radius=3.0,
        slope=2.4,
    )

    spherical = ag.mp.PowerLawSph(centre=(1.1, 1.1), einstein_radius=3.0, slope=2.4)

    assert getattr(elliptical, func)(grid=grid).array == pytest.approx(
        getattr(spherical, func)(grid=grid).array, 1e-4
    )


# fmt: off
# profile_cls, kwargs, point, expected, rel
@pytest.mark.parametrize(
    "profile_cls, kwargs, point, expected, rel",
    [
        (ag.mp.PowerLawSph, dict(centre=(0.0, 0.0), einstein_radius=1.0, slope=2.0), [1.0, 0.0], 0.5, 1e-3),
        (ag.mp.PowerLawSph, dict(centre=(0.0, 0.0), einstein_radius=2.0, slope=2.2), [2.0, 0.0], 0.4, 1e-3),
        (ag.mp.PowerLaw, dict(centre=(0.0, 0.0), ell_comps=(0.0, 0.333333), einstein_radius=1.0, slope=2.3), [0.0, 1.0], 0.466666, 1e-3),
        (ag.mp.PowerLaw, dict(centre=(0.0, 0.0), ell_comps=(0.0, 0.333333), einstein_radius=2.0, slope=1.7), [0.0, 1.0], 1.4079, 1e-3),
    ],
    ids=["power_law_sph_config_1", "power_law_sph_config_2", "power_law_ell_config_1", "power_law_ell_config_2"],
)
# fmt: on
def test__convergence_2d_from(profile_cls, kwargs, point, expected, rel):
    mp = profile_cls(**kwargs)

    convergence = mp.convergence_2d_from(grid=ag.Grid2DIrregular([point]))

    assert convergence == pytest.approx(expected, rel)


# fmt: off
# profile_cls, kwargs, point, expected, rel
@pytest.mark.parametrize(
    "profile_cls, kwargs, point, expected, rel",
    [
        (ag.mp.PowerLawSph, dict(centre=(-0.7, 0.5), einstein_radius=1.3, slope=2.3), [0.1625, 0.1625], 1.90421, 1e-3),
        (ag.mp.PowerLawSph, dict(centre=(-0.7, 0.5), einstein_radius=1.3, slope=1.8), [0.1625, 0.1625], 0.93758, 1e-3),
        (ag.mp.PowerLaw, dict(centre=(-0.7, 0.5), ell_comps=(0.152828, -0.088235), einstein_radius=1.3, slope=2.2), [0.1625, 0.1625], 1.53341, 1e-3),
        (ag.mp.PowerLaw, dict(centre=(-0.7, 0.5), ell_comps=(0.152828, -0.088235), einstein_radius=1.3, slope=1.8), [0.1625, 0.1625], 0.96723, 1e-3),
    ],
    ids=["power_law_sph_config_1", "power_law_sph_config_2", "power_law_ell_config_1", "power_law_ell_config_2"],
)
# fmt: on
def test__potential_2d_from(profile_cls, kwargs, point, expected, rel):
    mp = profile_cls(**kwargs)

    potential = mp.potential_2d_from(grid=ag.Grid2DIrregular([point]))

    assert potential == pytest.approx(expected, rel)
