import numpy as np
import pytest

import autogalaxy as ag

grid = ag.Grid2DIrregular([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [2.0, 4.0]])


# fmt: off
# profile_cls, kwargs, point, deflection_y, deflection_x, rel
@pytest.mark.parametrize(
    "profile_cls, kwargs, point, deflection_y, deflection_x, rel",
    [
        (ag.mp.IsothermalCoreSph, dict(centre=(-0.7, 0.5), einstein_radius=1.3, core_radius=0.2), [0.1875, 0.1625], 0.98582, -0.37489, 1e-3),
        (ag.mp.IsothermalCoreSph, dict(centre=(0.2, -0.2), einstein_radius=0.5, core_radius=0.5), [0.1875, 0.1625], -0.00559, 0.16216, 1e-3),
        (ag.mp.IsothermalCore, dict(centre=(-0.7, 0.5), ell_comps=(0.152828, -0.088235), einstein_radius=1.3, core_radius=0.2), [0.1625, 0.1625], 0.95429, -0.52047, 1e-3),
        (ag.mp.IsothermalCore, dict(centre=(0.2, -0.2), ell_comps=(-0.216506, -0.125), einstein_radius=0.5, core_radius=0.5), [0.1625, 0.1625], 0.02097, 0.20500, 1e-3),
    ],
    ids=["isothermal_core_sph_config_1", "isothermal_core_sph_config_2", "isothermal_core_ell_config_1", "isothermal_core_ell_config_2"],
)
# fmt: on
def test__deflections_yx_2d_from(
    profile_cls, kwargs, point, deflection_y, deflection_x, rel
):
    mp = profile_cls(**kwargs)

    deflections = mp.deflections_yx_2d_from(grid=ag.Grid2DIrregular([point]))

    assert deflections[0, 0] == pytest.approx(deflection_y, rel)
    assert deflections[0, 1] == pytest.approx(deflection_x, rel)


@pytest.mark.parametrize(
    "func",
    ["deflections_yx_2d_from", "convergence_2d_from", "potential_2d_from"],
    ids=["deflections", "convergence", "potential"],
)
def test__elliptical_vs_spherical(func):
    elliptical = ag.mp.IsothermalCore(
        centre=(1.1, 1.1),
        ell_comps=(0.0, 0.0),
        einstein_radius=3.0,
        core_radius=1.0,
    )
    spherical = ag.mp.IsothermalCoreSph(
        centre=(1.1, 1.1), einstein_radius=3.0, core_radius=1.0
    )

    assert getattr(elliptical, func)(grid=grid).array == pytest.approx(
        getattr(spherical, func)(grid=grid).array, 1e-4
    )


def test__convergence_2d_from__isothermal_core_sph_convergence_func():
    mp = ag.mp.IsothermalCoreSph(centre=(1, 1), einstein_radius=1.0, core_radius=0.1)

    convergence = mp.convergence_func(grid_radius=1.0)

    assert convergence == pytest.approx(0.49752, 1e-4)


# The axis ratio changes only einstein_rescaled: for axis_ratio = 1.0 the factor is 1/2 and for
# axis_ratio = 0.5 it is 1/(1.5), so the elliptical values are the circular ones times 1.0 / 0.75.
# fmt: off
# profile_cls, kwargs, point, expected, rel
@pytest.mark.parametrize(
    "profile_cls, kwargs, point, expected, rel",
    [
        (ag.mp.IsothermalCoreSph, dict(centre=(0.0, 0.0), einstein_radius=1.0, core_radius=0.2), [1.0, 0.0], 0.49029, 1e-3),
        (ag.mp.IsothermalCoreSph, dict(centre=(0.0, 0.0), einstein_radius=2.0, core_radius=0.2), [1.0, 0.0], 2.0 * 0.49029, 1e-3),
        (ag.mp.IsothermalCoreSph, dict(centre=(0.0, 0.0), einstein_radius=1.0, core_radius=0.2), [0.0, 1.0], 0.49029, 1e-3),
        (ag.mp.IsothermalCore, dict(centre=(0.0, 0.0), ell_comps=(0.0, 0.333333), einstein_radius=1.0, core_radius=0.2), [0.0, 1.0], 0.49029 * 1.33333, 1e-3),
        (ag.mp.IsothermalCore, dict(centre=(0.0, 0.0), ell_comps=(0.0, 0.0), einstein_radius=2.0, core_radius=0.2), [0.0, 1.0], 2.0 * 0.49029, 1e-3),
        (ag.mp.IsothermalCore, dict(centre=(0.0, 0.0), ell_comps=(0.0, 0.333333), einstein_radius=1.0, core_radius=0.2), [0.0, 1.0], (1.0 / 0.75) * 0.49029, 1e-3),
    ],
    ids=["isothermal_core_sph_core_radius_02", "isothermal_core_sph_einstein_radius_2", "isothermal_core_sph_y_axis", "isothermal_core_ell_config_1", "isothermal_core_ell_config_2", "isothermal_core_ell_config_3"],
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
        (ag.mp.IsothermalCoreSph, dict(centre=(-0.7, 0.5), einstein_radius=1.3, core_radius=0.2), [0.1875, 0.1625], 0.72231, 1e-3),
        (ag.mp.IsothermalCoreSph, dict(centre=(0.2, -0.2), einstein_radius=0.5, core_radius=0.5), [0.1875, 0.1625], 0.03103, 1e-3),
        (ag.mp.IsothermalCore, dict(centre=(-0.7, 0.5), ell_comps=(0.152828, -0.088235), einstein_radius=1.3, core_radius=0.2), [0.1625, 0.1625], 0.74354, 1e-3),
        (ag.mp.IsothermalCore, dict(centre=(0.2, -0.2), ell_comps=(-0.216506, -0.125), einstein_radius=0.5, core_radius=0.5), [0.1625, 0.1625], 0.04024, 1e-3),
    ],
    ids=["isothermal_core_sph_config_1", "isothermal_core_sph_config_2", "isothermal_core_ell_config_1", "isothermal_core_ell_config_2"],
)
# fmt: on
def test__potential_2d_from(profile_cls, kwargs, point, expected, rel):
    mp = profile_cls(**kwargs)

    potential = mp.potential_2d_from(grid=ag.Grid2DIrregular([point]))

    assert potential == pytest.approx(expected, rel)
