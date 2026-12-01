import numpy as np
import pytest

import autogalaxy as ag

grid = ag.Grid2DIrregular([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [2.0, 4.0]])


@pytest.mark.parametrize(
    "profile_cls",
    [
        ag.mp.DevVaucouleurs,
        ag.mp.DevVaucouleursSph,
    ],
    ids=["dev_vaucouleurs", "dev_vaucouleurs_sph"],
)
def test__deflections_yx_2d_from__matches_cse(profile_cls):
    mp = profile_cls()

    deflections = mp.deflections_yx_2d_from(grid=ag.Grid2DIrregular([[1.0, 0.0]]))
    deflections_via_cse = mp.deflections_2d_via_cse_from(
        grid=ag.Grid2DIrregular([[1.0, 0.0]])
    )

    assert deflections == pytest.approx(deflections_via_cse.array, 1.0e-4)


# fmt: off
# kwargs, deflections_via_integral, rel
@pytest.mark.parametrize(
    "kwargs, deflections_via_integral, rel",
    [
        (dict(centre=(0.4, 0.2), ell_comps=(0.0180010, 0.0494575), intensity=2.0, effective_radius=0.8, mass_to_light_ratio=3.0), np.array([[-24.528, -3.37605]]), 1.0e-4),
        (dict(centre=(0.4, 0.2), ell_comps=(0.4180010, 0.694575), intensity=2.0, effective_radius=0.2, mass_to_light_ratio=3.0), np.array([[-3.1360329449, 0.1181013046]]), 1.0e-4),
    ],
    ids=["config_1", "config_2"],
)
# fmt: on
def test__deflections_2d_via_cse_from(kwargs, deflections_via_integral, rel):
    mp = ag.mp.DevVaucouleurs(**kwargs)

    deflections_via_cse = mp.deflections_2d_via_cse_from(
        grid=ag.Grid2DIrregular([[0.1625, 0.1625]])
    )

    assert deflections_via_integral == pytest.approx(deflections_via_cse.array, rel)


# fmt: off
# kwargs, point, expected, rel
@pytest.mark.parametrize(
    "kwargs, point, expected, rel",
    [
        (dict(ell_comps=(0.0, 0.333333), intensity=3.0, effective_radius=2.0, mass_to_light_ratio=1.0), [1.0, 0.0], 5.6697, 1e-3),
        (dict(ell_comps=(0.0, -0.333333), intensity=2.0, effective_radius=3.0, mass_to_light_ratio=1.0), [0.0, 1.0], 7.4455, 1e-3),
        (dict(ell_comps=(0.0, -0.333333), intensity=4.0, effective_radius=3.0, mass_to_light_ratio=1.0), [0.0, 1.0], 2.0 * 7.4455, 1e-3),
        (dict(ell_comps=(0.0, -0.333333), intensity=2.0, effective_radius=3.0, mass_to_light_ratio=2.0), [0.0, 1.0], 2.0 * 7.4455, 1e-3),
        (dict(centre=(0.0, 0.0), intensity=1.0, effective_radius=0.6, mass_to_light_ratio=1.0), [0.0, 1.0], 0.351797, 1e-3),
    ],
    ids=["dev_vaucouleurs_config_1", "dev_vaucouleurs_config_2", "dev_vaucouleurs_intensity_4", "dev_vaucouleurs_mass_to_light_2", "dev_vaucouleurs_small_effective_radius"],
)
# fmt: on
def test__convergence_2d_from(kwargs, point, expected, rel):
    mp = ag.mp.DevVaucouleurs(**kwargs)

    convergence = mp.convergence_2d_from(grid=ag.Grid2DIrregular([point]))

    assert convergence == pytest.approx(expected, rel)


def test__convergence_2d_from__elliptical_vs_spherical():
    elliptical = ag.mp.DevVaucouleurs(
        centre=(0.0, 0.0),
        ell_comps=(0.0, 0.0),
        intensity=1.0,
        effective_radius=1.0,
        mass_to_light_ratio=1.0,
    )

    spherical = ag.mp.DevVaucouleurs(
        centre=(0.0, 0.0),
        intensity=1.0,
        effective_radius=1.0,
        mass_to_light_ratio=1.0,
    )

    ell_convergence_2d = elliptical.convergence_2d_from(grid=grid)
    sph_convergence_2d = spherical.convergence_2d_from(grid=grid)

    assert ell_convergence_2d == pytest.approx(sph_convergence_2d, 1.0e-4)
