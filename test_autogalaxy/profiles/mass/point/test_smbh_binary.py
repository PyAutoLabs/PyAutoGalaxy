import numpy as np
import pytest

import autogalaxy as ag


# fmt: off
# kwargs, smbh_0_centre, smbh_1_centre
@pytest.mark.parametrize(
    "kwargs, smbh_0_centre, smbh_1_centre",
    [
        (dict(centre=(0.0, 0.0), separation=1.0, angle_binary=0.0001), (8.726646259967217e-07, 0.5), (-8.726646259967217e-07, -0.5)),
        (dict(centre=(0.0, 0.0), separation=1.0, angle_binary=90.0, mass=3.0, mass_ratio=2.0, redshift_object=0.169, redshift_source=0.451), (0.5, 0.0), (-0.5, 0.0)),
        (dict(centre=(0.0, 0.0), separation=1.0, angle_binary=180.0), (0.0, -0.5), (0.0, 0.5)),
        (dict(centre=(0.0, 0.0), separation=1.0, angle_binary=270.0), (-0.5, 0.0), (0.5, 0.0)),
        (dict(centre=(0.0, 0.0), separation=1.0, angle_binary=359.999), (-8.726646259517295e-06, 0.5), (8.726646259456063e-06, -0.5)),
        (dict(centre=(0.0, 0.0), separation=2.0, angle_binary=0.000), (0.0, 1.0), (0.0, -1.0)),
        (dict(centre=(3.0, 1.0), separation=1.0, angle_binary=0.0001), (3.0, 1.5), (3.0, 0.5)),
        (dict(centre=(-3.0, -1.0), separation=1.0, angle_binary=0.0001), (-3.0, -0.5), (-3.0, -1.5)),
    ],
    ids=[
        "angle_0001", "angle_90", "angle_180", "angle_270", "angle_360",
        "separation_2", "centre_shift_positive", "centre_shift_negative",
    ],
)
# fmt: on
def test__x2_smbhs__centres(kwargs, smbh_0_centre, smbh_1_centre):
    mp = ag.mp.SMBHBinary(**kwargs)

    assert mp.smbh_0.centre == pytest.approx(smbh_0_centre, 1e-2)
    assert mp.smbh_1.centre == pytest.approx(smbh_1_centre, 1e-2)


# mass_ratio, smbh_0_mass, smbh_1_mass
@pytest.mark.parametrize(
    "mass_ratio, smbh_0_mass, smbh_1_mass",
    [
        (2.0, 2.0, 1.0),
        (0.5, 1.0, 2.0),
    ],
    ids=["ratio_2", "ratio_05"],
)
def test__x2_smbhs__masses_corrected_based_on_mass_and_ratio(
    mass_ratio, smbh_0_mass, smbh_1_mass
):
    mp = ag.mp.SMBHBinary(
        mass=3.0,
        mass_ratio=mass_ratio,
    )

    assert mp.smbh_0.mass == pytest.approx(smbh_0_mass, 1e-2)
    assert mp.smbh_1.mass == pytest.approx(smbh_1_mass, 1e-2)


@pytest.mark.parametrize(
    "method",
    [
        "convergence_2d_from",
        "potential_2d_from",
    ],
    ids=["convergence", "potential"],
)
def test__sum_of_smbhs(method):
    mp = ag.mp.SMBHBinary(
        centre=(0.0, 0.0),
        separation=2.0,
        angle_binary=0.000,
    )

    smbh_0 = ag.mp.SMBH(centre=mp.smbh_0.centre, mass=mp.smbh_0.mass)
    smbh_1 = ag.mp.SMBH(centre=mp.smbh_1.centre, mass=mp.smbh_1.mass)

    value = getattr(mp, method)(grid=ag.Grid2DIrregular([[1.0, 1.0]]))

    value_0 = getattr(smbh_0, method)(grid=ag.Grid2DIrregular([[1.0, 1.0]]))
    value_1 = getattr(smbh_1, method)(grid=ag.Grid2DIrregular([[1.0, 1.0]]))

    assert value == pytest.approx(value_0 + value_1, 1e-2)


def test__deflections_yx_2d_from():
    mp = ag.mp.SMBHBinary(
        centre=(0.0, 0.0),
        separation=2.0,
        angle_binary=0.000,
    )

    smbh_0 = ag.mp.SMBH(centre=mp.smbh_0.centre, mass=mp.smbh_0.mass)
    smbh_1 = ag.mp.SMBH(centre=mp.smbh_1.centre, mass=mp.smbh_1.mass)

    deflections = mp.deflections_yx_2d_from(grid=ag.Grid2DIrregular([[1.0, 1.0]]))

    deflections_0 = smbh_0.deflections_yx_2d_from(grid=ag.Grid2DIrregular([[1.0, 1.0]]))
    deflections_1 = smbh_1.deflections_yx_2d_from(grid=ag.Grid2DIrregular([[1.0, 1.0]]))

    assert deflections[0, 0] == pytest.approx(
        deflections_0.array[0, 0] + deflections_1.array[0, 0], 1e-2
    )
