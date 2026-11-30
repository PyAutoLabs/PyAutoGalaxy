from __future__ import division, print_function
import pytest

import autogalaxy as ag

grid = ag.Grid2DIrregular([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [2.0, 4.0]])


# fmt: off
# kwargs, point, expected, rel
@pytest.mark.parametrize(
    "kwargs, point, expected, rel",
    [
        (dict(ell_comps=(0.0, 0.333333), intensity=3.0, effective_radius=2.0), [1.0, 0.0], 5.6697, 1e-3),
        (dict(ell_comps=(0.0, -0.333333), intensity=2.0, effective_radius=3.0), [0.0, 1.0], 7.4455, 1e-3),
        (dict(ell_comps=(0.0, -0.333333), intensity=4.0, effective_radius=3.0), [0.0, 1.0], 2.0 * 7.4455, 1e-3),
    ],
    ids=[
        "ell_comps_positive",
        "ell_comps_negative",
        "doubled_intensity_returns_double_the_value",
    ],
)
# fmt: on
def test__image_2d_from(kwargs, point, expected, rel):
    lp = ag.lp.DevVaucouleurs(**kwargs)

    image = lp.image_2d_from(grid=ag.Grid2DIrregular([point]))

    assert image == pytest.approx(expected, rel)


def test__image_2d_from__spherical_profile__matches_elliptical_with_zero_ellipticity():
    elliptical = ag.lp.DevVaucouleurs(
        ell_comps=(0.0, 0.0), intensity=3.0, effective_radius=2.0
    )

    spherical = ag.lp.DevVaucouleursSph(intensity=3.0, effective_radius=2.0)

    image_elliptical = elliptical.image_2d_from(grid=grid)
    image_spherical = spherical.image_2d_from(grid=grid)

    assert image_elliptical.array == pytest.approx(image_spherical.array, 1.0e-4)
