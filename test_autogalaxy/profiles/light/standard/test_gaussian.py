from __future__ import division, print_function
import pytest

import autogalaxy as ag

grid = ag.Grid2DIrregular([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [2.0, 4.0]])


# kwargs, point, expected, rel
@pytest.mark.parametrize(
    "kwargs, point, expected, rel",
    [
        (dict(intensity=1.0, sigma=1.0), [0.0, 1.0], 0.60653, 1e-2),
        (dict(intensity=2.0, sigma=1.0), [0.0, 1.0], 2.0 * 0.60653, 1e-2),
        (dict(intensity=1.0, sigma=2.0), [0.0, 1.0], 0.88249, 1e-2),
        (dict(intensity=1.0, sigma=2.0), [0.0, 3.0], 0.3246, 1e-2),
    ],
    ids=[
        "sigma_1",
        "intensity_2_scales_linearly",
        "sigma_2_grid_at_1",
        "sigma_2_grid_at_3",
    ],
)
def test__image_2d_from(kwargs, point, expected, rel):
    lp = ag.lp.Gaussian(centre=(0.0, 0.0), ell_comps=(0.0, 0.0), **kwargs)

    image = lp.image_2d_from(grid=ag.Grid2DIrregular([point]))

    assert image == pytest.approx(expected, rel)


def test__image_2d_from__spherical_profile__matches_elliptical_with_zero_ellipticity():
    elliptical = ag.lp.Gaussian(ell_comps=(0.0, 0.0), intensity=3.0, sigma=2.0)
    spherical = ag.lp.GaussianSph(intensity=3.0, sigma=2.0)

    image_elliptical = elliptical.image_2d_from(grid=grid)
    image_spherical = spherical.image_2d_from(grid=grid)

    assert image_elliptical.array == pytest.approx(image_spherical.array, 1.0e-4)
