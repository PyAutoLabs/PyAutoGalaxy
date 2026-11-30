from __future__ import division, print_function
import numpy as np
import pytest

import autogalaxy as ag


# fmt: off
# profile_cls, kwargs, expected, rel
@pytest.mark.parametrize(
    "profile_cls, kwargs, expected, rel",
    [
        (ag.lp_linear.ShapeletCartesianSph, dict(centre=(0.0, 0.0)), np.array([0.1397, 0.0708009]), 1e-4),
        (ag.lp_linear.ShapeletCartesianSph, dict(centre=(0.2, 0.4)), np.array([0.23733, -0.07913]), 1e-4),
        (ag.lp_linear.ShapeletCartesian, dict(centre=(0.0, 0.0), ell_comps=(0.1, 0.2)), np.array([0.1066423886714124, 0.014346163370]), 1e-4),
        (ag.lp_linear.ShapeletCartesian, dict(centre=(0.0, 0.0), ell_comps=(0.2, 0.3)), np.array([0.0322749900, -0.075487038]), 1e-4),
    ],
    ids=[
        "spherical__centred_at_origin",
        "spherical__offset_centre",
        "elliptical__ell_comps_0p1_0p2",
        "elliptical__ell_comps_0p2_0p3",
    ],
)
# fmt: on
def test__image_2d_from(profile_cls, kwargs, expected, rel):
    shapelet = profile_cls(n_y=2, n_x=3, beta=1.0, **kwargs)

    image = shapelet.image_2d_from(grid=ag.Grid2DIrregular([[0.0, 1.0], [0.5, 0.25]]))

    assert image == pytest.approx(expected, rel)
