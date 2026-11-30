from __future__ import division, print_function
import numpy as np
import pytest

import autogalaxy as ag


# fmt: off
# profile_cls, kwargs, expected, rel
@pytest.mark.parametrize(
    "profile_cls, kwargs, expected, rel",
    [
        (ag.lp_linear.ShapeletExponentialSph, dict(centre=(0.0, 0.0)), np.array([0.05784, 0.17962]), 1e-4),
        (ag.lp_linear.ShapeletExponentialSph, dict(centre=(0.2, 0.4)), np.array([0.16136, 0.22476]), 1e-4),
        (ag.lp_linear.ShapeletExponential, dict(centre=(0.0, 0.0), ell_comps=(0.1, 0.2)), np.array([0.05784, 0.17961]), 1e-4),
        (ag.lp_linear.ShapeletExponential, dict(centre=(0.0, 0.0), ell_comps=(0.5, 0.7)), np.array([0.05784, 0.17962]), 1e-4),
    ],
    ids=[
        "spherical__centred_at_origin",
        "spherical__offset_centre",
        "elliptical__ell_comps_0p1_0p2",
        "elliptical__ell_comps_0p5_0p7",
    ],
)
# fmt: on
def test__image_2d_from(profile_cls, kwargs, expected, rel):
    shapelet = profile_cls(n=2, m=0, beta=1.0, **kwargs)

    image = shapelet.image_2d_from(grid=ag.Grid2DIrregular([[0.0, 1.0], [0.5, 0.25]]))

    assert image == pytest.approx(expected, rel)
