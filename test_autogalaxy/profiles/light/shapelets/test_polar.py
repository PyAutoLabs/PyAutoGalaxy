from __future__ import division, print_function
import numpy as np
import pytest

import autogalaxy as ag


# fmt: off
# profile_cls, kwargs, expected, tolerance
@pytest.mark.parametrize(
    "profile_cls, kwargs, expected, tolerance",
    [
        (ag.lp_linear.ShapeletPolarSph, dict(centre=(0.0, 0.0)), np.array([0.0, -0.33177]), dict(rel=1e-4)),
        (ag.lp_linear.ShapeletPolarSph, dict(centre=(0.2, 0.4)), np.array([-0.27715, -0.47333]), dict(rel=1e-4)),
        (ag.lp_linear.ShapeletPolar, dict(centre=(0.0, 0.0), ell_comps=(0.1, 0.2)), np.array([0.02577349206014249, -0.17434262753]), dict(abs=1e-4)),
        (ag.lp_linear.ShapeletPolar, dict(centre=(0.0, 0.0), ell_comps=(0.5, 0.7)), np.array([0.001538188813, 0.0]), dict(abs=1e-4)),
    ],
    ids=[
        "spherical__centred_at_origin",
        "spherical__offset_centre",
        "elliptical__ell_comps_0p1_0p2",
        "elliptical__ell_comps_0p5_0p7",
    ],
)
# fmt: on
def test__image_2d_from(profile_cls, kwargs, expected, tolerance):
    shapelet = profile_cls(n=2, m=0, beta=1.0, **kwargs)

    image = shapelet.image_2d_from(grid=ag.Grid2DIrregular([[0.0, 1.0], [0.5, 0.25]]))

    assert image == pytest.approx(expected, **tolerance)
