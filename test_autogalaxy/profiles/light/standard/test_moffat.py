from __future__ import division, print_function
import pytest

import autogalaxy as ag

grid = ag.Grid2DIrregular([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [2.0, 4.0]])


# fmt: off
# profile_cls, kwargs, point, expected, rel
@pytest.mark.parametrize(
    "profile_cls, kwargs, point, expected, rel",
    [
        (ag.lp.Moffat, dict(ell_comps=(0.0, 0.0), intensity=1.0, alpha=1.0, beta=1.0), [0.0, 1.0], 0.5, 1e-4),
        (ag.lp.Moffat, dict(ell_comps=(0.2, 0.2), intensity=1.0, alpha=1.8, beta=0.75), [0.0, 2.0], 0.7340746, 1e-4),
        (ag.lp.MoffatSph, dict(intensity=1.0, alpha=1.8, beta=0.75), [0.0, 2.0], 0.5471480213, 1e-4),
    ],
    ids=[
        "circular__alpha_1_beta_1",
        "elliptical__alpha_1p8_beta_0p75",
        "spherical__alpha_1p8_beta_0p75",
    ],
)
# fmt: on
def test__image_2d_from(profile_cls, kwargs, point, expected, rel):
    lp = profile_cls(centre=(0.0, 0.0), **kwargs)

    image = lp.image_2d_from(grid=ag.Grid2DIrregular([point]))

    assert image == pytest.approx(expected, rel)
