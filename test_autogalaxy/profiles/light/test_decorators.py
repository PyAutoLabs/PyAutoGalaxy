import numpy as np
import pytest
from typing import Optional

import autoarray as aa
import autogalaxy as ag

from autogalaxy.profiles.light.decorators import (
    check_operated_only,
)


class MockLightProfile(ag.LightProfile):
    @check_operated_only
    def image_2d_from(
        self, grid: aa.type.Grid2DLike, xp=np, operated_only: Optional[bool] = None
    ):
        return np.ones(shape=(3, 3))


class MockLightProfileOperated(ag.lp_operated.LightProfileOperated):
    @check_operated_only
    def image_2d_from(
        self, grid: aa.type.Grid2DLike, xp=np, operated_only: Optional[bool] = None
    ):
        return np.ones(shape=(3, 3))


# profile_cls, operated_only
@pytest.mark.parametrize(
    "profile_cls, operated_only",
    [
        (ag.lp.Gaussian, None),
        (ag.lp.Gaussian, False),
        (ag.lp_operated.Gaussian, None),
        (ag.lp_operated.Gaussian, True),
    ],
    ids=[
        "standard_profile__operated_only_none",
        "standard_profile__operated_only_false",
        "operated_profile__operated_only_none",
        "operated_profile__operated_only_true",
    ],
)
def test__image_2d_from__returns_image(profile_cls, operated_only):
    grid = ag.Grid2D.uniform(shape_native=(3, 3), pixel_scales=1.0)

    lp_standard = ag.lp.Gaussian()
    lp_image_2d = lp_standard.image_2d_from(grid=grid)

    lp = profile_cls()
    image_2d = lp.image_2d_from(grid=grid, operated_only=operated_only)

    assert image_2d == pytest.approx(lp_image_2d.array, 1.0e-4)


# profile_cls, operated_only
@pytest.mark.parametrize(
    "profile_cls, operated_only",
    [
        (ag.lp.Gaussian, True),
        (ag.lp_operated.Gaussian, False),
    ],
    ids=[
        "standard_profile__operated_only_true",
        "operated_profile__operated_only_false",
    ],
)
def test__image_2d_from__returns_zeros(profile_cls, operated_only):
    grid = ag.Grid2D.uniform(shape_native=(3, 3), pixel_scales=1.0)

    lp = profile_cls()

    image_2d = lp.image_2d_from(grid=grid, operated_only=operated_only)

    assert image_2d == pytest.approx(np.zeros(shape=(9,)), 1.0e-4)
