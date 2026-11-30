from __future__ import division, print_function
import math
import numpy as np
import pytest
import scipy.special

import autogalaxy as ag


def luminosity_from_radius_and_profile(radius, profile):
    x = profile.sersic_constant * (
        (radius / profile.effective_radius) ** (1.0 / profile.sersic_index)
    )

    return (
        profile.intensity
        * profile.effective_radius**2
        * 2
        * math.pi
        * profile.sersic_index
        * (
            (math.e**profile.sersic_constant)
            / (profile.sersic_constant ** (2 * profile.sersic_index))
        )
        * scipy.special.gamma(2 * profile.sersic_index)
        * scipy.special.gammainc(2 * profile.sersic_index, x)
    )


# radius, rel
@pytest.mark.parametrize(
    "radius, rel",
    [
        (0.5, 1e-3),
        (1.0, 0.02),
    ],
    ids=["radius_0p5", "radius_1p0"],
)
def test__luminosity_within_circle__matches_analytic_value(radius, rel):
    sersic = ag.lp.SersicSph(intensity=3.0, effective_radius=2.0, sersic_index=2.0)

    luminosity_analytic = luminosity_from_radius_and_profile(
        radius=radius, profile=sersic
    )
    luminosity_integral = sersic.luminosity_within_circle_from(radius=radius)

    assert luminosity_analytic == pytest.approx(luminosity_integral, rel)


# kwargs, over_sample_size, expected
@pytest.mark.parametrize(
    "kwargs, over_sample_size, expected",
    [
        (dict(intensity=1.0), 1, [0.15987224303572964]),
        (dict(intensity=1.0), 2, [0.17481917, 0.39116856]),
        (dict(centre=(3.0, 3.0), intensity=1.0), 1, [0.006719704400094508]),
        (dict(centre=(3.0, 3.0), intensity=1.0), 2, [0.00681791, 0.01332332]),
    ],
    ids=[
        "over_sample_size_1",
        "over_sample_size_2",
        "over_sample_size_1__offset_centre",
        "over_sample_size_2__offset_centre",
    ],
)
def test__image_2d_from__returns_expected_pixel_values(
    kwargs, over_sample_size, expected
):
    mask = ag.Mask2D(
        mask=[
            [True, True, True, True, True],
            [True, False, False, True, True],
            [True, True, True, True, True],
            [True, True, True, True, True],
            [True, True, True, True, True],
        ],
        pixel_scales=(1.0, 1.0),
    )

    lp = ag.lp.Sersic(**kwargs)
    grid = ag.Grid2D.from_mask(mask=mask, over_sample_size=over_sample_size)
    image = lp.image_2d_from(grid=grid)

    for index, value in enumerate(expected):
        assert image[index] == pytest.approx(value, 1.0e-6)


@pytest.mark.parametrize(
    "profile_cls", [ag.lp.Sersic, ag.lp.SersicSph], ids=["sersic", "sersic_sph"]
)
def test__image_2d_from__peak_is_at_profile_centre(profile_cls):
    grid = ag.Grid2D.uniform(shape_native=(7, 7), pixel_scales=1.0)

    lp = profile_cls(centre=(2.0, 1.0), intensity=1.0)
    image = lp.image_2d_from(grid=grid)
    max_indexes = np.unravel_index(image.native.argmax(), image.shape_native)

    assert max_indexes == (1, 4)
