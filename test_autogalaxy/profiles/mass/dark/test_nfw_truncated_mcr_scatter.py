import numpy as np
import pytest

import autogalaxy as ag

grid = ag.Grid2DIrregular([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [2.0, 4.0]])


# scatter_sigma, expected_scale_radius
@pytest.mark.parametrize(
    "scatter_sigma, expected_scale_radius",
    [
        (1.0, 0.14978),
        (-1.0, 0.29886),
    ],
    ids=["scatter_positive", "scatter_negative"],
)
def test__scatter_is_nonzero(scatter_sigma, expected_scale_radius):
    mp = ag.mp.NFWTruncatedMCRScatterLudlowSph(
        centre=(1.0, 2.0),
        mass_at_200=1.0e9,
        scatter_sigma=scatter_sigma,
        redshift_object=0.6,
        redshift_source=2.5,
        cosmology=ag.cosmo.Planck15(),
    )

    assert mp.scale_radius == pytest.approx(expected_scale_radius, 1.0e-3)
    assert mp.truncation_radius == pytest.approx(4.897742, 1.0e-3)


@pytest.mark.parametrize("scatter_sigma", [-1.0, 0.0, 1.0])
def test__truncation_radius_is_twice_r200__tau_is_twice_concentration(scatter_sigma):
    from autogalaxy.profiles.mass.dark.mcr_util import ludlow16_cosmology

    mp = ag.mp.NFWTruncatedMCRScatterLudlowSph(
        mass_at_200=1.0e9,
        scatter_sigma=scatter_sigma,
        redshift_object=0.5,
        redshift_source=1.0,
        cosmology=ag.cosmo.Planck15(),
    )

    concentration = ludlow16_cosmology(
        mass_at_200=1.0e9,
        redshift_object=0.5,
        redshift_source=1.0,
        cosmology=ag.cosmo.Planck15(),
    )[0]
    concentration = 10.0 ** (np.log10(concentration) + scatter_sigma * 0.15)

    assert mp.tau == pytest.approx(2.0 * concentration, 1.0e-6)
