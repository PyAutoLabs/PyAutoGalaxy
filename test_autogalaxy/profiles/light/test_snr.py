import pytest

import autogalaxy as ag


# use_psf, snr_lower, snr_upper
@pytest.mark.parametrize(
    "use_psf, snr_lower, snr_upper",
    [
        (False, 8.0, 12.5),
        (True, 8.5, 11.5),
    ],
    ids=["no_psf", "with_psf"],
)
def test__signal_to_noise_via_simulator__snr_within_expected_range(
    use_psf, snr_lower, snr_upper
):
    background_sky_level = 10.0
    exposure_time = 300.0

    grid = ag.Grid2D.uniform(shape_native=(21, 21), pixel_scales=1.0)

    sersic = ag.lp_snr.Sersic(signal_to_noise_ratio=10.0)

    psf = None
    if use_psf:
        psf = ag.Convolver.from_gaussian(
            shape_native=(3, 3), sigma=2.0, pixel_scales=0.2, normalize=True
        )

    simulator = ag.SimulatorImaging(
        psf=psf,
        exposure_time=exposure_time,
        background_sky_level=background_sky_level,
        noise_seed=5,
    )

    dataset = simulator.via_galaxies_from(
        grid=grid, galaxies=[ag.Galaxy(redshift=0.5, light=sersic)]
    )

    assert snr_lower < dataset.signal_to_noise_max < snr_upper
