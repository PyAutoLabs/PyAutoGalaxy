import numpy as np
import os
from pathlib import Path
import pytest
import shutil

import autogalaxy as ag


def test__simulator__via_galaxies_from__shape_native_correct():
    psf = ag.Convolver.from_gaussian(shape_native=(7, 7), sigma=0.5, pixel_scales=0.05)

    grid = ag.Grid2D.uniform(shape_native=(20, 20), pixel_scales=0.05)

    galaxy_0 = ag.Galaxy(redshift=0.5, light=ag.lp.Sersic(intensity=1.0))
    galaxy_1 = ag.Galaxy(redshift=1.0, light=ag.lp.Sersic(intensity=0.3))

    simulator = ag.SimulatorImaging(
        psf=psf,
        exposure_time=10000.0,
        background_sky_level=100.0,
        add_poisson_noise_to_data=False,
        include_poisson_noise_in_noise_map=False,
    )

    dataset = simulator.via_galaxies_from(galaxies=[galaxy_0, galaxy_1], grid=grid)

    assert dataset.shape_native == (20, 20)


def test__simulator__via_galaxies_from__edge_pixel_differs_from_via_image(
):
    psf = ag.Convolver.from_gaussian(shape_native=(7, 7), sigma=0.5, pixel_scales=0.05)

    grid = ag.Grid2D.uniform(shape_native=(20, 20), pixel_scales=0.05)

    galaxy_0 = ag.Galaxy(redshift=0.5, light=ag.lp.Sersic(intensity=1.0))
    galaxy_1 = ag.Galaxy(redshift=1.0, light=ag.lp.Sersic(intensity=0.3))

    simulator = ag.SimulatorImaging(
        psf=psf,
        exposure_time=10000.0,
        background_sky_level=100.0,
        add_poisson_noise_to_data=False,
        include_poisson_noise_in_noise_map=False,
    )

    dataset = simulator.via_galaxies_from(galaxies=[galaxy_0, galaxy_1], grid=grid)

    galaxies = ag.Galaxies(galaxies=[galaxy_0, galaxy_1])

    imaging_via_image = simulator.via_image_from(
        image=galaxies.image_2d_from(grid=grid)
    )

    assert dataset.data.native[0, 0] != imaging_via_image.data.native[0, 0]


def test__simulator__via_galaxies_from__centre_pixel_matches_via_image():
    psf = ag.Convolver.from_gaussian(shape_native=(7, 7), sigma=0.5, pixel_scales=0.05)

    grid = ag.Grid2D.uniform(shape_native=(20, 20), pixel_scales=0.05)

    galaxy_0 = ag.Galaxy(redshift=0.5, light=ag.lp.Sersic(intensity=1.0))
    galaxy_1 = ag.Galaxy(redshift=1.0, light=ag.lp.Sersic(intensity=0.3))

    simulator = ag.SimulatorImaging(
        psf=psf,
        exposure_time=10000.0,
        background_sky_level=100.0,
        add_poisson_noise_to_data=False,
        include_poisson_noise_in_noise_map=False,
    )

    dataset = simulator.via_galaxies_from(galaxies=[galaxy_0, galaxy_1], grid=grid)

    galaxies = ag.Galaxies(galaxies=[galaxy_0, galaxy_1])

    imaging_via_image = simulator.via_image_from(
        image=galaxies.image_2d_from(grid=grid)
    )

    assert dataset.data.native[10, 10] == pytest.approx(
        imaging_via_image.data.native[10, 10], 1.0e-4
    )


def test__simulator__via_galaxies_from__psf_matches_via_image():
    psf = ag.Convolver.from_gaussian(shape_native=(7, 7), sigma=0.5, pixel_scales=0.05)

    grid = ag.Grid2D.uniform(shape_native=(20, 20), pixel_scales=0.05)

    galaxy_0 = ag.Galaxy(redshift=0.5, light=ag.lp.Sersic(intensity=1.0))
    galaxy_1 = ag.Galaxy(redshift=1.0, light=ag.lp.Sersic(intensity=0.3))

    simulator = ag.SimulatorImaging(
        psf=psf,
        exposure_time=10000.0,
        background_sky_level=100.0,
        add_poisson_noise_to_data=False,
        include_poisson_noise_in_noise_map=False,
    )

    dataset = simulator.via_galaxies_from(galaxies=[galaxy_0, galaxy_1], grid=grid)

    galaxies = ag.Galaxies(galaxies=[galaxy_0, galaxy_1])

    imaging_via_image = simulator.via_image_from(
        image=galaxies.image_2d_from(grid=grid)
    )

    assert dataset.psf.kernel == pytest.approx(imaging_via_image.psf.kernel, 1.0e-4)


def test__simulator__via_galaxies_from__noise_map_matches_via_image():
    psf = ag.Convolver.from_gaussian(shape_native=(7, 7), sigma=0.5, pixel_scales=0.05)

    grid = ag.Grid2D.uniform(shape_native=(20, 20), pixel_scales=0.05)

    galaxy_0 = ag.Galaxy(redshift=0.5, light=ag.lp.Sersic(intensity=1.0))
    galaxy_1 = ag.Galaxy(redshift=1.0, light=ag.lp.Sersic(intensity=0.3))

    simulator = ag.SimulatorImaging(
        psf=psf,
        exposure_time=10000.0,
        background_sky_level=100.0,
        add_poisson_noise_to_data=False,
        include_poisson_noise_in_noise_map=False,
    )

    dataset = simulator.via_galaxies_from(galaxies=[galaxy_0, galaxy_1], grid=grid)

    galaxies = ag.Galaxies(galaxies=[galaxy_0, galaxy_1])

    imaging_via_image = simulator.via_image_from(
        image=galaxies.image_2d_from(grid=grid)
    )

    assert dataset.noise_map == pytest.approx(imaging_via_image.noise_map, 1.0e-4)


def test__simulator__simulate_imaging_from_galaxy__shape_native_correct():
    galaxy_0 = ag.Galaxy(
        redshift=0.5,
        mass=ag.mp.Isothermal(
            centre=(0.0, 0.0), einstein_radius=1.6, ell_comps=(0.17647, 0.0)
        ),
    )

    galaxy_1 = ag.Galaxy(
        redshift=1.0,
        light=ag.lp.Sersic(
            centre=(0.1, 0.1),
            ell_comps=(0.096225, -0.055555),
            intensity=0.3,
            effective_radius=1.0,
            sersic_index=2.5,
        ),
    )

    grid = ag.Grid2D.uniform(shape_native=(11, 11), pixel_scales=0.2)

    kernel = ag.Array2D.no_mask(values=[[1.0]], pixel_scales=0.2)
    psf = ag.Convolver(kernel=kernel)

    simulator = ag.SimulatorImaging(
        psf=psf,
        exposure_time=10000.0,
        background_sky_level=100.0,
        add_poisson_noise_to_data=True,
        noise_seed=1,
    )

    dataset = simulator.via_galaxies_from(galaxies=[galaxy_0, galaxy_1], grid=grid)

    assert dataset.shape_native == (11, 11)


def test__simulator__simulate_imaging_from_galaxy__data_matches_via_image():
    galaxy_0 = ag.Galaxy(
        redshift=0.5,
        mass=ag.mp.Isothermal(
            centre=(0.0, 0.0), einstein_radius=1.6, ell_comps=(0.17647, 0.0)
        ),
    )

    galaxy_1 = ag.Galaxy(
        redshift=1.0,
        light=ag.lp.Sersic(
            centre=(0.1, 0.1),
            ell_comps=(0.096225, -0.055555),
            intensity=0.3,
            effective_radius=1.0,
            sersic_index=2.5,
        ),
    )

    grid = ag.Grid2D.uniform(shape_native=(11, 11), pixel_scales=0.2)

    kernel = ag.Array2D.no_mask(values=[[1.0]], pixel_scales=0.2)
    psf = ag.Convolver(kernel=kernel)

    simulator = ag.SimulatorImaging(
        psf=psf,
        exposure_time=10000.0,
        background_sky_level=100.0,
        add_poisson_noise_to_data=True,
        noise_seed=1,
    )

    dataset = simulator.via_galaxies_from(galaxies=[galaxy_0, galaxy_1], grid=grid)

    galaxies = ag.Galaxies(galaxies=[galaxy_0, galaxy_1])

    imaging_via_image = simulator.via_image_from(
        image=galaxies.image_2d_from(grid=grid)
    )

    assert dataset.data.array == pytest.approx(imaging_via_image.data.array, 1.0e-4)


def test__simulator__simulate_imaging_from_galaxy__psf_matches_via_image():
    galaxy_0 = ag.Galaxy(
        redshift=0.5,
        mass=ag.mp.Isothermal(
            centre=(0.0, 0.0), einstein_radius=1.6, ell_comps=(0.17647, 0.0)
        ),
    )

    galaxy_1 = ag.Galaxy(
        redshift=1.0,
        light=ag.lp.Sersic(
            centre=(0.1, 0.1),
            ell_comps=(0.096225, -0.055555),
            intensity=0.3,
            effective_radius=1.0,
            sersic_index=2.5,
        ),
    )

    grid = ag.Grid2D.uniform(shape_native=(11, 11), pixel_scales=0.2)

    kernel = ag.Array2D.no_mask(values=[[1.0]], pixel_scales=0.2)
    psf = ag.Convolver(kernel=kernel)

    simulator = ag.SimulatorImaging(
        psf=psf,
        exposure_time=10000.0,
        background_sky_level=100.0,
        add_poisson_noise_to_data=True,
        noise_seed=1,
    )

    dataset = simulator.via_galaxies_from(galaxies=[galaxy_0, galaxy_1], grid=grid)

    galaxies = ag.Galaxies(galaxies=[galaxy_0, galaxy_1])

    imaging_via_image = simulator.via_image_from(
        image=galaxies.image_2d_from(grid=grid)
    )

    assert (dataset.psf.kernel == imaging_via_image.psf.kernel).all()


def test__simulator__simulate_imaging_from_galaxy__noise_map_matches_via_image():
    galaxy_0 = ag.Galaxy(
        redshift=0.5,
        mass=ag.mp.Isothermal(
            centre=(0.0, 0.0), einstein_radius=1.6, ell_comps=(0.17647, 0.0)
        ),
    )

    galaxy_1 = ag.Galaxy(
        redshift=1.0,
        light=ag.lp.Sersic(
            centre=(0.1, 0.1),
            ell_comps=(0.096225, -0.055555),
            intensity=0.3,
            effective_radius=1.0,
            sersic_index=2.5,
        ),
    )

    grid = ag.Grid2D.uniform(shape_native=(11, 11), pixel_scales=0.2)

    kernel = ag.Array2D.no_mask(values=[[1.0]], pixel_scales=0.2)
    psf = ag.Convolver(kernel=kernel)

    simulator = ag.SimulatorImaging(
        psf=psf,
        exposure_time=10000.0,
        background_sky_level=100.0,
        add_poisson_noise_to_data=True,
        noise_seed=1,
    )

    dataset = simulator.via_galaxies_from(galaxies=[galaxy_0, galaxy_1], grid=grid)

    galaxies = ag.Galaxies(galaxies=[galaxy_0, galaxy_1])

    imaging_via_image = simulator.via_image_from(
        image=galaxies.image_2d_from(grid=grid)
    )

    assert dataset.noise_map == pytest.approx(imaging_via_image.noise_map, 1.0e-4)


@pytest.mark.parametrize("use_real_space_convolution", [True, False])
@pytest.mark.parametrize("convolve_over_sample_size", [1, 2])
@pytest.mark.parametrize("in_basis", [False, True])
def test__via_galaxies_from__operated_light_is_not_convolved(
    in_basis, convolve_over_sample_size, use_real_space_convolution
):
    grid = ag.Grid2D.uniform(
        shape_native=(21, 21), pixel_scales=0.1, over_sample_size=2
    )
    psf = ag.Convolver.from_gaussian(
        convolve_over_sample_size=convolve_over_sample_size,
        shape_native=(7, 7),
        sigma=0.2,
        pixel_scales=0.1 / convolve_over_sample_size,
        normalize=True,
    )
    simulator = ag.SimulatorImaging(
        psf=psf,
        exposure_time=100.0,
        background_sky_level=0.5,
        use_real_space_convolution=use_real_space_convolution,
        add_poisson_noise_to_data=False,
        include_poisson_noise_in_noise_map=False,
        noise_if_add_noise_false=1.0,
    )

    bulge = ag.lp.Sersic(intensity=0.4, effective_radius=0.5)
    operated = ag.lp_operated.Gaussian(centre=(0.3, -0.2), intensity=1.0, sigma=0.2)

    normal = simulator.via_galaxies_from(
        galaxies=[ag.Galaxy(redshift=0.5, bulge=bulge)], grid=grid
    )
    dataset = simulator.via_galaxies_from(
        galaxies=[
            ag.Galaxy(redshift=0.5, bulge=bulge),
            ag.Galaxy(
                redshift=0.5,
                point=ag.lp_basis.Basis(profile_list=[operated])
                if in_basis
                else operated,
            ),
        ],
        grid=grid,
    )

    assert dataset.data.native.array == pytest.approx(
        normal.data.native.array + operated.image_2d_from(grid=grid).native.array,
        abs=1.0e-10,
    )


def test__via_galaxies_from__operated_light_is_in_the_poisson_noise():
    grid = ag.Grid2D.uniform(shape_native=(11, 11), pixel_scales=0.1)
    simulator = ag.SimulatorImaging(
        psf=ag.Convolver.from_gaussian(
            shape_native=(3, 3), sigma=0.1, pixel_scales=0.1, normalize=True
        ),
        exposure_time=100.0,
        background_sky_level=0.5,
        noise_seed=1,
    )
    operated = ag.lp_operated.Gaussian(intensity=5.0, sigma=0.2)

    dataset = simulator.via_galaxies_from(
        galaxies=[ag.Galaxy(redshift=0.5, point=operated)], grid=grid
    )

    # The noise of the pixel is that of its counts: the light, which is not convolved, and the sky.
    counts = (dataset.data.native[5, 5] + 0.5) * 100.0
    assert dataset.noise_map.native[5, 5] == pytest.approx(
        np.sqrt(counts) / 100.0, 1.0e-4
    )
    assert dataset.data.native[5, 5] == pytest.approx(5.0, abs=1.0)
