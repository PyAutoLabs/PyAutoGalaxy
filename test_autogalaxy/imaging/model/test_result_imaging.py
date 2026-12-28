import numpy as np
import pytest

import autofit as af
import autoarray as aa
import autogalaxy as ag
from autoarray import Array2D

from autogalaxy.imaging.model.result import ResultImaging


def test__results_include_masked_dataset_and_mask(
    analysis_imaging_7x7, masked_imaging_7x7, samples_summary_with_result
):
    result = ResultImaging(
        samples_summary=samples_summary_with_result,
        analysis=analysis_imaging_7x7,
    )

    assert (result.mask == masked_imaging_7x7.mask).all()
    assert (result.dataset.data == masked_imaging_7x7.data).all()


def test___image_dict(analysis_imaging_7x7):
    galaxies = af.ModelInstance()
    galaxies.galaxy = ag.Galaxy(redshift=0.5)
    galaxies.source = ag.Galaxy(redshift=0.5)

    instance = af.ModelInstance()
    instance.galaxies = galaxies

    samples_summary = ag.m.MockSamplesSummary(max_log_likelihood_instance=instance)

    result = ResultImaging(
        samples_summary=samples_summary, analysis=analysis_imaging_7x7
    )

    image_dict = result.model_image_galaxy_dict

    assert isinstance(image_dict["('galaxies', 'galaxy')"], Array2D)
    assert isinstance(image_dict["('galaxies', 'source')"], Array2D)

    result.instance.galaxies.light = ag.Galaxy(redshift=0.5)

    image_dict = result.model_image_galaxy_dict
    assert (image_dict["('galaxies', 'galaxy')"].native == np.zeros((7, 7))).all()
    assert isinstance(image_dict["('galaxies', 'source')"], Array2D)


def test___linear_light_profiles_in_result(analysis_imaging_7x7):
    galaxies = af.ModelInstance()
    galaxies.galaxy = ag.Galaxy(
        redshift=0.5, bulge=ag.lp_linear.Sersic(centre=(0.05, 0.05))
    )

    instance = af.ModelInstance()
    instance.galaxies = galaxies

    samples_summary = ag.m.MockSamplesSummary(max_log_likelihood_instance=instance)

    result = ResultImaging(
        samples_summary=samples_summary, analysis=analysis_imaging_7x7
    )

    assert not isinstance(
        result.max_log_likelihood_galaxies[0].bulge,
        ag.lp_linear.LightProfileLinear,
    )
    assert result.max_log_likelihood_galaxies[0].bulge.intensity == pytest.approx(
        0.18686846, 1.0e-4
    )


def test__adapt_images_from_result__default_signal_to_noise_maps(analysis_imaging_7x7):
    galaxies = af.ModelInstance()
    galaxies.lens = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=0.1))
    galaxies.source = ag.Galaxy(
        redshift=0.5, bulge=ag.lp.Sersic(centre=(0.5, 0.5), intensity=0.3)
    )

    instance = af.ModelInstance()
    instance.galaxies = galaxies

    result = ResultImaging(
        samples_summary=ag.m.MockSamplesSummary(max_log_likelihood_instance=instance),
        analysis=analysis_imaging_7x7,
    )
    # A result without a folder computes its images instead of reading the cached ones.
    result.paths = None

    adapt_images = ag.AdaptImages.from_result(
        result=result, image_mesh={"source": ag.image_mesh.HilbertSNR(pixels=5)}
    )

    dataset = analysis_imaging_7x7.dataset

    for name, other in (("lens", galaxies.source), ("source", galaxies.lens)):
        other_image = other.blurred_image_2d_from(
            grid=dataset.grids.lp,
            psf=dataset.psf,
            blurring_grid=dataset.grids.blurring,
        )
        snr_map = np.clip(
            (dataset.data.array - other_image.array) / dataset.noise_map.array,
            0.0,
            None,
        )

        assert np.max(snr_map) > 0.0
        assert ag.galaxy_snr_maps_from(result=result)[
            f"('galaxies', '{name}')"
        ].array == pytest.approx(snr_map, 1.0e-8)
        assert adapt_images.galaxy_name_image_dict[
            f"('galaxies', '{name}')"
        ].array == pytest.approx(
            aa.image_mesh.soft_snr_map_from(snr_map), 1.0e-8
        )

    grid = adapt_images.galaxy_name_image_plane_mesh_grid_dict["('galaxies', 'source')"]

    assert np.asarray(grid).shape == (5, 2)
