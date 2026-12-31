import copy
import numpy as np
import pytest

import autoarray as aa
import autogalaxy as ag
from autonerves.dictable import from_json, output_to_json


def test__model_image__no_psf_blurring__correct_slim_values(masked_imaging_7x7_no_blur):
    g0 = ag.Galaxy(
        redshift=0.5,
        bulge=ag.m.MockLightProfile(image_2d_value=1.0, image_2d_first_value=2.0),
    )

    fit = ag.FitImaging(dataset=masked_imaging_7x7_no_blur, galaxies=[g0])

    assert fit.model_data.slim == pytest.approx(
        np.array([2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]), 1.0e-4
    )


def test__model_image__no_psf_blurring__correct_log_likelihood(
    masked_imaging_7x7_no_blur,
):
    g0 = ag.Galaxy(
        redshift=0.5,
        bulge=ag.m.MockLightProfile(image_2d_value=1.0, image_2d_first_value=2.0),
    )

    fit = ag.FitImaging(dataset=masked_imaging_7x7_no_blur, galaxies=[g0])

    assert fit.log_likelihood == pytest.approx(-14.63377, 1.0e-4)


def test__model_image__with_psf_blurring__correct_slim_values(masked_imaging_7x7):
    g0 = ag.Galaxy(
        redshift=0.5,
        bulge=ag.m.MockLightProfile(image_2d_value=1.0, image_2d_first_value=2.0),
    )

    fit = ag.FitImaging(dataset=masked_imaging_7x7, galaxies=[g0])

    assert fit.model_data.slim == pytest.approx(
        np.array([1.33, 1.16, 1.0, 1.16, 1.0, 1.0, 1.0, 1.0, 1.0]), 1.0e-1
    )


def test__model_image__with_psf_blurring__correct_log_likelihood(masked_imaging_7x7):
    g0 = ag.Galaxy(
        redshift=0.5,
        bulge=ag.m.MockLightProfile(image_2d_value=1.0, image_2d_first_value=2.0),
    )

    fit = ag.FitImaging(dataset=masked_imaging_7x7, galaxies=[g0])

    assert fit.log_likelihood == pytest.approx(-14.52960, 1.0e-4)


@pytest.mark.parametrize(
    "galaxies_factory, expected_fom, expect_inversion",
    [
        ("two_sersic_galaxies", -71.46911964, False),
        ("basis_of_sersics", -71.46911964, False),
        ("pixelization_only", -13.7037782882, True),
        ("light_plus_pixelization", -20.0248681208, True),
        ("two_linear_light_profiles", -14.544339716, True),
        ("basis_of_linear_light_profiles", -14.544339716, True),
        ("basis_with_regularization", -16.6285661797, True),
        ("two_operated_light_profiles", -289.6050404, False),
        ("two_linear_operated_light_profiles", -14.7635041, True),
        ("linear_light_plus_pixelization", -13.6814715575, True),
    ],
)
def test__fit_figure_of_merit__various_galaxy_configs__correct_value_and_inversion_flag(
    masked_imaging_7x7, galaxies_factory, expected_fom, expect_inversion
):
    pixelization = ag.Pixelization(
        mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
        regularization=ag.reg.Constant(coefficient=1.0),
    )
    galaxy_pix = ag.Galaxy(redshift=0.5, pixelization=pixelization)

    g0_linear_light = ag.Galaxy(
        redshift=0.5, bulge=ag.lp_linear.Sersic(sersic_index=1.0, centre=(0.05, 0.05))
    )

    factories = {
        "two_sersic_galaxies": [
            ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=1.0, centre=(0.05, 0.05))),
            ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=1.0, centre=(0.05, 0.05))),
        ],
        "basis_of_sersics": [
            ag.Galaxy(
                redshift=0.5,
                bulge=ag.lp_basis.Basis(
                    profile_list=[
                        ag.lp.Sersic(intensity=1.0, centre=(0.05, 0.05)),
                        ag.lp.Sersic(intensity=1.0, centre=(0.05, 0.05)),
                    ]
                ),
            )
        ],
        "pixelization_only": [ag.Galaxy(redshift=0.5), galaxy_pix],
        "light_plus_pixelization": [
            ag.Galaxy(
                redshift=0.5, bulge=ag.lp.Sersic(intensity=1.0, centre=(0.05, 0.05))
            ),
            galaxy_pix,
        ],
        "two_linear_light_profiles": [
            g0_linear_light,
            ag.Galaxy(
                redshift=0.5,
                bulge=ag.lp_linear.Sersic(sersic_index=4.0, centre=(0.05, 0.05)),
            ),
        ],
        "basis_of_linear_light_profiles": [
            ag.Galaxy(
                redshift=0.5,
                bulge=ag.lp_basis.Basis(
                    profile_list=[
                        ag.lp_linear.Sersic(sersic_index=1.0, centre=(0.05, 0.05)),
                        ag.lp_linear.Sersic(sersic_index=4.0, centre=(0.05, 0.05)),
                    ]
                ),
            )
        ],
        "basis_with_regularization": [
            ag.Galaxy(
                redshift=0.5,
                bulge=ag.lp_basis.Basis(
                    profile_list=[
                        ag.lp_linear.Sersic(sersic_index=1.0, centre=(0.05, 0.05)),
                        ag.lp_linear.Sersic(sersic_index=4.0, centre=(0.05, 0.05)),
                    ],
                    regularization=ag.reg.Constant(coefficient=1.0),
                ),
            )
        ],
        "two_operated_light_profiles": [
            ag.Galaxy(
                redshift=0.5,
                bulge=ag.lp_operated.Sersic(intensity=1.0, centre=(0.05, 0.05)),
            ),
            ag.Galaxy(
                redshift=0.5,
                bulge=ag.lp_operated.Sersic(intensity=1.0, centre=(0.05, 0.05)),
            ),
        ],
        "two_linear_operated_light_profiles": [
            ag.Galaxy(
                redshift=0.5,
                bulge=ag.lp_linear_operated.Sersic(
                    sersic_index=1.0, centre=(0.05, 0.05)
                ),
            ),
            ag.Galaxy(
                redshift=0.5,
                bulge=ag.lp_linear_operated.Sersic(
                    sersic_index=4.0, centre=(0.05, 0.05)
                ),
            ),
        ],
        "linear_light_plus_pixelization": [g0_linear_light, galaxy_pix],
    }

    fit = ag.FitImaging(
        dataset=masked_imaging_7x7, galaxies=factories[galaxies_factory]
    )

    assert fit.perform_inversion is expect_inversion
    assert fit.figure_of_merit == pytest.approx(expected_fom, 1.0e-4)


def test__fit_figure_of_merit__covariance_noise_map__no_inversion__correct_value(
    masked_imaging_covariance_7x7,
):
    g0 = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=1.0, centre=(0.05, 0.05)))
    g1 = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=1.0, centre=(0.05, 0.05)))

    fit = ag.FitImaging(dataset=masked_imaging_covariance_7x7, galaxies=[g0, g1])

    assert fit.perform_inversion is False
    assert fit.figure_of_merit == pytest.approx(-107.62350171, 1.0e-4)


def test__fit__model_dataset__sky__perform_inversion_true__correct_figure_of_merit(
    masked_imaging_7x7,
):
    g0 = ag.Galaxy(
        redshift=0.5,
        bulge=ag.lp_linear.Sersic(sersic_index=1.0),
    )

    fit = ag.FitImaging(
        dataset=masked_imaging_7x7,
        galaxies=[g0],
        dataset_model=ag.DatasetModel(background_sky_level=5.0),
    )

    assert fit.perform_inversion is True
    assert fit.figure_of_merit == pytest.approx(-21.6970706693, 1.0e-4)


def test__fit__model_dataset__grid_offset__standard_grid__correct_figure_of_merit(
    masked_imaging_7x7,
):
    g0 = ag.Galaxy(
        redshift=0.5, bulge=ag.lp.Sersic(centre=(-1.05, -2.05), intensity=1.0)
    )
    g1 = ag.Galaxy(
        redshift=0.5, bulge=ag.lp.Sersic(centre=(-1.05, -2.05), intensity=1.0)
    )

    fit = ag.FitImaging(
        dataset=masked_imaging_7x7,
        galaxies=[g0, g1],
        dataset_model=ag.DatasetModel(grid_offset=(1.0, 2.0)),
    )

    assert fit.figure_of_merit == pytest.approx(-71.4691196459, 1.0e-4)


def test__fit__model_dataset__grid_offset__sub_2_grid__correct_figure_of_merit(
    masked_imaging_7x7_sub_2,
):
    g0 = ag.Galaxy(
        redshift=0.5, bulge=ag.lp.Sersic(centre=(-1.05, -2.05), intensity=1.0)
    )
    g1 = ag.Galaxy(
        redshift=0.5, bulge=ag.lp.Sersic(centre=(-1.05, -2.05), intensity=1.0)
    )

    fit = ag.FitImaging(
        dataset=masked_imaging_7x7_sub_2,
        galaxies=[g0, g1],
        dataset_model=ag.DatasetModel(grid_offset=(1.0, 2.0)),
    )

    assert fit.figure_of_merit == pytest.approx(-14.93272811, 1.0e-4)


def test__fit__model_dataset__grid_offset__with_pixelization__correct_figure_of_merit(
    masked_imaging_7x7,
):
    pixelization = ag.Pixelization(
        mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
        regularization=ag.reg.Constant(coefficient=1.0),
    )

    galaxy_pix = ag.Galaxy(redshift=0.5, pixelization=pixelization)

    fit = ag.FitImaging(
        dataset=masked_imaging_7x7,
        galaxies=[ag.Galaxy(redshift=0.5), galaxy_pix],
        dataset_model=ag.DatasetModel(grid_offset=(1.0, 2.0)),
    )

    assert fit.figure_of_merit == pytest.approx(-13.7037782882, 1.0e-4)


def test__galaxy_image_dict__normal_light_profiles__individual_galaxies_match(
    masked_imaging_7x7,
):
    g0 = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=1.0))
    g1 = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=2.0))
    g2 = ag.Galaxy(
        redshift=0.5,
        light_profile_0=ag.lp.Sersic(intensity=1.0),
        light_profile_1=ag.lp.Sersic(intensity=2.0),
    )
    g3 = ag.Galaxy(redshift=0.5)

    fit = ag.FitImaging(dataset=masked_imaging_7x7, galaxies=[g0, g1, g2, g3])

    g0_image_2d = g0.image_2d_from(grid=masked_imaging_7x7.grids.lp)
    g1_image_2d = g1.image_2d_from(grid=masked_imaging_7x7.grids.lp)

    assert fit.galaxy_image_dict[g0] == pytest.approx(g0_image_2d.array, 1.0e-4)
    assert fit.galaxy_image_dict[g1] == pytest.approx(g1_image_2d.array, 1.0e-4)
    assert fit.galaxy_image_dict[g2] == pytest.approx(
        g0_image_2d.array + g1_image_2d.array, 1.0e-4
    )
    assert (fit.galaxy_image_dict[g3].slim == np.zeros(9)).all()


def test__galaxy_image_dict__linear_and_pixelization__correct_pixel_values(
    masked_imaging_7x7,
):
    g0 = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=1.0, centre=(0.05, 0.05)))
    g1_linear = ag.Galaxy(redshift=0.5, bulge=ag.lp_linear.Sersic(centre=(0.05, 0.05)))
    g3 = ag.Galaxy(redshift=0.5)

    pixelization = ag.Pixelization(
        mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
        regularization=ag.reg.Constant(coefficient=1.0),
    )

    galaxy_pix_0 = ag.Galaxy(redshift=0.5, pixelization=pixelization)
    galaxy_pix_1 = ag.Galaxy(redshift=0.5, pixelization=pixelization)

    masked_imaging_7x7.data[0] = 3.0

    fit = ag.FitImaging(
        dataset=masked_imaging_7x7,
        galaxies=[g0, g1_linear, g3, galaxy_pix_0, galaxy_pix_1],
    )

    assert (fit.galaxy_image_dict[g3] == np.zeros(9)).all()
    assert fit.galaxy_image_dict[g0][4] == pytest.approx(23.944378406, 1.0e-4)
    assert fit.galaxy_image_dict[g1_linear][4] == pytest.approx(-28.1424200, 1.0e-4)
    assert fit.galaxy_image_dict[galaxy_pix_0][4] == pytest.approx(1.107972830, 1.0e-4)
    assert fit.galaxy_image_dict[galaxy_pix_1][4] == pytest.approx(1.1079728213, 1.0e-4)


def test__galaxy_image_dict__linear_and_pixelization__sum_matches_inversion_mapped_data(
    masked_imaging_7x7,
):
    g0 = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=1.0, centre=(0.05, 0.05)))
    g1_linear = ag.Galaxy(redshift=0.5, bulge=ag.lp_linear.Sersic(centre=(0.05, 0.05)))
    g3 = ag.Galaxy(redshift=0.5)

    pixelization = ag.Pixelization(
        mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
        regularization=ag.reg.Constant(coefficient=1.0),
    )

    galaxy_pix_0 = ag.Galaxy(redshift=0.5, pixelization=pixelization)
    galaxy_pix_1 = ag.Galaxy(redshift=0.5, pixelization=pixelization)

    masked_imaging_7x7.data[0] = 3.0

    fit = ag.FitImaging(
        dataset=masked_imaging_7x7,
        galaxies=[g0, g1_linear, g3, galaxy_pix_0, galaxy_pix_1],
    )

    mapped_reconstructed_data = (
        fit.galaxy_image_dict[g1_linear]
        + fit.galaxy_image_dict[galaxy_pix_0]
        + fit.galaxy_image_dict[galaxy_pix_1]
    )

    assert mapped_reconstructed_data == pytest.approx(
        fit.inversion.mapped_reconstructed_data.array, 1.0e-4
    )


def test__galaxy_model_image_dict__normal_light_profiles__match_blurred_images(
    masked_imaging_7x7,
):
    g0 = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=1.0))
    g1 = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=2.0))
    g2 = ag.Galaxy(
        redshift=0.5,
        light_profile_0=ag.lp.Sersic(intensity=1.0),
        light_profile_1=ag.lp.Sersic(intensity=2.0),
    )
    g3 = ag.Galaxy(redshift=0.5)

    fit = ag.FitImaging(dataset=masked_imaging_7x7, galaxies=[g0, g1, g2, g3])

    g0_blurred_image_2d = g0.blurred_image_2d_from(
        grid=masked_imaging_7x7.grids.lp,
        blurring_grid=masked_imaging_7x7.grids.blurring,
        psf=masked_imaging_7x7.psf,
    )

    g1_blurred_image_2d = g1.blurred_image_2d_from(
        grid=masked_imaging_7x7.grids.lp,
        blurring_grid=masked_imaging_7x7.grids.blurring,
        psf=masked_imaging_7x7.psf,
    )

    assert fit.galaxy_model_image_dict[g0] == pytest.approx(
        g0_blurred_image_2d.array, 1.0e-4
    )
    assert fit.galaxy_model_image_dict[g1] == pytest.approx(
        g1_blurred_image_2d.array, 1.0e-4
    )
    assert fit.galaxy_model_image_dict[g2] == pytest.approx(
        g0_blurred_image_2d.array + g1_blurred_image_2d.array, 1.0e-4
    )
    assert (fit.galaxy_model_image_dict[g3].slim == np.zeros(9)).all()


def test__galaxy_model_image_dict__normal_light_profiles__model_data_is_sum_of_galaxy_images(
    masked_imaging_7x7,
):
    g0 = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=1.0))
    g1 = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=2.0))
    g2 = ag.Galaxy(
        redshift=0.5,
        light_profile_0=ag.lp.Sersic(intensity=1.0),
        light_profile_1=ag.lp.Sersic(intensity=2.0),
    )
    g3 = ag.Galaxy(redshift=0.5)

    fit = ag.FitImaging(dataset=masked_imaging_7x7, galaxies=[g0, g1, g2, g3])

    assert fit.model_data == pytest.approx(
        fit.galaxy_model_image_dict[g0].array
        + fit.galaxy_model_image_dict[g1].array
        + fit.galaxy_model_image_dict[g2].array,
        1.0e-4,
    )


def test__galaxy_model_image_dict__linear_light_profile_only__correct_pixel_value(
    masked_imaging_7x7,
):
    g0_linear = ag.Galaxy(redshift=0.5, bulge=ag.lp_linear.Sersic(centre=(0.05, 0.05)))
    g3 = ag.Galaxy(redshift=0.5)

    fit = ag.FitImaging(dataset=masked_imaging_7x7, galaxies=[g0_linear, g3])

    assert fit.galaxy_model_image_dict[g0_linear][4] == pytest.approx(
        1.5355385003, 1.0e-4
    )
    assert (fit.galaxy_model_image_dict[g3] == np.zeros(9)).all()


def test__galaxy_model_image_dict__linear_light_profile_only__model_data_matches_galaxy_image(
    masked_imaging_7x7,
):
    g0_linear = ag.Galaxy(redshift=0.5, bulge=ag.lp_linear.Sersic(centre=(0.05, 0.05)))
    g3 = ag.Galaxy(redshift=0.5)

    fit = ag.FitImaging(dataset=masked_imaging_7x7, galaxies=[g0_linear, g3])

    assert fit.model_data.native.array == pytest.approx(
        fit.galaxy_model_image_dict[g0_linear].native.array, 1.0e-4
    )


def test__galaxy_model_image_dict__pixelization_only__correct_pixel_value(
    masked_imaging_7x7,
):
    pixelization = ag.Pixelization(
        mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
        regularization=ag.reg.Constant(coefficient=1.0),
    )

    g0 = ag.Galaxy(redshift=0.5)
    g1 = ag.Galaxy(redshift=0.5, pixelization=pixelization)

    fit = ag.FitImaging(dataset=masked_imaging_7x7, galaxies=[g0, g1])

    assert (fit.galaxy_model_image_dict[g0] == np.zeros(9)).all()
    assert fit.galaxy_model_image_dict[g1][4] == pytest.approx(1.25795063, 1.0e-4)


def test__galaxy_model_image_dict__pixelization_only__matches_inversion_reconstructed_operated_data(
    masked_imaging_7x7,
):
    pixelization = ag.Pixelization(
        mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
        regularization=ag.reg.Constant(coefficient=1.0),
    )

    g0 = ag.Galaxy(redshift=0.5)
    g1 = ag.Galaxy(redshift=0.5, pixelization=pixelization)

    fit = ag.FitImaging(dataset=masked_imaging_7x7, galaxies=[g0, g1])

    assert fit.galaxy_model_image_dict[g1].native.array == pytest.approx(
        fit.inversion.mapped_reconstructed_operated_data.native.array, 1.0e-4
    )


def test__galaxy_model_image_dict__pixelization_only__model_data_matches_galaxy_image(
    masked_imaging_7x7,
):
    pixelization = ag.Pixelization(
        mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
        regularization=ag.reg.Constant(coefficient=1.0),
    )

    g0 = ag.Galaxy(redshift=0.5)
    g1 = ag.Galaxy(redshift=0.5, pixelization=pixelization)

    fit = ag.FitImaging(dataset=masked_imaging_7x7, galaxies=[g0, g1])

    assert fit.model_data.native.array == pytest.approx(
        fit.galaxy_model_image_dict[g1].native.array, 1.0e-4
    )


def test__galaxy_model_image_dict__linear_and_pixelization__correct_pixel_values(
    masked_imaging_7x7,
):
    g0 = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=1.0, centre=(0.05, 0.05)))
    g1_linear = ag.Galaxy(redshift=0.5, bulge=ag.lp_linear.Sersic(centre=(0.05, 0.05)))
    g3 = ag.Galaxy(redshift=0.5)

    pixelization = ag.Pixelization(
        mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
        regularization=ag.reg.Constant(coefficient=1.0),
    )

    galaxy_pix_0 = ag.Galaxy(redshift=0.5, pixelization=pixelization)
    galaxy_pix_1 = ag.Galaxy(redshift=0.5, pixelization=pixelization)

    masked_imaging_7x7.data[0] = 3.0

    fit = ag.FitImaging(
        dataset=masked_imaging_7x7,
        galaxies=[g0, g1_linear, g3, galaxy_pix_0, galaxy_pix_1],
    )

    assert (fit.galaxy_model_image_dict[g3] == np.zeros(9)).all()
    assert fit.galaxy_model_image_dict[g0][4] == pytest.approx(8.2172158101, 1.0e-4)
    assert fit.galaxy_model_image_dict[g1_linear][4] == pytest.approx(
        -9.658085312, 1.0e-4
    )
    assert fit.galaxy_model_image_dict[galaxy_pix_0][4] == pytest.approx(
        1.10780906, 1.0e-4
    )
    assert fit.galaxy_model_image_dict[galaxy_pix_1][4] == pytest.approx(
        1.10780906, 1.0e-4
    )


def test__galaxy_model_image_dict__linear_and_pixelization__sum_matches_inversion_operated_data(
    masked_imaging_7x7,
):
    g0 = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=1.0, centre=(0.05, 0.05)))
    g1_linear = ag.Galaxy(redshift=0.5, bulge=ag.lp_linear.Sersic(centre=(0.05, 0.05)))
    g3 = ag.Galaxy(redshift=0.5)

    pixelization = ag.Pixelization(
        mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
        regularization=ag.reg.Constant(coefficient=1.0),
    )

    galaxy_pix_0 = ag.Galaxy(redshift=0.5, pixelization=pixelization)
    galaxy_pix_1 = ag.Galaxy(redshift=0.5, pixelization=pixelization)

    masked_imaging_7x7.data[0] = 3.0

    fit = ag.FitImaging(
        dataset=masked_imaging_7x7,
        galaxies=[g0, g1_linear, g3, galaxy_pix_0, galaxy_pix_1],
    )

    mapped_reconstructed_operated_data = (
        fit.galaxy_model_image_dict[g1_linear]
        + fit.galaxy_model_image_dict[galaxy_pix_0]
        + fit.galaxy_model_image_dict[galaxy_pix_1]
    )

    assert mapped_reconstructed_operated_data == pytest.approx(
        fit.inversion.mapped_reconstructed_operated_data.array, 1.0e-4
    )


def test__galaxy_model_image_dict__linear_and_pixelization__model_data_is_light_plus_inversion(
    masked_imaging_7x7,
):
    g0 = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=1.0, centre=(0.05, 0.05)))
    g1_linear = ag.Galaxy(redshift=0.5, bulge=ag.lp_linear.Sersic(centre=(0.05, 0.05)))
    g3 = ag.Galaxy(redshift=0.5)

    pixelization = ag.Pixelization(
        mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
        regularization=ag.reg.Constant(coefficient=1.0),
    )

    galaxy_pix_0 = ag.Galaxy(redshift=0.5, pixelization=pixelization)
    galaxy_pix_1 = ag.Galaxy(redshift=0.5, pixelization=pixelization)

    masked_imaging_7x7.data[0] = 3.0

    fit = ag.FitImaging(
        dataset=masked_imaging_7x7,
        galaxies=[g0, g1_linear, g3, galaxy_pix_0, galaxy_pix_1],
    )

    assert fit.model_data == pytest.approx(
        fit.galaxy_model_image_dict[g0].array
        + fit.inversion.mapped_reconstructed_operated_data.array,
        1.0e-4,
    )


def test__model_images_of_galaxies_list__matches_galaxy_model_image_dict(
    masked_imaging_7x7,
):
    galaxy_light = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=1.0))
    galaxy_linear = ag.Galaxy(redshift=0.5, bulge=ag.lp_linear.Sersic())

    pixelization = ag.Pixelization(
        mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
        regularization=ag.reg.Constant(coefficient=1.0),
    )

    galaxy_pix = ag.Galaxy(redshift=0.5, pixelization=pixelization)

    fit = ag.FitImaging(
        dataset=masked_imaging_7x7, galaxies=[galaxy_light, galaxy_linear, galaxy_pix]
    )

    assert fit.model_images_of_galaxies_list[0] == pytest.approx(
        fit.galaxy_model_image_dict[galaxy_light].array, 1.0e-4
    )
    assert fit.model_images_of_galaxies_list[1].array == pytest.approx(
        fit.galaxy_model_image_dict[galaxy_linear].array, 1.0e-4
    )
    assert fit.model_images_of_galaxies_list[2] == pytest.approx(
        fit.galaxy_model_image_dict[galaxy_pix].array, 1.0e-4
    )


def test__subtracted_images_of_galaxies_dict__three_galaxies__correct_first_pixel_values(
    masked_imaging_7x7_no_blur,
):
    g0 = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=1.0))
    g1 = ag.Galaxy(redshift=0.5)
    g2 = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=3.0))

    fit = ag.FitImaging(dataset=masked_imaging_7x7_no_blur, galaxies=[g0, g1, g2])

    assert fit.subtracted_images_of_galaxies_dict[g0].slim[0] == pytest.approx(
        0.520383, 1.0e-4
    )
    assert fit.subtracted_images_of_galaxies_dict[g1].slim[0] == pytest.approx(
        0.360511, 1.0e-4
    )
    assert fit.subtracted_images_of_galaxies_dict[g2].slim[0] == pytest.approx(
        0.840127, 1.0e-4
    )


def test__subtracted_signal_to_noise_maps_of_galaxies_dict__matches_direct_calculation(
    masked_imaging_7x7,
):
    g0 = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=1.0))
    g1 = ag.Galaxy(redshift=0.5, bulge=ag.lp_linear.Sersic(centre=(0.5, 0.5)))
    g2 = ag.Galaxy(redshift=0.5)

    fit = ag.FitImaging(
        dataset=masked_imaging_7x7,
        galaxies=[g0, g1, g2],
        dataset_model=ag.DatasetModel(background_sky_level=0.2),
    )

    data = masked_imaging_7x7.data.array - 0.2
    noise_map = masked_imaging_7x7.noise_map.array

    image_0 = g0.blurred_image_2d_from(
        grid=masked_imaging_7x7.grids.lp,
        psf=masked_imaging_7x7.psf,
        blurring_grid=masked_imaging_7x7.grids.blurring,
    ).array
    image_1 = fit.inversion.mapped_reconstructed_operated_data.array

    snr_map_dict = fit.subtracted_signal_to_noise_maps_of_galaxies_dict

    assert list(snr_map_dict) == [g0, g1, g2]
    assert snr_map_dict[g0].array == pytest.approx((data - image_1) / noise_map, 1.0e-8)
    assert snr_map_dict[g1].array == pytest.approx((data - image_0) / noise_map, 1.0e-8)
    assert snr_map_dict[g2].array == pytest.approx(
        (data - image_0 - image_1) / noise_map, 1.0e-8
    )


def test__subtracted_images_of_galaxies_list__three_galaxies__correct_first_pixel_values(
    masked_imaging_7x7_no_blur,
):
    g0 = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=1.0))
    g1 = ag.Galaxy(redshift=0.5)
    g2 = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=3.0))

    fit = ag.FitImaging(dataset=masked_imaging_7x7_no_blur, galaxies=[g0, g1, g2])

    assert fit.subtracted_images_of_galaxies_list[0].slim[0] == pytest.approx(
        0.520383, 1.0e-4
    )
    assert fit.subtracted_images_of_galaxies_list[1].slim[0] == pytest.approx(
        0.360511, 1.0e-4
    )
    assert fit.subtracted_images_of_galaxies_list[2].slim[0] == pytest.approx(
        0.840127, 1.0e-4
    )


def test__unmasked_blurred_image__matches_galaxies_unmasked_blurred_image(
    masked_imaging_7x7,
):
    g0 = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=1.0))
    g1 = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=1.0))

    galaxies = ag.Galaxies(galaxies=[g0, g1])

    fit = ag.FitImaging(dataset=masked_imaging_7x7, galaxies=[g0, g1])

    unmasked_blurred_image = galaxies.unmasked_blurred_image_2d_from(
        grid=masked_imaging_7x7.grids.lp, psf=masked_imaging_7x7.psf
    )

    assert (fit.unmasked_blurred_image == unmasked_blurred_image).all()


def test__unmasked_blurred_image_of_galaxies_list__matches_galaxies_per_galaxy_computation(
    masked_imaging_7x7,
):
    g0 = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=1.0))
    g1 = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=1.0))

    galaxies = ag.Galaxies(galaxies=[g0, g1])

    fit = ag.FitImaging(dataset=masked_imaging_7x7, galaxies=[g0, g1])

    unmasked_blurred_image_of_galaxies_list = (
        galaxies.unmasked_blurred_image_2d_list_from(
            grid=masked_imaging_7x7.grids.lp, psf=masked_imaging_7x7.psf
        )
    )

    assert (
        fit.unmasked_blurred_image_of_galaxies_list[0]
        == unmasked_blurred_image_of_galaxies_list[0]
    ).all()
    assert (
        fit.unmasked_blurred_image_of_galaxies_list[1]
        == unmasked_blurred_image_of_galaxies_list[1]
    ).all()


def test__linear_light_profile_intensity_dict__two_separate_galaxies__correct_intensities(
    masked_imaging_7x7,
):
    linear_light_0 = ag.lp_linear.Sersic(sersic_index=1.0, centre=(0.05, 0.05))
    linear_light_1 = ag.lp_linear.Sersic(sersic_index=4.0, centre=(0.05, 0.05))

    g0_linear_light = ag.Galaxy(redshift=0.5, bulge=linear_light_0)
    g1_linear_light = ag.Galaxy(redshift=0.5, bulge=linear_light_1)

    fit = ag.FitImaging(
        dataset=masked_imaging_7x7, galaxies=[g0_linear_light, g1_linear_light]
    )

    assert fit.linear_light_profile_intensity_dict[linear_light_0] == pytest.approx(
        8.88030654536974, 1.0e-4
    )
    assert fit.linear_light_profile_intensity_dict[linear_light_1] == pytest.approx(
        -1.665197975, 1.0e-4
    )


def test__linear_light_profile_intensity_dict__basis_galaxy__correct_intensities(
    masked_imaging_7x7,
):
    linear_light_0 = ag.lp_linear.Sersic(sersic_index=1.0, centre=(0.05, 0.05))
    linear_light_1 = ag.lp_linear.Sersic(sersic_index=4.0, centre=(0.05, 0.05))

    basis = ag.lp_basis.Basis(profile_list=[linear_light_0, linear_light_1])

    g_basis = ag.Galaxy(redshift=0.5, bulge=basis)

    fit = ag.FitImaging(dataset=masked_imaging_7x7, galaxies=[g_basis])

    assert fit.linear_light_profile_intensity_dict[linear_light_0] == pytest.approx(
        8.8803065453, 1.0e-4
    )
    assert fit.linear_light_profile_intensity_dict[linear_light_1] == pytest.approx(
        -1.66519797593, 1.0e-4
    )


def test__linear_light_profile_intensity_dict__mixed_galaxy_and_basis__correct_intensities(
    masked_imaging_7x7,
):
    # The intensities expected are those of high-precision arithmetic.
    linear_light_0 = ag.lp_linear.Sersic(sersic_index=1.0, centre=(0.05, 0.05))
    linear_light_2 = ag.lp_linear.Sersic(sersic_index=2.0, centre=(0.05, 0.05))
    linear_light_3 = ag.lp_linear.Sersic(sersic_index=3.0, centre=(0.05, 0.05))

    g0_linear_light = ag.Galaxy(redshift=0.5, bulge=linear_light_0)

    basis = ag.lp_basis.Basis(profile_list=[linear_light_2, linear_light_3])

    g_basis = ag.Galaxy(redshift=0.5, bulge=basis)

    fit = ag.FitImaging(dataset=masked_imaging_7x7, galaxies=[g0_linear_light, g_basis])

    assert fit.linear_light_profile_intensity_dict[linear_light_0] == pytest.approx(
        -37.8845606734, 2.0e-4
    )
    assert fit.linear_light_profile_intensity_dict[linear_light_2] == pytest.approx(
        81.8781547565, 2.0e-4
    )
    assert fit.linear_light_profile_intensity_dict[linear_light_3] == pytest.approx(
        -41.4559250282, 2.0e-4
    )


def test__basis_of_linear_and_linear_operated_profiles__fit_does_not_depend_on_their_order(
    masked_imaging_7x7,
):
    """
    Only the profile which is not operated is convolved with the PSF, whichever of the two is the first of the basis.
    The data is the image of the two profiles, so each fit recovers their intensities.
    """
    truth = ag.Galaxy(
        redshift=0.5,
        bulge=ag.lp.Gaussian(centre=(0.05, 0.05), intensity=2.0, sigma=1.0),
        point=ag.lp_operated.Gaussian(centre=(0.05, 0.05), intensity=3.0, sigma=0.5),
    )
    image = truth.blurred_image_2d_from(
        grid=masked_imaging_7x7.grids.lp,
        blurring_grid=masked_imaging_7x7.grids.blurring,
        psf=masked_imaging_7x7.psf,
    )
    dataset = copy.copy(masked_imaging_7x7)
    dataset.data = image

    linear = ag.lp_linear.Gaussian(centre=(0.05, 0.05), sigma=1.0)
    linear_operated = ag.lp_linear_operated.Gaussian(centre=(0.05, 0.05), sigma=0.5)

    fit_list = [
        ag.FitImaging(
            dataset=dataset,
            galaxies=[
                ag.Galaxy(
                    redshift=0.5, bulge=ag.lp_basis.Basis(profile_list=profile_list)
                )
            ],
        )
        for profile_list in ([linear, linear_operated], [linear_operated, linear])
    ]

    for fit in fit_list:
        assert fit.linear_light_profile_intensity_dict[linear] == pytest.approx(
            2.0, 1.0e-4
        )
        assert fit.linear_light_profile_intensity_dict[
            linear_operated
        ] == pytest.approx(3.0, 1.0e-4)
        assert fit.model_data.array == pytest.approx(image.array, 1.0e-4)

    assert fit_list[0].figure_of_merit == pytest.approx(
        fit_list[1].figure_of_merit, 1.0e-8
    )


@pytest.mark.parametrize("name", ["Gaussian", "Moffat", "Sersic"])
@pytest.mark.parametrize("in_basis", [True, False])
@pytest.mark.parametrize("with_ordinary_light", [True, False])
def test__galaxies_linear_light_profiles_to_light_profiles__linear_operated_profiles__solved_galaxies_give_the_same_fit(
    name, in_basis, with_ordinary_light, masked_imaging_7x7, tmp_path
):
    """
    The solved galaxies are fitted and visualized in place of the linear ones, so they must give the same model image.
    That needs the solved profile to be an operated one, which is not convolved with the PSF. The same holds after the
    galaxies are written to and loaded from a .json file.
    """
    profile_list = [getattr(ag.lp_linear_operated, name)(centre=(0.05, 0.05))]

    if with_ordinary_light:
        profile_list.append(ag.lp_linear.Gaussian(centre=(0.05, 0.05), sigma=2.0))

    if in_basis:
        light = {"bulge": ag.lp_basis.Basis(profile_list=profile_list)}
    else:
        light = {f"light_{i}": profile for i, profile in enumerate(profile_list)}

    fit = ag.FitImaging(
        dataset=masked_imaging_7x7, galaxies=[ag.Galaxy(redshift=0.5, **light)]
    )
    galaxies = fit.galaxies_linear_light_profiles_to_light_profiles

    output_to_json(obj=galaxies, file_path=tmp_path / "galaxies.json")

    for solved in (galaxies, from_json(file_path=tmp_path / "galaxies.json")):
        fit_solved = ag.FitImaging(dataset=masked_imaging_7x7, galaxies=solved)

        assert not fit_solved.perform_inversion
        assert fit_solved.model_data.array == pytest.approx(
            fit.model_data.array, 1.0e-6
        )
        assert fit_solved.chi_squared == pytest.approx(fit.chi_squared, 1.0e-6)


def test__galaxies_linear_light_profiles_to_light_profiles__separate_galaxies__intensities_replaced(
    masked_imaging_7x7,
):
    g0 = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=1.0, centre=(0.05, 0.05)))

    g0_linear = ag.Galaxy(
        redshift=0.5, bulge=ag.lp_linear.Sersic(sersic_index=1.0, centre=(0.05, 0.05))
    )
    g1_linear = ag.Galaxy(
        redshift=1.0, bulge=ag.lp_linear.Sersic(sersic_index=4.0, centre=(0.05, 0.05))
    )

    fit = ag.FitImaging(dataset=masked_imaging_7x7, galaxies=[g0, g0_linear, g1_linear])

    assert fit.galaxies[0].bulge.intensity == pytest.approx(1.0, 1.0e-4)

    galaxies = fit.galaxies_linear_light_profiles_to_light_profiles

    assert galaxies[0].bulge.intensity == pytest.approx(1.0, 1.0e-4)
    assert galaxies[1].bulge.intensity == pytest.approx(8.8803030953, 1.0e-4)
    assert galaxies[2].bulge.intensity == pytest.approx(-2.665197940, 1.0e-4)


def test__galaxies_linear_light_profiles_to_light_profiles__basis_with_mixed_profiles__intensities_replaced(
    masked_imaging_7x7,
):
    # The intensities expected are those of high-precision arithmetic.
    g0 = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=1.0, centre=(0.05, 0.05)))

    basis = ag.lp_basis.Basis(
        profile_list=[
            ag.lp_linear.Sersic(sersic_index=1.0, centre=(0.05, 0.05)),
            ag.lp.Sersic(intensity=0.1, sersic_index=2.0, centre=(0.05, 0.05)),
            ag.lp_linear.Sersic(sersic_index=3.0, centre=(0.05, 0.05)),
        ]
    )

    g0_linear = ag.Galaxy(redshift=0.5, bulge=basis)
    g1_linear = ag.Galaxy(
        redshift=1.0, bulge=ag.lp_linear.Sersic(sersic_index=4.0, centre=(0.05, 0.05))
    )

    fit = ag.FitImaging(dataset=masked_imaging_7x7, galaxies=[g0, g0_linear, g1_linear])

    assert fit.galaxies[0].bulge.intensity == pytest.approx(1.0, 1.0e-4)
    assert fit.galaxies[1].bulge.profile_list[0].intensity == pytest.approx(1.0, 1.0e-4)
    assert fit.galaxies[1].bulge.profile_list[1].intensity == pytest.approx(0.1, 1.0e-4)
    assert fit.galaxies[1].bulge.profile_list[2].intensity == pytest.approx(1.0, 1.0e-4)
    assert fit.galaxies[2].bulge.intensity == pytest.approx(1.0, 1.0e-4)

    galaxies = fit.galaxies_linear_light_profiles_to_light_profiles

    assert galaxies[0].bulge.intensity == pytest.approx(1.0, 1.0e-4)
    assert galaxies[1].bulge.profile_list[0].intensity == pytest.approx(
        -24.5884308768, 2.0e-4
    )
    assert galaxies[1].bulge.profile_list[1].intensity == pytest.approx(0.1, 1.0e-4)
    assert galaxies[1].bulge.profile_list[2].intensity == pytest.approx(
        90.5339036656, 2.0e-4
    )
    assert galaxies[2].bulge.intensity == pytest.approx(-64.5599769029, 2.0e-4)



def test__galaxy_image_dicts__add_ordinary_and_linear_light(masked_imaging_7x7):
    galaxy = ag.Galaxy(
        redshift=0.5,
        bulge=ag.lp.Sersic(intensity=0.1),
        disk=ag.lp_linear.Gaussian(sigma=1.0),
    )
    fit = ag.FitImaging(dataset=masked_imaging_7x7, galaxies=[galaxy])
    ordinary = galaxy.bulge.image_2d_from(grid=fit.grids.lp)
    linear = fit.inversion.mapped_reconstructed_data
    assert np.any(ordinary.array)
    assert np.any(linear.array)

    np.testing.assert_allclose(
        fit.galaxy_image_dict[galaxy].array, ordinary.array + linear.array
    )
    np.testing.assert_allclose(
        fit.galaxy_model_image_dict[galaxy].array, fit.model_data.array
    )


# The lazy sparse operator (`dataset.sparse_operator_for`) reached through `fit.sparse_operator`.

LAZY_ON = aa.Settings(lazy_sparse_operator="auto")
LAZY_OFF = aa.Settings(lazy_sparse_operator="off")


@pytest.fixture(name="no_ambient_setup")
def make_no_ambient_setup(monkeypatch):
    # An ambient `PYAUTO_SETUP=auto` turns the lazy policy on; these tests set it explicitly.
    monkeypatch.delenv("PYAUTO_SETUP", raising=False)


def _pixelization_galaxies():
    pixelization = ag.Pixelization(
        mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
        regularization=ag.reg.Constant(coefficient=1.0),
    )

    return [
        ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=0.1)),
        ag.Galaxy(redshift=0.5, pixelization=pixelization),
    ]


def test__sparse_operator__lazy_policy_on__matches_dense_built_once_and_reused(
    masked_imaging_7x7, no_ambient_setup
):
    pytest.importorskip("numba")

    galaxies = _pixelization_galaxies()

    fit_dense = ag.FitImaging(
        dataset=masked_imaging_7x7, galaxies=galaxies, settings=LAZY_OFF
    )

    assert fit_dense.sparse_operator is None
    assert isinstance(fit_dense.inversion, aa.InversionImagingMapping)
    assert masked_imaging_7x7._lazy_sparse_operator is None

    fit = ag.FitImaging(
        dataset=masked_imaging_7x7, galaxies=galaxies, settings=LAZY_ON
    )

    operator = fit.sparse_operator

    assert operator is not None
    assert masked_imaging_7x7.sparse_operator is None
    assert masked_imaging_7x7._lazy_sparse_operator is operator
    assert fit.inversion.dataset.sparse_operator is operator
    assert not isinstance(fit.inversion, aa.InversionImagingMapping)

    assert fit.figure_of_merit == pytest.approx(fit_dense.figure_of_merit, rel=1.0e-6)

    # A second fit reuses the operator cached on the dataset rather than building another.
    fit_again = ag.FitImaging(
        dataset=masked_imaging_7x7, galaxies=galaxies, settings=LAZY_ON
    )

    assert fit_again.sparse_operator is operator
    assert fit_again.figure_of_merit == pytest.approx(fit.figure_of_merit, rel=1.0e-12)


def test__sparse_operator__lazy_policy_on__cached_per_fit(
    masked_imaging_7x7, no_ambient_setup, monkeypatch
):
    calls = []

    original = aa.Imaging.sparse_operator_for

    def counting(self, *args, **kwargs):
        calls.append(kwargs)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(aa.Imaging, "sparse_operator_for", counting)

    fit = ag.FitImaging(
        dataset=masked_imaging_7x7, galaxies=_pixelization_galaxies(), settings=LAZY_ON
    )

    fit.sparse_operator
    fit.sparse_operator

    assert len(calls) == 1
    assert calls[0]["needs_operator"] is True
    assert calls[0]["settings"] is LAZY_ON


def test__sparse_operator__lazy_policy_on__mge_only_builds_nothing(
    masked_imaging_7x7, no_ambient_setup, monkeypatch
):
    built = []
    monkeypatch.setattr(
        aa.Imaging, "apply_sparse_operator_cpu", lambda self: built.append(1)
    )

    galaxies = [
        ag.Galaxy(
            redshift=0.5,
            bulge=ag.lp_basis.Basis(
                profile_list=[
                    ag.lp_linear.Gaussian(sigma=0.5),
                    ag.lp_linear.Gaussian(sigma=1.5),
                ]
            ),
        )
    ]

    fit = ag.FitImaging(dataset=masked_imaging_7x7, galaxies=galaxies, settings=LAZY_ON)

    assert fit.sparse_operator is None
    fit.figure_of_merit

    assert built == []
    assert masked_imaging_7x7._lazy_sparse_operator is None


def test__sparse_operator__lazy_policy_on__jax_xp_builds_nothing(
    masked_imaging_7x7, no_ambient_setup, monkeypatch
):
    pytest.importorskip("jax")

    built = []
    monkeypatch.setattr(
        aa.Imaging, "apply_sparse_operator_cpu", lambda self: built.append(1)
    )

    import jax.numpy as jnp

    fit = ag.FitImaging(
        dataset=masked_imaging_7x7,
        galaxies=_pixelization_galaxies(),
        settings=LAZY_ON,
        xp=jnp,
    )

    assert fit.sparse_operator is None
    assert built == []


def test__sparse_operator__linear_light_only__attached_operator_unchanged(
    masked_imaging_7x7, no_ambient_setup
):
    pytest.importorskip("numba")

    dataset = masked_imaging_7x7.apply_sparse_operator_cpu()

    galaxies = [
        ag.Galaxy(
            redshift=0.5,
            bulge=ag.lp_linear.Sersic(),
            disk=ag.lp_linear.Exponential(),
        )
    ]

    for settings in (None, LAZY_ON):
        fit = ag.FitImaging(dataset=dataset, galaxies=galaxies, settings=settings)

        # No mappers, yet the attached operator is still passed to the inversion, as before.
        assert fit.total_mappers == 0
        assert fit.sparse_operator is dataset.sparse_operator
        assert fit.inversion.dataset.sparse_operator is dataset.sparse_operator

        fit_dense = ag.FitImaging(
            dataset=masked_imaging_7x7, galaxies=galaxies, settings=settings
        )

        assert fit.figure_of_merit == pytest.approx(
            fit_dense.figure_of_merit, rel=1.0e-6
        )


def test__sparse_operator__lazy_policy_default_auto__numpy_pixelized_fit_builds_lazily(
    masked_imaging_7x7, no_ambient_setup
):
    pytest.importorskip("numba")

    masked_imaging_7x7._lazy_sparse_operator = None

    fit = ag.FitImaging(dataset=masked_imaging_7x7, galaxies=_pixelization_galaxies())

    assert aa.Settings().lazy_sparse_operator == "auto"
    assert fit.sparse_operator is not None
    assert masked_imaging_7x7.sparse_operator is None
    assert masked_imaging_7x7._lazy_sparse_operator is fit.sparse_operator

    fit_dense = ag.FitImaging(
        dataset=masked_imaging_7x7, galaxies=_pixelization_galaxies(), settings=LAZY_OFF
    )

    assert fit.figure_of_merit == pytest.approx(fit_dense.figure_of_merit, rel=1.0e-8)
