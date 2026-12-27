import numpy as np
import pytest

import autoarray as aa
import autogalaxy as ag

# The dense mapping-matrix reference fits switch the lazy sparse operator (on by default) off.
LAZY_OFF = aa.Settings(lazy_sparse_operator="off")


def test__model_visibilities__real_component__correct_value(interferometer_7):
    g0 = ag.Galaxy(redshift=0.5, bulge=ag.m.MockLightProfile(image_2d=np.ones(9)))

    fit = ag.FitInterferometer(dataset=interferometer_7, galaxies=[g0])

    assert fit.model_data.slim[0].real == pytest.approx(1.48496, abs=1.0e-4)


def test__model_visibilities__imaginary_component__correct_value(interferometer_7):
    g0 = ag.Galaxy(redshift=0.5, bulge=ag.m.MockLightProfile(image_2d=np.ones(9)))

    fit = ag.FitInterferometer(dataset=interferometer_7, galaxies=[g0])

    assert fit.model_data.slim[0].imag == pytest.approx(0.0, abs=1.0e-4)


def test__model_visibilities__log_likelihood__correct_value(interferometer_7):
    g0 = ag.Galaxy(redshift=0.5, bulge=ag.m.MockLightProfile(image_2d=np.ones(9)))

    fit = ag.FitInterferometer(dataset=interferometer_7, galaxies=[g0])

    assert fit.log_likelihood == pytest.approx(-34.1685958, abs=1.0e-4)


@pytest.mark.parametrize(
    "galaxies_factory, expected_fom, expect_inversion",
    [
        ("two_sersic_galaxies", -1994.35383952, False),
        ("basis_of_sersics", -1994.3538395, False),
        ("pixelization_only", -62.5598646805, True),
        ("light_plus_pixelization", -186.9403968573, True),
        ("two_linear_light_profiles", -23.44419, True),
        ("basis_of_linear_light_profiles", -23.44419235, True),
    ],
)
def test__fit_figure_of_merit__various_galaxy_configs__correct_value_and_inversion_flag(
    interferometer_7, galaxies_factory, expected_fom, expect_inversion
):
    pixelization_01 = ag.Pixelization(
        mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
        regularization=ag.reg.Constant(coefficient=0.01),
    )
    pixelization_10 = ag.Pixelization(
        mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
        regularization=ag.reg.Constant(coefficient=1.0),
    )
    galaxy_pix_01 = ag.Galaxy(redshift=0.5, pixelization=pixelization_01)
    galaxy_pix_10 = ag.Galaxy(redshift=0.5, pixelization=pixelization_10)

    g0_linear_light = ag.Galaxy(
        redshift=0.5, bulge=ag.lp_linear.Sersic(sersic_index=1.0, centre=(0.05, 0.05))
    )
    g1_linear_light = ag.Galaxy(
        redshift=0.5, bulge=ag.lp_linear.Sersic(sersic_index=4.0, centre=(0.05, 0.05))
    )

    factories = {
        "two_sersic_galaxies": [
            ag.Galaxy(
                redshift=0.5, bulge=ag.lp.Sersic(intensity=1.0, centre=(0.05, 0.05))
            ),
            ag.Galaxy(
                redshift=0.5, bulge=ag.lp.Sersic(intensity=1.0, centre=(0.05, 0.05))
            ),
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
        "pixelization_only": [ag.Galaxy(redshift=0.5), galaxy_pix_01],
        "light_plus_pixelization": [
            ag.Galaxy(
                redshift=0.5, bulge=ag.lp.Sersic(intensity=1.0, centre=(0.05, 0.05))
            ),
            galaxy_pix_10,
        ],
        "two_linear_light_profiles": [g0_linear_light, g1_linear_light],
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
    }

    fit = ag.FitInterferometer(
        dataset=interferometer_7, galaxies=factories[galaxies_factory]
    )

    assert fit.perform_inversion is expect_inversion
    assert fit.figure_of_merit == pytest.approx(expected_fom, 1.0e-4)


def test__fit_figure_of_merit__linear_light_plus_pixelization__log_evidence_correct(
    interferometer_7,
):
    g0_linear_light = ag.Galaxy(
        redshift=0.5, bulge=ag.lp_linear.Sersic(sersic_index=1.0, centre=(0.05, 0.05))
    )

    pixelization = ag.Pixelization(
        mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
        regularization=ag.reg.Constant(coefficient=1.0),
    )

    galaxy_pix = ag.Galaxy(redshift=0.5, pixelization=pixelization)

    fit = ag.FitInterferometer(
        dataset=interferometer_7, galaxies=[g0_linear_light, galaxy_pix]
    )

    assert fit.log_evidence == pytest.approx(-28.192770772032386, 1e-4)
    assert fit.figure_of_merit == pytest.approx(-28.192770772032386, 1.0e-4)


def test__galaxy_image_dict__normal_light_profiles__individual_galaxies_match(
    interferometer_7,
):
    g0 = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=1.0, centre=(0.05, 0.05)))
    g1 = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=2.0, centre=(0.05, 0.05)))
    g2 = ag.Galaxy(
        redshift=0.5,
        light_profile_0=ag.lp.Sersic(intensity=1.0, centre=(0.05, 0.05)),
        light_profile_1=ag.lp.Sersic(intensity=2.0, centre=(0.05, 0.05)),
    )

    fit = ag.FitInterferometer(
        dataset=interferometer_7,
        galaxies=[g0, g1, g2],
    )

    g0_image = g0.image_2d_from(grid=interferometer_7.grids.lp)
    g1_image = g1.image_2d_from(grid=interferometer_7.grids.lp)

    assert fit.galaxy_image_dict[g0] == pytest.approx(g0_image.array, 1.0e-4)
    assert fit.galaxy_image_dict[g1] == pytest.approx(g1_image.array, 1.0e-4)
    assert fit.galaxy_image_dict[g2] == pytest.approx(
        g0_image.array + g1_image.array, 1.0e-4
    )


def test__galaxy_image_dict__linear_light_profile_only__correct_pixel_value(
    interferometer_7,
):
    g0_linear = ag.Galaxy(redshift=0.5, bulge=ag.lp_linear.Sersic(centre=(0.05, 0.05)))

    fit = ag.FitInterferometer(
        dataset=interferometer_7,
        galaxies=[g0_linear],
    )

    assert fit.galaxy_image_dict[g0_linear][4] == pytest.approx(0.9887172965981832, 1.0e-4)


def test__galaxy_image_dict__pixelization_only__no_light_galaxy_returns_zeros(
    interferometer_7,
):
    mesh = ag.mesh.RectangularUniform(shape=(3, 3))

    pixelization = ag.Pixelization(
        mesh=mesh,
        regularization=ag.reg.Constant(coefficient=1.0),
    )

    g0 = ag.Galaxy(redshift=0.5)
    galaxy_pix_0 = ag.Galaxy(redshift=0.5, pixelization=pixelization)

    fit = ag.FitInterferometer(
        dataset=interferometer_7,
        galaxies=[g0, galaxy_pix_0],
        settings=ag.Settings(use_border_relocator=True),
    )

    assert (fit.galaxy_image_dict[g0].native == 0.0 + 0.0j * np.zeros((7,))).all()


def test__galaxy_image_dict__pixelization_only__matches_inversion_mapped_reconstructed_data(
    interferometer_7,
):
    mesh = ag.mesh.RectangularUniform(shape=(3, 3))

    pixelization = ag.Pixelization(
        mesh=mesh,
        regularization=ag.reg.Constant(coefficient=1.0),
    )

    g0 = ag.Galaxy(redshift=0.5)
    galaxy_pix_0 = ag.Galaxy(redshift=0.5, pixelization=pixelization)

    fit = ag.FitInterferometer(
        dataset=interferometer_7,
        galaxies=[g0, galaxy_pix_0],
        settings=ag.Settings(use_border_relocator=True),
    )

    interpolator = mesh.interpolator_from(
        source_plane_data_grid=interferometer_7.grids.lp,
        border_relocator=interferometer_7.grids.border_relocator,
        source_plane_mesh_grid=None,
    )

    mapper = ag.Mapper(
        interpolator=interpolator,
        regularization=pixelization.regularization,
    )

    inversion = ag.Inversion(
        dataset=interferometer_7,
        linear_obj_list=[mapper],
    )

    assert fit.galaxy_image_dict[galaxy_pix_0].array == pytest.approx(
        inversion.mapped_reconstructed_data.slim.array, 1.0e-4
    )


def test__galaxy_image_dict__linear_and_pixelization__correct_pixel_values(
    interferometer_7,
):
    g1 = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=2.0, centre=(0.05, 0.05)))
    g0_linear = ag.Galaxy(redshift=0.5, bulge=ag.lp_linear.Sersic(centre=(0.05, 0.05)))

    pixelization_10 = ag.Pixelization(
        mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
        regularization=ag.reg.Constant(coefficient=1.0),
    )
    pixelization_20 = ag.Pixelization(
        mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
        regularization=ag.reg.Constant(coefficient=2.0),
    )

    galaxy_pix_0 = ag.Galaxy(redshift=0.5, pixelization=pixelization_10)
    galaxy_pix_1 = ag.Galaxy(redshift=0.5, pixelization=pixelization_20)

    g1_image = g1.image_2d_from(grid=interferometer_7.grids.lp)

    fit = ag.FitInterferometer(
        dataset=interferometer_7,
        galaxies=[g0_linear, g1, galaxy_pix_0, galaxy_pix_1],
    )

    assert fit.galaxy_image_dict[g0_linear][4] == pytest.approx(-46.8820117, 1.0e-2)
    assert fit.galaxy_image_dict[g1] == pytest.approx(g1_image.array, 1.0e-4)
    # The data do not constrain how a constant is divided between the two sources, only their sum.
    assert fit.galaxy_image_dict[galaxy_pix_0][4] == pytest.approx(-0.005973281308636837, 1.0e-2)
    assert fit.galaxy_image_dict[galaxy_pix_1][4] == pytest.approx(-0.005585913950125334, 1.0e-2)


def test__galaxy_image_dict__linear_and_pixelization__sum_matches_inversion_mapped_data(
    interferometer_7,
):
    g1 = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=2.0, centre=(0.05, 0.05)))
    g0_linear = ag.Galaxy(redshift=0.5, bulge=ag.lp_linear.Sersic(centre=(0.05, 0.05)))

    pixelization_10 = ag.Pixelization(
        mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
        regularization=ag.reg.Constant(coefficient=1.0),
    )
    pixelization_20 = ag.Pixelization(
        mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
        regularization=ag.reg.Constant(coefficient=2.0),
    )

    galaxy_pix_0 = ag.Galaxy(redshift=0.5, pixelization=pixelization_10)
    galaxy_pix_1 = ag.Galaxy(redshift=0.5, pixelization=pixelization_20)

    fit = ag.FitInterferometer(
        dataset=interferometer_7,
        galaxies=[g0_linear, g1, galaxy_pix_0, galaxy_pix_1],
    )

    mapped_reconstructed_data = (
        fit.galaxy_image_dict[g0_linear]
        + fit.galaxy_image_dict[galaxy_pix_0]
        + fit.galaxy_image_dict[galaxy_pix_1]
    )

    assert mapped_reconstructed_data.array == pytest.approx(
        fit.inversion.mapped_reconstructed_data.array, 1.0e-4
    )


def test__galaxy_model_visibilities_dict__normal_light_profiles__individual_galaxies_match(
    interferometer_7,
):
    g0 = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=1.0, centre=(0.05, 0.05)))
    g1 = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=2.0, centre=(0.05, 0.05)))
    g2 = ag.Galaxy(
        redshift=0.5,
        light_profile_0=ag.lp.Sersic(intensity=1.0, centre=(0.05, 0.05)),
        light_profile_1=ag.lp.Sersic(intensity=2.0, centre=(0.05, 0.05)),
    )

    fit = ag.FitInterferometer(
        dataset=interferometer_7,
        galaxies=[g0, g1, g2],
    )

    g0_visibilities = g0.visibilities_from(
        grid=interferometer_7.grids.lp, transformer=interferometer_7.transformer
    )
    g1_visibilities = g1.visibilities_from(
        grid=interferometer_7.grids.lp, transformer=interferometer_7.transformer
    )

    assert fit.galaxy_model_visibilities_dict[g0].array == pytest.approx(
        g0_visibilities.array, 1.0e-4
    )
    assert fit.galaxy_model_visibilities_dict[g1].array == pytest.approx(
        g1_visibilities.array, 1.0e-4
    )
    assert fit.galaxy_model_visibilities_dict[g2].array == pytest.approx(
        g0_visibilities.array + g1_visibilities.array, 1.0e-4
    )


def test__galaxy_model_visibilities_dict__linear_light_profile_only__correct_first_visibility(
    interferometer_7,
):
    g0_linear = ag.Galaxy(redshift=0.5, bulge=ag.lp_linear.Sersic(centre=(0.05, 0.05)))

    fit = ag.FitInterferometer(
        dataset=interferometer_7,
        galaxies=[g0_linear],
    )

    assert fit.galaxy_model_visibilities_dict[g0_linear][0] == pytest.approx(
        0.9978597957585202 + 0.0013065649231285348j, 1.0e-4
    )


def test__galaxy_model_visibilities_dict__pixelization_only__no_light_galaxy_returns_zeros(
    interferometer_7,
):
    mesh = ag.mesh.RectangularUniform(shape=(3, 3))

    pixelization = ag.Pixelization(
        mesh=mesh,
        regularization=ag.reg.Constant(coefficient=1.0),
    )

    g0 = ag.Galaxy(redshift=0.5)
    galaxy_pix_0 = ag.Galaxy(redshift=0.5, pixelization=pixelization)

    fit = ag.FitInterferometer(
        dataset=interferometer_7,
        galaxies=[g0, galaxy_pix_0],
        settings=ag.Settings(use_border_relocator=True),
    )

    assert (fit.galaxy_model_visibilities_dict[g0] == 0.0 + 0.0j * np.zeros((7,))).all()


def test__galaxy_model_visibilities_dict__pixelization_only__matches_inversion_reconstructed_operated_data(
    interferometer_7,
):
    mesh = ag.mesh.RectangularUniform(shape=(3, 3))

    pixelization = ag.Pixelization(
        mesh=mesh,
        regularization=ag.reg.Constant(coefficient=1.0),
    )

    g0 = ag.Galaxy(redshift=0.5)
    galaxy_pix_0 = ag.Galaxy(redshift=0.5, pixelization=pixelization)

    fit = ag.FitInterferometer(
        dataset=interferometer_7,
        galaxies=[g0, galaxy_pix_0],
        settings=ag.Settings(use_border_relocator=True),
    )

    interpolator = mesh.interpolator_from(
        source_plane_data_grid=interferometer_7.grids.lp,
        border_relocator=interferometer_7.grids.border_relocator,
        source_plane_mesh_grid=None,
    )

    mapper = ag.Mapper(
        interpolator=interpolator,
        regularization=pixelization.regularization,
    )

    inversion = ag.Inversion(
        dataset=interferometer_7,
        linear_obj_list=[mapper],
    )

    assert fit.galaxy_model_visibilities_dict[galaxy_pix_0].array == pytest.approx(
        inversion.mapped_reconstructed_operated_data.array, 1.0e-4
    )


def test__galaxy_model_visibilities_dict__linear_and_pixelization__correct_first_visibility_values(
    interferometer_7,
):
    g1 = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=2.0, centre=(0.05, 0.05)))
    g0_linear = ag.Galaxy(redshift=0.5, bulge=ag.lp_linear.Sersic(centre=(0.05, 0.05)))

    pixelization_10 = ag.Pixelization(
        mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
        regularization=ag.reg.Constant(coefficient=1.0),
    )
    pixelization_20 = ag.Pixelization(
        mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
        regularization=ag.reg.Constant(coefficient=2.0),
    )

    galaxy_pix_0 = ag.Galaxy(redshift=0.5, pixelization=pixelization_10)
    galaxy_pix_1 = ag.Galaxy(redshift=0.5, pixelization=pixelization_20)

    g1_visibilities = g1.visibilities_from(
        grid=interferometer_7.grids.lp, transformer=interferometer_7.transformer
    )

    fit = ag.FitInterferometer(
        dataset=interferometer_7,
        galaxies=[g0_linear, g1, galaxy_pix_0, galaxy_pix_1],
    )

    assert fit.galaxy_model_visibilities_dict[g0_linear][0] == pytest.approx(
        -47.312320491475 - 0.061949202331562814j, 1.0e-4
    )
    assert fit.galaxy_model_visibilities_dict[g1].array == pytest.approx(
        g1_visibilities.array, 1.0e-4
    )
    # The data do not constrain how a constant is divided between the two sources, only their sum.
    assert fit.galaxy_model_visibilities_dict[galaxy_pix_0][0] == pytest.approx(
        -0.010112458895203416 + 0.2245659564795876j, 1.0e-4
    )
    assert fit.galaxy_model_visibilities_dict[galaxy_pix_1][0] == pytest.approx(
        -0.008605455982429785 + 0.056141489119897865j, 1.0e-4
    )


def test__galaxy_model_visibilities_dict__linear_and_pixelization__sum_matches_inversion_operated_data(
    interferometer_7,
):
    g1 = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=2.0, centre=(0.05, 0.05)))
    g0_linear = ag.Galaxy(redshift=0.5, bulge=ag.lp_linear.Sersic(centre=(0.05, 0.05)))

    pixelization_10 = ag.Pixelization(
        mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
        regularization=ag.reg.Constant(coefficient=1.0),
    )
    pixelization_20 = ag.Pixelization(
        mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
        regularization=ag.reg.Constant(coefficient=2.0),
    )

    galaxy_pix_0 = ag.Galaxy(redshift=0.5, pixelization=pixelization_10)
    galaxy_pix_1 = ag.Galaxy(redshift=0.5, pixelization=pixelization_20)

    fit = ag.FitInterferometer(
        dataset=interferometer_7,
        galaxies=[g0_linear, g1, galaxy_pix_0, galaxy_pix_1],
    )

    mapped_reconstructed_visibilities = (
        fit.galaxy_model_visibilities_dict[g0_linear]
        + fit.galaxy_model_visibilities_dict[galaxy_pix_0]
        + fit.galaxy_model_visibilities_dict[galaxy_pix_1]
    )

    assert mapped_reconstructed_visibilities.array == pytest.approx(
        fit.inversion.mapped_reconstructed_operated_data.array, 1.0e-4
    )


@pytest.mark.parametrize("linear_component", ["linear_light_profile", "pixelization"])
def test__galaxy_model_visibilities_dict__adds_ordinary_and_linear_light(
    interferometer_7, linear_component
):
    """
    A galaxy with ordinary light as well as linear light (or a pixelization) keeps both in its model
    visibilities, so the galaxies sum to `model_data`.
    """
    if linear_component == "linear_light_profile":
        linear = {"disk": ag.lp_linear.Gaussian(sigma=1.0)}
    else:
        linear = {
            "pixelization": ag.Pixelization(
                mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
                regularization=ag.reg.Constant(coefficient=1.0),
            )
        }

    mixed = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=0.1), **linear)
    other = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=0.2))

    fit = ag.FitInterferometer(
        dataset=interferometer_7, galaxies=[other, mixed]
    )

    # Both contributions of the mixed galaxy are non-zero, so omitting either is detectable.
    ordinary = mixed.bulge.visibilities_from(
        grid=fit.grids.lp,
        transformer=interferometer_7.transformer,
    )
    reconstructed = fit.inversion.mapped_reconstructed_operated_data
    assert np.abs(ordinary.array).max() > 1.0e-4
    assert np.abs(reconstructed.array).max() > 1.0e-4

    visibilities_dict = fit.galaxy_model_visibilities_dict

    np.testing.assert_allclose(
        visibilities_dict[mixed].array,
        ordinary.array + reconstructed.array,
        rtol=1.0e-8,
    )
    np.testing.assert_allclose(
        sum(visibilities.array for visibilities in visibilities_dict.values()),
        fit.model_data.array,
        rtol=1.0e-8,
    )

    if linear_component == "linear_light_profile":
        # The same light written as ordinary profiles has the same signal-to-noise map.
        mixed_ordinary = fit.galaxies_linear_light_profiles_to_light_profiles[1]
        fit_ordinary = ag.FitInterferometer(
            dataset=interferometer_7, galaxies=[other, mixed_ordinary]
        )

        np.testing.assert_allclose(
            fit.galaxy_signal_to_noise_map_dict[mixed].array,
            fit_ordinary.galaxy_signal_to_noise_map_dict[mixed_ordinary].array,
            rtol=1.0e-6,
        )


def test__model_visibilities_of_galaxies_list__matches_galaxy_model_visibilities_dict(
    interferometer_7,
):
    galaxy_light = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=1.0))
    galaxy_linear = ag.Galaxy(redshift=0.5, bulge=ag.lp_linear.Sersic())

    pixelization = ag.Pixelization(
        mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
        regularization=ag.reg.Constant(coefficient=1.0),
    )

    galaxy_pix = ag.Galaxy(redshift=0.5, pixelization=pixelization)

    fit = ag.FitInterferometer(
        dataset=interferometer_7, galaxies=[galaxy_light, galaxy_linear, galaxy_pix]
    )

    assert fit.model_visibilities_of_galaxies_list[0].array == pytest.approx(
        fit.galaxy_model_visibilities_dict[galaxy_light].array, 1.0e-4
    )
    assert fit.model_visibilities_of_galaxies_list[1].array == pytest.approx(
        fit.galaxy_model_visibilities_dict[galaxy_linear].array, 1.0e-4
    )
    assert fit.model_visibilities_of_galaxies_list[2].array == pytest.approx(
        fit.galaxy_model_visibilities_dict[galaxy_pix].array, 1.0e-4
    )


def _assert_sparse_fit_matches_dense(dataset, dataset_sparse, galaxies):
    fit = ag.FitInterferometer(dataset=dataset, galaxies=galaxies, settings=LAZY_OFF)
    fit_sparse = ag.FitInterferometer(dataset=dataset_sparse, galaxies=galaxies)

    assert isinstance(fit.inversion, aa.InversionInterferometerMapping)
    assert isinstance(fit_sparse.inversion, aa.InversionInterferometerSparse)

    assert fit_sparse.log_likelihood == pytest.approx(fit.log_likelihood, rel=1.0e-8)
    assert fit_sparse.log_evidence == pytest.approx(fit.log_evidence, rel=1.0e-8)

    # The image `i_p` the sparse dirty image is corrected with (`d~ - W~ i_p`) must be exactly the image the
    # fit's `profile_visibilities` are the Fourier transform of.
    profile_visibilities = ag.Galaxies(galaxies=galaxies).visibilities_from(
        grid=dataset_sparse.grids.lp, transformer=dataset_sparse.transformer
    )

    np.testing.assert_allclose(
        dataset_sparse.transformer.visibilities_from(
            image=fit_sparse.profile_image
        ).array,
        profile_visibilities.array,
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        fit_sparse.profile_visibilities.array,
        profile_visibilities.array,
        rtol=1.0e-12,
        atol=1.0e-12,
    )


def test__fit_figure_of_merit__sparse_operator__linear_light_only__matches_dense(
    interferometer_7,
):
    """
    A fit whose light is entirely linear (e.g. an MGE) inverts the unsubtracted visibilities, so the dirty
    image cached on the sparse operator is used as-is and the sparse fit reproduces the dense one.
    """
    dataset_sparse = interferometer_7.apply_sparse_operator(use_jax=False)

    galaxies = [
        ag.Galaxy(
            redshift=0.5,
            bulge=ag.lp_linear.Gaussian(sigma=0.5, centre=(0.05, 0.05)),
            disk=ag.lp_linear.Gaussian(sigma=1.5, centre=(0.05, 0.05)),
        )
    ]

    galaxies_basis = [
        ag.Galaxy(
            redshift=0.5,
            bulge=ag.lp_basis.Basis(
                profile_list=[
                    ag.lp_linear.Gaussian(sigma=0.5, centre=(0.05, 0.05)),
                    ag.lp_linear.Gaussian(sigma=1.5, centre=(0.05, 0.05)),
                ]
            ),
        )
    ]

    for galaxies in (galaxies, galaxies_basis):
        fit_sparse = ag.FitInterferometer(dataset=dataset_sparse, galaxies=galaxies)

        assert fit_sparse.inversion.dataset.sparse_dirty_image is None

        # Nothing is subtracted, so the inversion reads its data term from the operator's cached scalar.
        assert fit_sparse._uses_precomputed_data_term
        assert fit_sparse.inversion.dataset.data is None

        _assert_sparse_fit_matches_dense(
            dataset=interferometer_7, dataset_sparse=dataset_sparse, galaxies=galaxies
        )


def test__fit_figure_of_merit__sparse_operator__light_profile_and_linear_light__matches_dense(
    interferometer_7,
):
    """
    An ordinary light profile's visibilities are subtracted before the inversion, so the sparse data vector
    must be formed from the dirty image of the profile-subtracted visibilities rather than the one cached on
    the sparse operator (which is of the unsubtracted visibilities).
    """
    dataset_sparse = interferometer_7.apply_sparse_operator(use_jax=False)

    galaxies = [
        ag.Galaxy(
            redshift=0.5,
            bulge=ag.lp.Sersic(intensity=0.1, centre=(0.05, 0.05)),
            disk=ag.lp_linear.Gaussian(sigma=1.0, centre=(0.05, 0.05)),
        )
    ]

    # The same ordinary light profile inside a `Basis` alongside linear ones.
    galaxies_basis = [
        ag.Galaxy(
            redshift=0.5,
            bulge=ag.lp_basis.Basis(
                profile_list=[
                    ag.lp.Sersic(intensity=0.1, centre=(0.05, 0.05)),
                    ag.lp_linear.Gaussian(sigma=1.0, centre=(0.05, 0.05)),
                ]
            ),
        )
    ]

    for galaxies in (galaxies, galaxies_basis):
        _assert_sparse_fit_matches_dense(
            dataset=interferometer_7, dataset_sparse=dataset_sparse, galaxies=galaxies
        )

        fit_sparse = ag.FitInterferometer(dataset=dataset_sparse, galaxies=galaxies)

        assert fit_sparse.inversion.dataset.sparse_dirty_image is not None

        # Light-profile visibilities are subtracted, so the array path is kept.
        assert not fit_sparse._uses_precomputed_data_term
        assert fit_sparse.inversion.dataset.data is not None


def test__profile_visibilities__linear_light_only__zeros_without_fourier_transform(
    interferometer_7, monkeypatch
):
    """
    A fit whose light is entirely linear (e.g. an MGE `Basis` of linear Gaussians) has an all-zero ordinary
    light image, so `profile_visibilities` must be zeros without performing a Fourier transform.

    On the sparse path nothing is subtracted from the visibilities, so the likelihood must not even build those
    zeros: the inversion is passed `data=None` and reads its data term from the sparse operator's cached scalar.
    """
    dataset_sparse = interferometer_7.apply_sparse_operator(use_jax=False)

    calls = []

    # The sparse dataset reuses the dense dataset's transformer, so one spy covers both.
    assert dataset_sparse.transformer is interferometer_7.transformer

    visibilities_from = interferometer_7.transformer.visibilities_from

    def spy(*args, **kwargs):
        calls.append(1)
        return visibilities_from(*args, **kwargs)

    monkeypatch.setattr(interferometer_7.transformer, "visibilities_from", spy)

    zeros_calls = []

    zeros = aa.Visibilities.zeros

    def zeros_spy(*args, **kwargs):
        zeros_calls.append(1)
        return zeros(*args, **kwargs)

    monkeypatch.setattr(aa.Visibilities, "zeros", zeros_spy)

    galaxies = [
        ag.Galaxy(
            redshift=0.5,
            bulge=ag.lp_basis.Basis(
                profile_list=[
                    ag.lp_linear.Gaussian(sigma=0.5, centre=(0.05, 0.05)),
                    ag.lp_linear.Gaussian(sigma=1.5, centre=(0.05, 0.05)),
                ]
            ),
        )
    ]

    # Dense: zeros of the data's shape, no transform.
    fit = ag.FitInterferometer(dataset=interferometer_7, galaxies=galaxies)

    profile_visibilities = fit.profile_visibilities

    assert calls == []
    assert profile_visibilities.shape == interferometer_7.data.shape
    assert np.all(profile_visibilities.array == 0.0)

    # Sparse: the likelihood never evaluates the (zero) profile visibilities or their subtraction.
    zeros_calls.clear()

    fit_sparse = ag.FitInterferometer(dataset=dataset_sparse, galaxies=galaxies)

    figure_of_merit = fit_sparse.figure_of_merit

    assert fit_sparse.inversion.dataset.data is None
    assert calls == []
    assert zeros_calls == []
    assert "profile_visibilities" not in fit_sparse.__dict__
    assert "profile_subtracted_visibilities" not in fit_sparse.__dict__

    # The value is the one given by passing the visibilities explicitly (the array path).
    with monkeypatch.context() as m:
        m.setattr(
            ag.FitInterferometer,
            "_uses_precomputed_data_term",
            property(lambda self: False),
        )

        fit_array = ag.FitInterferometer(dataset=dataset_sparse, galaxies=galaxies)

        assert fit_array.inversion.dataset.data is not None
        assert figure_of_merit == pytest.approx(fit_array.figure_of_merit, rel=1.0e-12)

    # Output paths still see real (zero) profile visibilities.
    assert np.all(fit_sparse.profile_visibilities.array == 0.0)

    # With an ordinary light profile added, the transform is performed.
    galaxies[0].disk = ag.lp.Sersic(intensity=0.1, centre=(0.05, 0.05))

    fit = ag.FitInterferometer(dataset=interferometer_7, galaxies=galaxies)

    assert np.any(fit.profile_visibilities.array != 0.0)
    assert len(calls) == 1


def _pixelization_only_galaxies(coefficient=1.0):
    pixelization = ag.Pixelization(
        mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
        regularization=ag.reg.Constant(coefficient=coefficient),
    )

    return [ag.Galaxy(redshift=0.5, pixelization=pixelization)]


def test__fit_figure_of_merit__sparse_operator__pixelization_only__data_term_scalar_matches_dense(
    interferometer_7,
):
    """
    A pixelization-only fit on the sparse path passes `data=None` to its inversion, whose `fast_chi_squared`
    then reads the data term cached on the sparse operator; the log evidence must match the dense fit and the
    fit's `noise_normalization` must be the operator's cached scalar, equal to the array reduction.
    """
    dataset_sparse = interferometer_7.apply_sparse_operator(use_jax=False)

    galaxies = _pixelization_only_galaxies()

    fit_sparse = ag.FitInterferometer(dataset=dataset_sparse, galaxies=galaxies)

    assert fit_sparse._uses_precomputed_data_term
    assert fit_sparse.inversion.dataset.data is None

    _assert_sparse_fit_matches_dense(
        dataset=interferometer_7, dataset_sparse=dataset_sparse, galaxies=galaxies
    )

    assert (
        fit_sparse.noise_normalization
        == aa.util.fit.noise_normalization_complex_from(
            noise_map=interferometer_7.noise_map.array
        )
    )
    assert (
        fit_sparse.noise_normalization
        == ag.FitInterferometer(
            dataset=interferometer_7, galaxies=galaxies
        ).noise_normalization
    )

    # Output quantities that read the visibilities get them via `inversion_with_data`.
    inversion_with_data = fit_sparse.inversion_with_data

    assert inversion_with_data.dataset.data is fit_sparse.data
    assert inversion_with_data.reconstruction is fit_sparse.inversion.reconstruction
    assert inversion_with_data.fast_chi_squared == pytest.approx(
        fit_sparse.inversion.fast_chi_squared, rel=1.0e-12
    )

    mapper = inversion_with_data.cls_list_from(cls=aa.Mapper)[0]

    np.testing.assert_array_equal(
        inversion_with_data.data_subtracted_dict[mapper].array,
        interferometer_7.data.array,
    )

    # The dense fit's inversion already carries its data, so it is returned unchanged.
    fit = ag.FitInterferometer(
        dataset=interferometer_7, galaxies=galaxies, settings=LAZY_OFF
    )

    assert fit.inversion_with_data is fit.inversion


def test__fit_figure_of_merit__sparse_operator__light_profile__unchanged_vs_data_passed(
    interferometer_7, monkeypatch
):
    """
    With an ordinary light profile the sparse fit must keep passing the profile-subtracted visibilities, so its
    figure of merit is exactly the one computed with the data passed explicitly.
    """
    dataset_sparse = interferometer_7.apply_sparse_operator(use_jax=False)

    galaxies = [
        ag.Galaxy(
            redshift=0.5,
            bulge=ag.lp.Sersic(intensity=0.1, centre=(0.05, 0.05)),
        ),
        *_pixelization_only_galaxies(),
    ]

    fit_sparse = ag.FitInterferometer(dataset=dataset_sparse, galaxies=galaxies)

    assert not fit_sparse._uses_precomputed_data_term

    figure_of_merit = fit_sparse.figure_of_merit

    monkeypatch.setattr(
        ag.FitInterferometer,
        "_uses_precomputed_data_term",
        property(lambda self: False),
    )

    fit_forced = ag.FitInterferometer(dataset=dataset_sparse, galaxies=galaxies)

    assert fit_forced.figure_of_merit == figure_of_merit
    np.testing.assert_array_equal(
        fit_sparse.inversion.dataset.data.array,
        (interferometer_7.data - fit_sparse.profile_visibilities).array,
    )


def test__fit_figure_of_merit__sparse_operator__pixelization_only__jax_jit_matches_numpy(
    interferometer_7,
):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    dataset_sparse = interferometer_7.apply_sparse_operator(use_jax=False)

    def figure_of_merit_from(coefficient, xp):
        fit = ag.FitInterferometer(
            dataset=dataset_sparse,
            galaxies=_pixelization_only_galaxies(coefficient=coefficient),
            xp=xp,
        )

        assert fit.inversion.dataset.data is None

        return fit.figure_of_merit

    figure_of_merit_numpy = figure_of_merit_from(coefficient=1.0, xp=np)

    figure_of_merit_jax = jax.jit(lambda c: figure_of_merit_from(c, xp=jnp))(1.0)

    assert float(figure_of_merit_jax) == pytest.approx(
        figure_of_merit_numpy, rel=1.0e-8
    )


def _array_free_dataset_from(dataset):
    """
    The array-free counterpart of `dataset` (no visibilities, uv-wavelengths or transformer), built by
    streaming its visibilities through `Interferometer.from_stream` with the same transformer class, so its
    `SparseTerms` equal those `apply_sparse_operator` forms from the resident arrays.
    """
    return aa.Interferometer.from_stream(
        [(dataset.uv_wavelengths, dataset.data, dataset.noise_map)],
        real_space_mask=dataset.real_space_mask,
        transformer_class=type(dataset.transformer),
    )


def test__fit_figure_of_merit__array_free_dataset__pixelization_only__matches_in_memory_sparse(
    interferometer_7,
):
    """
    A pixelization-only fit on an array-free dataset (built by `Interferometer.from_stream`) reads everything
    its log evidence needs from the sparse operator, so it equals the fit on the in-memory sparse dataset.
    """
    dataset_sparse = interferometer_7.apply_sparse_operator(use_jax=False)
    dataset_array_free = _array_free_dataset_from(interferometer_7)

    assert dataset_array_free.is_array_free
    assert dataset_array_free.transformer is None

    galaxies = _pixelization_only_galaxies()

    fit_sparse = ag.FitInterferometer(dataset=dataset_sparse, galaxies=galaxies)
    fit_array_free = ag.FitInterferometer(dataset=dataset_array_free, galaxies=galaxies)

    assert fit_array_free._uses_precomputed_data_term
    assert fit_array_free.inversion.dataset.data is None
    assert isinstance(fit_array_free.inversion, aa.InversionInterferometerSparse)

    assert fit_array_free.figure_of_merit == pytest.approx(
        fit_sparse.figure_of_merit, rel=1.0e-8
    )
    assert fit_array_free.log_evidence == pytest.approx(
        fit_sparse.log_evidence, rel=1.0e-8
    )

    # There are no visibilities to compute or carry.
    assert fit_array_free.profile_visibilities is None
    assert fit_array_free.profile_subtracted_visibilities is None
    assert fit_array_free.inversion_with_data is fit_array_free.inversion


def test__fit_figure_of_merit__array_free_dataset__pixelization_only__jax_jit_matches_numpy(
    interferometer_7,
):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    dataset_sparse = interferometer_7.apply_sparse_operator(use_jax=False)
    dataset_array_free = _array_free_dataset_from(interferometer_7)

    def figure_of_merit_from(coefficient, dataset, xp):
        fit = ag.FitInterferometer(
            dataset=dataset,
            galaxies=_pixelization_only_galaxies(coefficient=coefficient),
            xp=xp,
        )

        assert fit.inversion.dataset.data is None

        return fit.figure_of_merit

    figure_of_merit_sparse = figure_of_merit_from(
        coefficient=1.0, dataset=dataset_sparse, xp=np
    )
    figure_of_merit_numpy = figure_of_merit_from(
        coefficient=1.0, dataset=dataset_array_free, xp=np
    )

    figure_of_merit_jax = jax.jit(
        lambda c: figure_of_merit_from(c, dataset=dataset_array_free, xp=jnp)
    )(1.0)

    assert figure_of_merit_numpy == pytest.approx(figure_of_merit_sparse, rel=1.0e-8)
    assert float(figure_of_merit_jax) == pytest.approx(
        figure_of_merit_numpy, rel=1.0e-8
    )


def _light_profile_galaxies(intensity=0.1, linear_component=None, coefficient=1.0):
    """
    A galaxy with an ordinary light profile, optionally alongside a linear component: `"pixelization"`,
    `"linear_light_profile"` or `"basis"` (an MGE-like `Basis` mixing the ordinary profile with a linear one).
    """
    sersic = ag.lp.Sersic(intensity=intensity, centre=(0.05, 0.05))

    if linear_component is None:
        return [ag.Galaxy(redshift=0.5, bulge=sersic)]

    if linear_component == "pixelization":
        return [
            ag.Galaxy(redshift=0.5, bulge=sersic),
            *_pixelization_only_galaxies(coefficient=coefficient),
        ]

    if linear_component == "linear_light_profile":
        return [
            ag.Galaxy(
                redshift=0.5,
                bulge=sersic,
                disk=ag.lp_linear.Gaussian(sigma=1.0, centre=(0.05, 0.05)),
            )
        ]

    return [
        ag.Galaxy(
            redshift=0.5,
            bulge=ag.lp_basis.Basis(
                profile_list=[
                    sersic,
                    ag.lp_linear.Gaussian(sigma=1.0, centre=(0.05, 0.05)),
                ]
            ),
        )
    ]


def _assert_array_free_fit_matches_dense(dataset, dataset_array_free, galaxies):
    """
    The fit on the array-free dataset reproduces the in-memory dense fit (which forms and subtracts the light
    profile visibilities `F i_p`) at rel 1e-8, without ever forming visibilities.
    """
    fit = ag.FitInterferometer(dataset=dataset, galaxies=galaxies, settings=LAZY_OFF)
    fit_array_free = ag.FitInterferometer(dataset=dataset_array_free, galaxies=galaxies)

    assert fit_array_free._uses_precomputed_data_term

    assert fit_array_free.figure_of_merit == pytest.approx(
        fit.figure_of_merit, rel=1.0e-8
    )

    # The array-free chi-squared applies the data-term identity to the total model image (profile image plus
    # the inversion's reconstruction), so it is the dense residual-map chi-squared exactly, inversion or not.
    assert fit_array_free.chi_squared == pytest.approx(fit.chi_squared, rel=1.0e-8)
    assert fit_array_free.log_likelihood == pytest.approx(
        fit.log_likelihood, rel=1.0e-8
    )

    if fit.inversion is None:
        assert fit_array_free.inversion is None
        assert fit_array_free.figure_of_merit == fit_array_free.log_likelihood
    else:
        assert isinstance(fit.inversion, aa.InversionInterferometerMapping)
        assert isinstance(fit_array_free.inversion, aa.InversionInterferometerSparse)

        # The inversion is passed the profile-subtracted dirty image and data term, never visibilities.
        assert fit_array_free.inversion.dataset.data is None
        assert fit_array_free.inversion.dataset.sparse_dirty_image is not None
        assert fit_array_free.inversion.dataset.data_term is not None

        assert fit_array_free.log_evidence == pytest.approx(
            fit.log_evidence, rel=1.0e-8
        )

    assert "profile_visibilities" not in fit_array_free.__dict__
    assert fit_array_free.profile_visibilities is None
    assert fit_array_free.profile_subtracted_visibilities is None

    return fit, fit_array_free


def test__fit_figure_of_merit__array_free_dataset__light_profile_only__matches_dense(
    interferometer_7,
):
    """
    A fit of only ordinary light profiles on an array-free dataset has no inversion: its chi-squared is the
    data-term identity `data_term - 2 i_p^T d~ + i_p^T W~ i_p` (the `sparse_chi_squared` hook), so its
    `log_likelihood` / `figure_of_merit` equal the dense fit's, while the visibility-space maps still raise.
    """
    dataset_array_free = _array_free_dataset_from(interferometer_7)

    fit, fit_array_free = _assert_array_free_fit_matches_dense(
        dataset=interferometer_7,
        dataset_array_free=dataset_array_free,
        galaxies=_light_profile_galaxies(),
    )

    assert fit_array_free.chi_squared == pytest.approx(fit.chi_squared, rel=1.0e-8)
    assert fit_array_free.noise_normalization == pytest.approx(
        fit.noise_normalization, rel=1.0e-12
    )

    for name in ("residual_map", "chi_squared_map", "normalized_residual_map"):
        with pytest.raises(aa.exc.DatasetException, match="array-free"):
            getattr(fit_array_free, name)

    # No light at all: the model is zero, the chi-squared is the operator's cached data term.
    fit_empty = ag.FitInterferometer(
        dataset=dataset_array_free, galaxies=[ag.Galaxy(redshift=0.5)]
    )

    assert fit_empty.chi_squared == dataset_array_free.sparse_operator.data_term
    assert fit_empty.log_likelihood == pytest.approx(
        ag.FitInterferometer(
            dataset=interferometer_7, galaxies=[ag.Galaxy(redshift=0.5)]
        ).log_likelihood,
        rel=1.0e-8,
    )


@pytest.mark.parametrize(
    "linear_component", ["pixelization", "linear_light_profile", "basis"]
)
def test__fit_figure_of_merit__array_free_dataset__light_profile_and_linear__matches_dense(
    interferometer_7, linear_component
):
    """
    An ordinary light profile alongside a pixelization or linear light profile on an array-free dataset: the
    inversion is passed `data=None` with the profile-subtracted dirty image and data term, so its
    `log_evidence` equals the dense fit's (which subtracts the profile visibilities).
    """
    _assert_array_free_fit_matches_dense(
        dataset=interferometer_7,
        dataset_array_free=_array_free_dataset_from(interferometer_7),
        galaxies=_light_profile_galaxies(linear_component=linear_component),
    )


@pytest.mark.parametrize("linear_component", [None, "pixelization"])
def test__fit_figure_of_merit__array_free_dataset__light_profile__jax_jit_matches_numpy(
    interferometer_7, linear_component
):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    dataset_array_free = _array_free_dataset_from(interferometer_7)

    def figure_of_merit_from(intensity, dataset, xp):
        fit = ag.FitInterferometer(
            dataset=dataset,
            galaxies=_light_profile_galaxies(
                intensity=intensity, linear_component=linear_component
            ),
            xp=xp,
        )

        return fit.figure_of_merit

    figure_of_merit_dense = figure_of_merit_from(
        intensity=0.1, dataset=interferometer_7, xp=np
    )
    figure_of_merit_numpy = figure_of_merit_from(
        intensity=0.1, dataset=dataset_array_free, xp=np
    )

    figure_of_merit_jit = jax.jit(
        lambda intensity: figure_of_merit_from(
            intensity, dataset=dataset_array_free, xp=jnp
        )
    )

    assert figure_of_merit_numpy == pytest.approx(figure_of_merit_dense, rel=1.0e-8)
    assert float(figure_of_merit_jit(0.1)) == pytest.approx(
        figure_of_merit_numpy, rel=1.0e-8
    )

    # The light profile's parameter is traced into the data term, not frozen at its first value.
    assert float(figure_of_merit_jit(0.2)) == pytest.approx(
        figure_of_merit_from(intensity=0.2, dataset=interferometer_7, xp=np),
        rel=1.0e-8,
    )


@pytest.mark.parametrize("linear_component", ["pixelization", "linear_light_profile"])
def test__log_likelihood__array_free_dataset__with_inversion__jax_jit_matches_dense(
    interferometer_7, linear_component
):
    """
    With an inversion the array-free `log_likelihood` applies the data-term identity to the total model image,
    including the inversion's `mapped_reconstructed_data`; under `jax.jit` it still equals the dense fit's.
    """
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    dataset_array_free = _array_free_dataset_from(interferometer_7)

    def log_likelihood_from(intensity, dataset, xp):
        return ag.FitInterferometer(
            dataset=dataset,
            galaxies=_light_profile_galaxies(
                intensity=intensity, linear_component=linear_component
            ),
            xp=xp,
        ).log_likelihood

    log_likelihood_jit = jax.jit(
        lambda intensity: log_likelihood_from(
            intensity, dataset=dataset_array_free, xp=jnp
        )
    )

    for intensity in (0.1, 0.2):
        assert float(log_likelihood_jit(intensity)) == pytest.approx(
            log_likelihood_from(intensity=intensity, dataset=interferometer_7, xp=np),
            rel=1.0e-8,
        )


class _FitInterferometerNoiseMapOverride(ag.FitInterferometer):
    """
    A fit whose `noise_map` is not the dataset's own, as a subclass scaling the noise-map would produce.
    """

    noise_map_override = None

    @property
    def noise_map(self):
        return self.noise_map_override


@pytest.mark.parametrize("linear_component", [None, "pixelization"])
def test__array_free_dataset__noise_map_override__raises(
    interferometer_7, linear_component
):
    """
    An array-free dataset's likelihood terms were all precomputed from its own noise-map, so a fit overriding
    the noise-map (which would switch `noise_normalization` but not the chi-squared, or pair the subtracted
    dirty image with the unsubtracted data term) must raise rather than return a silently wrong likelihood.
    The same override on the in-memory dataset is unaffected.
    """
    dataset_array_free = _array_free_dataset_from(interferometer_7)

    galaxies = _light_profile_galaxies(linear_component=linear_component)

    for scale in (1.0, 2.0):
        _FitInterferometerNoiseMapOverride.noise_map_override = aa.VisibilitiesNoiseMap(
            interferometer_7.noise_map * scale
        )

        fit = _FitInterferometerNoiseMapOverride(
            dataset=dataset_array_free, galaxies=galaxies
        )

        for name in ("figure_of_merit", "log_likelihood", "sparse_chi_squared"):
            with pytest.raises(
                aa.exc.DatasetException, match="array-free.*cannot be overridden"
            ):
                getattr(fit, name)

        fit_in_memory = _FitInterferometerNoiseMapOverride(
            dataset=interferometer_7, galaxies=galaxies
        )

        assert np.isfinite(fit_in_memory.figure_of_merit)

    # The ordinary array-free path (the dataset's own `None` data and noise-map) is unaffected.
    assert np.isfinite(
        ag.FitInterferometer(
            dataset=dataset_array_free, galaxies=galaxies
        ).figure_of_merit
    )


def test__fit_figure_of_merit__array_free_dataset__light_profile__never_forms_visibilities(
    interferometer_7, monkeypatch
):
    """
    Spy: once the array-free dataset is built, make every transformer's `visibilities_from` raise; fits with
    ordinary light profiles must still evaluate their figure of merit, i.e. the N_vis profile visibilities
    are never formed.
    """
    dataset_array_free = _array_free_dataset_from(interferometer_7)

    calls = []

    def spy(*args, **kwargs):
        calls.append(1)
        raise AssertionError("an array-free fit formed visibilities")

    monkeypatch.setattr(aa.TransformerNUFFT, "visibilities_from", spy)
    monkeypatch.setattr(aa.TransformerDFT, "visibilities_from", spy)

    for linear_component in (None, "pixelization", "linear_light_profile", "basis"):
        fit = ag.FitInterferometer(
            dataset=dataset_array_free,
            galaxies=_light_profile_galaxies(linear_component=linear_component),
        )

        assert np.isfinite(fit.figure_of_merit)
        assert np.isfinite(fit.log_likelihood)
        assert "profile_visibilities" not in fit.__dict__

    assert calls == []


def test__model_data__array_free_dataset__raises_pointing_at_natural_images(
    interferometer_7,
):
    dataset_array_free = _array_free_dataset_from(interferometer_7)

    for linear_component in (None, "pixelization"):
        fit = ag.FitInterferometer(
            dataset=dataset_array_free,
            galaxies=_light_profile_galaxies(linear_component=linear_component),
        )

        for name in (
            "model_data",
            "galaxy_model_visibilities_dict",
            "model_visibilities_of_galaxies_list",
        ):
            with pytest.raises(
                aa.exc.DatasetException, match="array-free.*model_image_natural"
            ):
                getattr(fit, name)

        # The real-space model image still includes the ordinary light.
        model_image = fit.model_image_natural.array

        expected = fit.profile_image.array

        if fit.inversion is not None:
            expected = expected + fit.inversion.mapped_reconstructed_data.array

        assert np.abs(fit.profile_image.array).max() > 0.0
        np.testing.assert_allclose(model_image, expected, rtol=1.0e-12)


def test__fit_figure_of_merit__array_free_dataset__linear_light_only__matches_in_memory_sparse(
    interferometer_7,
):
    dataset_sparse = interferometer_7.apply_sparse_operator(use_jax=False)
    dataset_array_free = _array_free_dataset_from(interferometer_7)

    galaxies = [
        ag.Galaxy(
            redshift=0.5,
            bulge=ag.lp_linear.Gaussian(sigma=0.5, centre=(0.05, 0.05)),
        )
    ]

    fit_array_free = ag.FitInterferometer(dataset=dataset_array_free, galaxies=galaxies)

    assert fit_array_free.inversion.dataset.data is None
    assert fit_array_free.figure_of_merit == pytest.approx(
        ag.FitInterferometer(dataset=dataset_sparse, galaxies=galaxies).figure_of_merit,
        rel=1.0e-8,
    )


def test__natural_dirty_images__array_free_pixelization_only_fit(interferometer_7):
    pytest.importorskip("nufftax")

    dataset = _array_free_dataset_from(interferometer_7)

    fit = ag.FitInterferometer(dataset=dataset, galaxies=_pixelization_only_galaxies())

    assert fit.inversion.transformer is None

    model_image = fit.model_image_natural

    assert isinstance(model_image, aa.Array2D)
    np.testing.assert_allclose(
        model_image.array,
        fit.inversion.mapped_reconstructed_data.array,
        rtol=1.0e-12,
        atol=1.0e-12 * np.abs(model_image.array).max(),
    )

    dirty_model_image = fit.dirty_model_image_natural
    dirty_residual_map = fit.dirty_residual_map_natural

    np.testing.assert_allclose(
        dirty_residual_map.array,
        dataset.dirty_image_natural.array - dirty_model_image.array,
        rtol=1.0e-12,
    )

    # The in-memory sparse fit of the same visibilities gives the same natural images, and
    # its dirty model image equals the transformer's natural dirty image of the model
    # visibilities `F m`.
    dataset_memory = interferometer_7.apply_sparse_operator()

    fit_memory = ag.FitInterferometer(
        dataset=dataset_memory, galaxies=_pixelization_only_galaxies()
    )

    expected = _natural_dirty_image_of_model_data(
        dataset=dataset_memory, fit=fit_memory
    )

    np.testing.assert_allclose(
        fit_memory.dirty_model_image_natural.array,
        expected.array,
        rtol=1.0e-8,
        atol=1.0e-8 * np.abs(expected.array).max(),
    )
    np.testing.assert_allclose(
        dirty_model_image.array,
        fit_memory.dirty_model_image_natural.array,
        rtol=1.0e-6,
        atol=1.0e-6 * np.abs(expected.array).max(),
    )


def _natural_dirty_image_of_model_data(dataset, fit):
    """
    The independent reference for `fit.dirty_model_image_natural`: the transformer's natural-weighted dirty
    image of the fit's actual model visibilities `fit.model_data`, `Re(F^H (w m_vis)) / sum(w)` with
    `w = 1 / sigma^2` per component (the weighting of `Interferometer.dirty_image_natural`).
    """
    noise_map = dataset.noise_map.array
    visibilities = np.asarray(fit.model_data.array)
    weighted = aa.Visibilities(
        visibilities=visibilities.real * noise_map.real**-2.0
        + 1j * visibilities.imag * noise_map.imag**-2.0
    )
    return dataset.transformer.image_from(visibilities=weighted) / float(
        np.sum(noise_map.real**-2.0)
    )


@pytest.mark.parametrize("linear_component", ["linear_light_profile", "pixelization"])
def test__natural_dirty_images__galaxy_with_ordinary_and_linear_light__matches_model_data(
    interferometer_7, linear_component
):
    """
    The naturally weighted dirty image includes ordinary and reconstructed light and matches the
    natural dirty image of the fit's model visibilities `model_data`.
    """
    dataset = interferometer_7.apply_sparse_operator(use_jax=False)

    if linear_component == "linear_light_profile":
        galaxy = ag.Galaxy(
            redshift=0.5,
            bulge=ag.lp.Sersic(intensity=0.001, centre=(0.05, 0.05)),
            disk=ag.lp_linear.Sersic(centre=(0.0, 0.1)),
        )
    else:
        galaxy = ag.Galaxy(
            redshift=0.5,
            bulge=ag.lp.Sersic(intensity=1.0e-4),
            pixelization=ag.Pixelization(
                mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
                regularization=ag.reg.Constant(coefficient=1.0e-3),
            ),
        )

    fit = ag.FitInterferometer(dataset=dataset, galaxies=[galaxy])

    # Both the ordinary and the linear light contribute, so omitting either is detectable.
    assert np.abs(fit.profile_image.array).max() > 0.0
    assert np.abs(fit.inversion.mapped_reconstructed_data.array).max() > 0.0

    np.testing.assert_allclose(
        fit.model_image_natural.array,
        fit.profile_image.array + fit.inversion.mapped_reconstructed_data.array,
        rtol=1.0e-12,
    )

    expected = _natural_dirty_image_of_model_data(dataset=dataset, fit=fit)

    np.testing.assert_allclose(
        fit.dirty_model_image_natural.array,
        expected.array,
        rtol=1.0e-8,
        atol=1.0e-8 * np.abs(expected.array).max(),
    )
    np.testing.assert_allclose(
        fit.dirty_residual_map_natural.array,
        dataset.dirty_image_natural.array - expected.array,
        rtol=1.0e-8,
        atol=1.0e-8 * np.abs(expected.array).max(),
    )


def _matrix_free_dataset_sparse_from():
    """
    A data-dominated sparse dataset for the matrix-free route (`Settings(interferometer_route="matrix_free")`),
    as in PyAutoArray's `test_matrix_free_util._dataset_sparse_from(n_visibilities=500, uv_scale=1e6)`: many
    visibilities on long baselines give a compact dirty beam, the regime the stochastic log-determinant of the
    matrix-free route is built for. The 7-pixel `interferometer_7` fixture is too small for that comparison.
    """
    mask = aa.Mask2D.circular(shape_native=(12, 12), pixel_scales=0.5, radius=2.5)

    rng = np.random.default_rng(seed=1)

    n_visibilities = 500

    dataset = aa.Interferometer(
        data=aa.Visibilities(visibilities=rng.normal(size=(n_visibilities, 2))),
        noise_map=aa.VisibilitiesNoiseMap(visibilities=np.ones((n_visibilities, 2))),
        uv_wavelengths=rng.normal(size=(n_visibilities, 2)) * 1.0e6,
        real_space_mask=mask,
        transformer_class=aa.TransformerDFT,
    )

    return dataset.apply_sparse_operator(use_jax=False)


def _matern_pixelization_galaxy_from(coefficient=1.0, shape=(6, 6), **kwargs):
    return ag.Galaxy(
        redshift=0.5,
        pixelization=ag.Pixelization(
            mesh=ag.mesh.RectangularUniform(shape=shape),
            regularization=ag.reg.MaternSparse(coefficient=coefficient, scale=1.0),
        ),
        **kwargs,
    )


def _matrix_free_fit_pair_from(dataset, galaxies, use_positive_only_solver=False):
    return tuple(
        ag.FitInterferometer(
            dataset=dataset,
            galaxies=galaxies,
            settings=aa.Settings(
                interferometer_route=route,
                use_positive_only_solver=use_positive_only_solver,
                use_edge_zeroed_pixels=False,
            ),
        )
        for route in ("matrix_free", "fft")
    )


def _assert_relative_close(value, reference, rtol):
    value = np.asarray(getattr(value, "array", value))
    reference = np.asarray(getattr(reference, "array", reference))

    assert np.max(np.abs(value - reference)) <= rtol * np.max(np.abs(reference))


@pytest.mark.parametrize("coefficient", [1.0, 0.01])
@pytest.mark.parametrize("with_light_profile", [False, True])
def test__fit__matrix_free_route__matches_fft_route(coefficient, with_light_profile):
    """
    A `MaternSparse` rectangular-mesh fit on the matrix-free route reproduces the FFT sparse route: the
    reconstruction (PCG, rtol 1e-10) and every exact evidence term to round-off, and the log evidence within
    the stochastic Lanczos tolerance of `ln det(F + H)` (0.5%, so the evidence within half of 0.5% of that
    term, as in PyAutoArray's `test_matrix_free.py`).

    Without an ordinary light profile the fit builds its inversion with `data=None`
    (`_uses_precomputed_data_term`) and the matrix-free route reads the operator's cached dirty image and data
    term; with one, the profile-subtracted dirty image is passed instead.
    """
    dataset_sparse = _matrix_free_dataset_sparse_from()

    galaxies = [_matern_pixelization_galaxy_from(coefficient=coefficient)]

    if with_light_profile:
        galaxies.append(
            ag.Galaxy(
                redshift=0.5, bulge=ag.lp.Sersic(intensity=0.1, centre=(0.1, 0.1))
            )
        )

    fit_matrix_free, fit_fft = _matrix_free_fit_pair_from(
        dataset=dataset_sparse, galaxies=galaxies
    )

    assert isinstance(fit_matrix_free.inversion, aa.InversionInterferometerMatrixFree)
    assert type(fit_fft.inversion) is aa.InversionInterferometerSparse

    assert fit_matrix_free._uses_precomputed_data_term is (not with_light_profile)
    assert (fit_matrix_free.inversion.dataset.data is None) is (not with_light_profile)

    _assert_relative_close(
        fit_matrix_free.inversion.reconstruction,
        fit_fft.inversion.reconstruction,
        rtol=1.0e-6,
    )

    assert fit_matrix_free.chi_squared == pytest.approx(fit_fft.chi_squared, rel=1.0e-8)
    assert fit_matrix_free.noise_normalization == pytest.approx(
        fit_fft.noise_normalization, rel=1.0e-8
    )

    for name in ("regularization_term", "log_det_regularization_matrix_term"):
        assert float(getattr(fit_matrix_free.inversion, name)) == pytest.approx(
            float(getattr(fit_fft.inversion, name)), rel=1.0e-8
        ), name

    log_det_curvature_reg_fft = float(
        fit_fft.inversion.log_det_curvature_reg_matrix_term
    )

    assert float(
        fit_matrix_free.inversion.log_det_curvature_reg_matrix_term
    ) == pytest.approx(log_det_curvature_reg_fft, rel=0.005)

    tolerance = 0.5 * 0.005 * abs(log_det_curvature_reg_fft)

    assert abs(fit_matrix_free.log_evidence - fit_fft.log_evidence) <= tolerance
    assert abs(fit_matrix_free.figure_of_merit - fit_fft.figure_of_merit) <= tolerance
    assert fit_matrix_free.figure_of_merit == fit_matrix_free.log_evidence

    # Visibility-sized outputs.
    _assert_relative_close(fit_matrix_free.model_data, fit_fft.model_data, rtol=1.0e-6)
    _assert_relative_close(
        fit_matrix_free.residual_map, fit_fft.residual_map, rtol=1.0e-6
    )


def test__fit__matrix_free_route__positive_only__matches_fft_route():
    dataset_sparse = _matrix_free_dataset_sparse_from()

    fit_matrix_free, fit_fft = _matrix_free_fit_pair_from(
        dataset=dataset_sparse,
        galaxies=[_matern_pixelization_galaxy_from(coefficient=0.01, shape=(10, 10))],
        use_positive_only_solver=True,
    )

    assert isinstance(fit_matrix_free.inversion, aa.InversionInterferometerMatrixFree)

    reconstruction = np.asarray(fit_matrix_free.inversion.reconstruction)
    reconstruction_fft = np.asarray(fit_fft.inversion.reconstruction)

    assert np.mean(reconstruction_fft == 0.0) >= 0.25
    assert np.all(reconstruction >= 0.0)
    assert np.array_equal(reconstruction == 0.0, reconstruction_fft == 0.0)

    _assert_relative_close(reconstruction, reconstruction_fft, rtol=1.0e-6)
    _assert_relative_close(fit_matrix_free.model_data, fit_fft.model_data, rtol=1.0e-6)


def test__fit__matrix_free_route__unsupported_configurations__raise():
    dataset_sparse = _matrix_free_dataset_sparse_from()

    # A linear light profile alongside the pixelization.
    fit = ag.FitInterferometer(
        dataset=dataset_sparse,
        galaxies=[_matern_pixelization_galaxy_from(bulge=ag.lp_linear.Sersic())],
        settings=aa.Settings(
            interferometer_route="matrix_free",
            use_positive_only_solver=False,
            use_edge_zeroed_pixels=False,
        ),
    )

    with pytest.raises(aa.exc.InversionException, match="linear-function list"):
        fit.inversion

    # The positive-only solver with edge-zeroing: both are on in the packaged defaults, so there
    # `Settings(interferometer_route="matrix_free")` alone raises. (This test config sets
    # `use_positive_only_solver: false`, so they are passed explicitly here.)
    fit = ag.FitInterferometer(
        dataset=dataset_sparse,
        galaxies=[_matern_pixelization_galaxy_from()],
        settings=aa.Settings(
            interferometer_route="matrix_free",
            use_positive_only_solver=True,
            use_edge_zeroed_pixels=True,
        ),
    )

    with pytest.raises(aa.exc.InversionException, match="use_edge_zeroed_pixels"):
        fit.figure_of_merit



@pytest.mark.parametrize("array_free", [False, True])
def test__galaxy_image_dict__adds_ordinary_and_linear_light(
    interferometer_7, array_free, tmp_path
):
    from types import SimpleNamespace

    from astropy.io import fits
    from autonerves import conf
    from autonerves.fitsable import hdu_list_for_output_from
    import autofit as af
    from autogalaxy.interferometer.plot.fit_interferometer_plots import fits_galaxy_images
    from autogalaxy.interferometer.model.result import ResultInterferometer
    from autogalaxy.analysis.adapt_images.adapt_images import (
        _GALAXY_IMAGES_CACHE_VERSION,
    )

    dataset = (
        _array_free_dataset_from(interferometer_7) if array_free else interferometer_7
    )
    galaxy = ag.Galaxy(
        redshift=0.5,
        bulge=ag.lp.Sersic(intensity=0.1),
        disk=ag.lp_linear.Gaussian(sigma=1.0),
    )
    fit = ag.FitInterferometer(dataset=dataset, galaxies=[galaxy])
    ordinary = galaxy.bulge.image_2d_from(grid=fit.grids.lp)
    linear = fit.inversion.mapped_reconstructed_data
    assert np.any(ordinary.array)
    assert np.any(linear.array)

    expected = ordinary + linear
    np.testing.assert_allclose(
        fit.galaxy_image_dict[galaxy].array, expected.array, rtol=1.0e-8
    )
    np.testing.assert_allclose(
        fit.model_image_natural.array, expected.array, rtol=1.0e-8
    )

    fits_galaxy_images(fit=fit, output_path=tmp_path)
    with fits.open(tmp_path / "galaxy_images.fits") as hdus:
        np.testing.assert_allclose(hdus["GALAXY_0"].data, expected.native_for_fits)

    instance = af.Collection(galaxies=af.Collection(galaxy=galaxy))
    paths = af.DirectoryPaths(
        name="mixed_light", path_prefix=str(tmp_path), is_identifier_in_paths=False
    )
    result = ResultInterferometer(
        paths=paths,
        samples_summary=SimpleNamespace(instance=instance),
        analysis=ag.AnalysisInterferometer(dataset=dataset, use_jax=False),
    )
    ((path, _),) = result.path_galaxy_tuples
    cache_path = paths._files_path / "galaxy_images_model.fits"
    hdu_list_for_output_from(
        values_list=[expected.mask.astype("float"), linear.native_for_fits],
        ext_name_list=["mask", path],
        header_dict=expected.mask.header_dict,
    ).writeto(cache_path)

    adapt_image = result.adapt_images_from().galaxy_name_image_dict[path]
    floor = conf.instance["general"]["adapt"]["adapt_minimum_percent"]
    np.testing.assert_allclose(
        adapt_image.array, np.maximum(expected.array, floor * np.max(expected.array))
    )

    with fits.open(cache_path) as hdus:
        assert hdus[0].header["CACHEVER"] == _GALAXY_IMAGES_CACHE_VERSION
        # The cache stores full-frame arrays, never zoomed ones (PyAutoGalaxy#849).
        np.testing.assert_allclose(hdus[1].data, expected.native.array)


# The lazy sparse operator (`dataset.sparse_operator_for`) reached through `fit.sparse_operator`.

LAZY_ON = aa.Settings(lazy_sparse_operator="auto")


@pytest.fixture(name="no_ambient_setup")
def make_no_ambient_setup(monkeypatch):
    # An ambient `PYAUTO_SETUP=auto` turns the lazy policy on; these tests set it explicitly.
    monkeypatch.delenv("PYAUTO_SETUP", raising=False)


def _pixelization_and_light_profile_galaxies():
    pixelization = ag.Pixelization(
        mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
        regularization=ag.reg.Constant(coefficient=1.0),
    )

    return [
        ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=0.1, centre=(0.05, 0.05))),
        ag.Galaxy(redshift=0.5, pixelization=pixelization),
    ]


def test__sparse_operator__lazy_policy_off__dense_and_nothing_built(
    interferometer_7, no_ambient_setup
):
    fit = ag.FitInterferometer(
        dataset=interferometer_7,
        galaxies=_pixelization_only_galaxies(),
        settings=LAZY_OFF,
    )

    assert fit.sparse_operator is None
    assert isinstance(fit.inversion, aa.InversionInterferometerMapping)
    assert interferometer_7._lazy_sparse_operator is None


def test__sparse_operator__lazy_policy_on__pixelization_only__matches_dense_built_once(
    interferometer_7, no_ambient_setup
):
    pytest.importorskip("finufft")

    galaxies = _pixelization_only_galaxies()

    fit_dense = ag.FitInterferometer(
        dataset=interferometer_7, galaxies=galaxies, settings=LAZY_OFF
    )

    fit = ag.FitInterferometer(
        dataset=interferometer_7, galaxies=galaxies, settings=LAZY_ON
    )

    operator = fit.sparse_operator

    assert operator is not None
    assert interferometer_7.sparse_operator is None
    assert interferometer_7._lazy_sparse_operator is operator
    assert isinstance(fit.inversion, aa.InversionInterferometerSparse)
    assert fit.inversion.dataset.sparse_operator is operator

    # The lazily built operator is built from the dataset's own visibilities and noise-map, so its cached
    # data term is valid and the inversion reads it instead of the visibilities.
    assert fit._uses_precomputed_data_term
    assert fit.inversion.dataset.data is None

    assert fit.log_likelihood == pytest.approx(fit_dense.log_likelihood, rel=1.0e-8)
    assert fit.figure_of_merit == pytest.approx(fit_dense.figure_of_merit, rel=1.0e-8)

    fit_again = ag.FitInterferometer(
        dataset=interferometer_7, galaxies=galaxies, settings=LAZY_ON
    )

    assert fit_again.sparse_operator is operator


def test__sparse_operator__lazy_policy_on__pixelization_and_light_profile__dirty_image_correction_matches_dense(
    interferometer_7, no_ambient_setup
):
    pytest.importorskip("finufft")

    galaxies = _pixelization_and_light_profile_galaxies()

    fit_dense = ag.FitInterferometer(
        dataset=interferometer_7, galaxies=galaxies, settings=LAZY_OFF
    )

    fit = ag.FitInterferometer(
        dataset=interferometer_7, galaxies=galaxies, settings=LAZY_ON
    )

    operator = fit.sparse_operator

    assert operator is not None
    assert isinstance(fit.inversion, aa.InversionInterferometerSparse)
    assert fit.inversion.dataset.sparse_operator is operator

    # The ordinary light profile is subtracted, so the inversion's dirty image is corrected (`d~ - W~ i_p`)
    # with the same, lazily built, operator, and the array path is kept.
    assert fit.inversion.dataset.sparse_dirty_image is not None
    assert not fit._uses_precomputed_data_term
    assert fit.inversion.dataset.data is not None

    expected_dirty_image = ag.interferometer.fit_interferometer.sparse_dirty_image_from(
        dataset=interferometer_7,
        galaxies=galaxies,
        image=fit.profile_image,
        sparse_operator=operator,
    )

    np.testing.assert_allclose(
        fit.inversion.dataset.sparse_dirty_image, expected_dirty_image, rtol=1.0e-12
    )

    assert fit.log_likelihood == pytest.approx(fit_dense.log_likelihood, rel=1.0e-8)
    assert fit.log_evidence == pytest.approx(fit_dense.log_evidence, rel=1.0e-8)

    # The sparse chi-squared reads the same operator and is the dense residual chi-squared.
    assert fit.sparse_chi_squared == pytest.approx(fit_dense.chi_squared, rel=1.0e-8)


def test__sparse_operator__lazy_policy_on__mge_only_builds_nothing(
    interferometer_7, no_ambient_setup, monkeypatch
):
    built = []
    monkeypatch.setattr(
        aa.Interferometer,
        "apply_sparse_operator",
        lambda self, **kwargs: built.append(1),
    )

    galaxies = [
        ag.Galaxy(
            redshift=0.5,
            bulge=ag.lp_basis.Basis(
                profile_list=[
                    ag.lp_linear.Gaussian(sigma=0.5, centre=(0.05, 0.05)),
                    ag.lp_linear.Gaussian(sigma=1.5, centre=(0.05, 0.05)),
                ]
            ),
        )
    ]

    fit = ag.FitInterferometer(
        dataset=interferometer_7, galaxies=galaxies, settings=LAZY_ON
    )

    assert fit.sparse_operator is None
    fit.figure_of_merit

    assert built == []
    assert interferometer_7._lazy_sparse_operator is None


def test__sparse_operator__lazy_policy_on__jax_xp_builds_nothing(
    interferometer_7, no_ambient_setup, monkeypatch
):
    pytest.importorskip("jax")

    import jax.numpy as jnp

    built = []
    monkeypatch.setattr(
        aa.Interferometer,
        "apply_sparse_operator",
        lambda self, **kwargs: built.append(1),
    )

    fit = ag.FitInterferometer(
        dataset=interferometer_7,
        galaxies=_pixelization_only_galaxies(),
        settings=LAZY_ON,
        xp=jnp,
    )

    assert fit.sparse_operator is None
    assert built == []


def test__sparse_operator__linear_light_only__attached_operator_unchanged(
    interferometer_7, no_ambient_setup
):
    dataset_sparse = interferometer_7.apply_sparse_operator(use_jax=False)

    galaxies = [
        ag.Galaxy(
            redshift=0.5,
            bulge=ag.lp_linear.Gaussian(sigma=0.5, centre=(0.05, 0.05)),
            disk=ag.lp_linear.Gaussian(sigma=1.5, centre=(0.05, 0.05)),
        )
    ]

    for settings in (None, LAZY_ON):
        fit = ag.FitInterferometer(
            dataset=dataset_sparse, galaxies=galaxies, settings=settings
        )

        assert fit.total_mappers == 0
        assert fit.sparse_operator is dataset_sparse.sparse_operator
        assert fit.inversion.dataset.sparse_operator is dataset_sparse.sparse_operator
        assert fit._uses_precomputed_data_term

        fit_dense = ag.FitInterferometer(
            dataset=interferometer_7, galaxies=galaxies, settings=settings
        )

        assert fit.log_likelihood == pytest.approx(fit_dense.log_likelihood, rel=1.0e-8)


def test__interferometer_helpers__sparse_operator_argument__defaults_to_dataset_operator(
    interferometer_7,
):
    """
    The profile-subtraction helpers take the fit's resolved operator; called without one (as PyAutoLens does
    until it passes its own) they fall back to the dataset's attached operator, exactly as before.
    """
    from autogalaxy.interferometer import fit_interferometer as fi

    dataset_sparse = interferometer_7.apply_sparse_operator(use_jax=False)

    galaxies = _pixelization_and_light_profile_galaxies()

    fit = ag.FitInterferometer(dataset=dataset_sparse, galaxies=galaxies)

    default = fi.sparse_profile_terms_from(
        dataset=dataset_sparse, galaxies=galaxies, image=fit.profile_image
    )
    explicit = fi.sparse_profile_terms_from(
        dataset=dataset_sparse,
        galaxies=galaxies,
        image=fit.profile_image,
        sparse_operator=dataset_sparse.sparse_operator,
    )

    np.testing.assert_array_equal(default[0], explicit[0])
    assert default[1] == explicit[1]

    # Without any operator nothing is corrected.
    assert fi.sparse_profile_terms_from(
        dataset=interferometer_7, galaxies=galaxies, image=fit.profile_image
    ) == (None, None)

    assert fi.uses_precomputed_data_term_from(
        dataset=interferometer_7,
        galaxies=_pixelization_only_galaxies(),
        data=interferometer_7.data,
        noise_map=interferometer_7.noise_map,
    ) is False
    assert fi.uses_precomputed_data_term_from(
        dataset=interferometer_7,
        galaxies=_pixelization_only_galaxies(),
        data=interferometer_7.data,
        noise_map=interferometer_7.noise_map,
        sparse_operator=dataset_sparse.sparse_operator,
    ) is True

    assert fi.sparse_chi_squared_from(
        fit=fit, galaxies=galaxies
    ) == pytest.approx(
        fi.sparse_chi_squared_from(
            fit=fit, galaxies=galaxies, sparse_operator=dataset_sparse.sparse_operator
        ),
        rel=1.0e-14,
    )
