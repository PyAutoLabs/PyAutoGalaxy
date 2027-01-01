import json

import autofit as af
import autogalaxy as ag
import numpy as np
import pytest

from autonerves.dictable import from_dict, to_dict

grid = ag.Grid2DIrregular([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [2.0, 4.0]])


def test__gaussian__image_2d_from__matches_lmp():
    lp = ag.lp.Gaussian(ell_comps=(0.1, 0.05), intensity=1.0, sigma=5.0)
    lmp = ag.lmp.Gaussian(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        sigma=5.0,
        mass_to_light_ratio=2.0,
    )

    assert lp.image_2d_from(grid=grid) == pytest.approx(
        lmp.image_2d_from(grid=grid).array, 1.0e-4
    )


def test__gaussian__convergence_2d_from__matches_lmp():
    mp = ag.mp.Gaussian(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        sigma=5.0,
        mass_to_light_ratio=2.0,
    )
    lmp = ag.lmp.Gaussian(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        sigma=5.0,
        mass_to_light_ratio=2.0,
    )

    assert mp.convergence_2d_from(grid=grid) == pytest.approx(
        lmp.convergence_2d_from(grid=grid).array, 1.0e-4
    )


def test__gaussian__deflections_yx_2d_from__matches_lmp():
    mp = ag.mp.Gaussian(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        sigma=5.0,
        mass_to_light_ratio=2.0,
    )
    lmp = ag.lmp.Gaussian(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        sigma=5.0,
        mass_to_light_ratio=2.0,
    )

    #    assert (mp.potential_2d_from(grid=grid) == lmp.potential_2d_from(grid=grid)).all()
    assert mp.deflections_yx_2d_from(grid=grid) == pytest.approx(
        lmp.deflections_yx_2d_from(grid=grid).array, 1.0e-4
    )


def test__gaussian_gradient__image_2d_from__matches_lmp():
    lp = ag.lp.Gaussian(ell_comps=(0.1, 0.05), intensity=1.0, sigma=5.0)
    lmp = ag.lmp.GaussianGradient(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        sigma=5.0,
        mass_to_light_ratio_base=2.0,
        mass_to_light_gradient=0.5,
        mass_to_light_radius=1.0,
    )

    assert lp.image_2d_from(grid=grid) == pytest.approx(
        lmp.image_2d_from(grid=grid).array, 1.0e-4
    )


def test__gaussian_gradient__convergence_2d_from__matches_lmp():
    mp = ag.mp.GaussianGradient(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        sigma=5.0,
        mass_to_light_ratio_base=2.0,
        mass_to_light_gradient=0.5,
        mass_to_light_radius=1.0,
    )
    lmp = ag.lmp.GaussianGradient(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        sigma=5.0,
        mass_to_light_ratio_base=2.0,
        mass_to_light_gradient=0.5,
        mass_to_light_radius=1.0,
    )

    assert mp.convergence_2d_from(grid=grid) == pytest.approx(
        lmp.convergence_2d_from(grid=grid).array, 1.0e-4
    )


def test__gaussian_gradient__deflections_yx_2d_from__matches_lmp():
    mp = ag.mp.GaussianGradient(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        sigma=5.0,
        mass_to_light_ratio_base=2.0,
        mass_to_light_gradient=0.5,
        mass_to_light_radius=1.0,
    )
    lmp = ag.lmp.GaussianGradient(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        sigma=5.0,
        mass_to_light_ratio_base=2.0,
        mass_to_light_gradient=0.5,
        mass_to_light_radius=1.0,
    )

    #    assert (mp.potential_2d_from(grid=grid) == lmp.potential_2d_from(grid=grid)).all()
    assert mp.deflections_yx_2d_from(grid=grid) == pytest.approx(
        lmp.deflections_yx_2d_from(grid=grid).array, 1.0e-4
    )


def test__sersic__image_2d_from__matches_lmp():
    lp = ag.lp.Sersic(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        effective_radius=0.6,
        sersic_index=2.0,
    )
    lmp = ag.lmp.Sersic(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        effective_radius=0.6,
        sersic_index=2.0,
        mass_to_light_ratio=2.0,
    )

    assert lp.image_2d_from(grid=grid) == pytest.approx(
        lmp.image_2d_from(grid=grid).array, 1.0e-4
    )


def test__sersic__convergence_2d_from__matches_lmp():
    mp = ag.mp.Sersic(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        effective_radius=0.6,
        sersic_index=2.0,
        mass_to_light_ratio=2.0,
    )
    lmp = ag.lmp.Sersic(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        effective_radius=0.6,
        sersic_index=2.0,
        mass_to_light_ratio=2.0,
    )

    assert mp.convergence_2d_from(grid=grid) == pytest.approx(
        lmp.convergence_2d_from(grid=grid).array, 1.0e-4
    )


def test__sersic__deflections_yx_2d_from__matches_lmp():
    mp = ag.mp.Sersic(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        effective_radius=0.6,
        sersic_index=2.0,
        mass_to_light_ratio=2.0,
    )
    lmp = ag.lmp.Sersic(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        effective_radius=0.6,
        sersic_index=2.0,
        mass_to_light_ratio=2.0,
    )

    #    assert (mp.potential_2d_from(grid=grid) == lmp.potential_2d_from(grid=grid)).all()
    assert mp.deflections_yx_2d_from(grid=grid) == pytest.approx(
        lmp.deflections_yx_2d_from(grid=grid).array, 1.0e-4
    )


def test__exponential__image_2d_from__matches_lmp():
    lp = ag.lp.Exponential(ell_comps=(0.1, 0.05), intensity=1.0, effective_radius=0.6)
    lmp = ag.lmp.Exponential(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        effective_radius=0.6,
        mass_to_light_ratio=2.0,
    )

    assert lp.image_2d_from(grid=grid) == pytest.approx(
        lmp.image_2d_from(grid=grid).array, 1.0e-4
    )


def test__exponential__convergence_2d_from__matches_lmp():
    mp = ag.mp.Exponential(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        effective_radius=0.6,
        mass_to_light_ratio=2.0,
    )
    lmp = ag.lmp.Exponential(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        effective_radius=0.6,
        mass_to_light_ratio=2.0,
    )

    assert mp.convergence_2d_from(grid=grid) == pytest.approx(
        lmp.convergence_2d_from(grid=grid).array, 1.0e-4
    )


def test__exponential__deflections_yx_2d_from__matches_lmp():
    mp = ag.mp.Exponential(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        effective_radius=0.6,
        mass_to_light_ratio=2.0,
    )
    lmp = ag.lmp.Exponential(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        effective_radius=0.6,
        mass_to_light_ratio=2.0,
    )

    #    assert (mp.potential_2d_from(grid=grid) == lmp.potential_2d_from(grid=grid)).all()
    assert mp.deflections_yx_2d_from(grid=grid) == pytest.approx(
        lmp.deflections_yx_2d_from(grid=grid).array, 1.0e-4
    )


def test__dev_vaucouleurs__image_2d_from__matches_lmp():
    lp = ag.lmp.DevVaucouleurs(
        ell_comps=(0.1, 0.05), intensity=1.0, effective_radius=0.6
    )
    lmp = ag.lmp.DevVaucouleurs(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        effective_radius=0.6,
        mass_to_light_ratio=2.0,
    )

    assert lp.image_2d_from(grid=grid) == pytest.approx(
        lmp.image_2d_from(grid=grid).array, 1.0e-4
    )


def test__dev_vaucouleurs__convergence_2d_from__matches_lmp():
    mp = ag.lmp.DevVaucouleurs(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        effective_radius=0.6,
        mass_to_light_ratio=2.0,
    )
    lmp = ag.lmp.DevVaucouleurs(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        effective_radius=0.6,
        mass_to_light_ratio=2.0,
    )

    assert mp.convergence_2d_from(grid=grid) == pytest.approx(
        lmp.convergence_2d_from(grid=grid).array, 1.0e-4
    )


def test__dev_vaucouleurs__deflections_yx_2d_from__matches_lmp():
    mp = ag.lmp.DevVaucouleurs(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        effective_radius=0.6,
        mass_to_light_ratio=2.0,
    )
    lmp = ag.lmp.DevVaucouleurs(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        effective_radius=0.6,
        mass_to_light_ratio=2.0,
    )

    #    assert (mp.potential_2d_from(grid=grid) == lmp.potential_2d_from(grid=grid)).all()
    assert mp.deflections_yx_2d_from(grid=grid) == pytest.approx(
        lmp.deflections_yx_2d_from(grid=grid).array, 1.0e-4
    )


def test__sersic_gradient__image_2d_from__matches_lmp():
    lp = ag.lmp.Sersic(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        effective_radius=0.6,
        sersic_index=2.0,
    )
    lmp = ag.lmp.SersicGradient(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        effective_radius=0.6,
        sersic_index=2.0,
        mass_to_light_ratio=2.0,
        mass_to_light_gradient=0.5,
    )

    assert lp.image_2d_from(grid=grid) == pytest.approx(
        lmp.image_2d_from(grid=grid), 1.0e-4
    )


def test__sersic_gradient__convergence_2d_from__matches_lmp():
    mp = ag.lmp.SersicGradient(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        effective_radius=0.6,
        sersic_index=2.0,
        mass_to_light_ratio=2.0,
        mass_to_light_gradient=0.5,
    )
    lmp = ag.lmp.SersicGradient(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        effective_radius=0.6,
        sersic_index=2.0,
        mass_to_light_ratio=2.0,
        mass_to_light_gradient=0.5,
    )

    assert mp.convergence_2d_from(grid=grid) == pytest.approx(
        lmp.convergence_2d_from(grid=grid), 1.0e-4
    )


def test__sersic_gradient__deflections_yx_2d_from__matches_lmp():
    mp = ag.lmp.SersicGradient(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        effective_radius=0.6,
        sersic_index=2.0,
        mass_to_light_ratio=2.0,
        mass_to_light_gradient=0.5,
    )
    lmp = ag.lmp.SersicGradient(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        effective_radius=0.6,
        sersic_index=2.0,
        mass_to_light_ratio=2.0,
        mass_to_light_gradient=0.5,
    )

    #    assert (mp.potential_2d_from(grid=grid) == lmp.potential_2d_from(grid=grid)).all()
    assert mp.deflections_yx_2d_from(grid=grid) == pytest.approx(
        lmp.deflections_yx_2d_from(grid=grid), 1.0e-4
    )


def test__exponential_gradient__image_2d_from__matches_lmp():
    lp = ag.lmp.Exponential(ell_comps=(0.1, 0.05), intensity=1.0, effective_radius=0.6)
    lmp = ag.lmp.ExponentialGradient(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        effective_radius=0.6,
        mass_to_light_ratio=2.0,
        mass_to_light_gradient=0.5,
    )

    assert lp.image_2d_from(grid=grid) == pytest.approx(
        lmp.image_2d_from(grid=grid).array, 1.0e-4
    )


def test__exponential_gradient__convergence_2d_from__matches_lmp():
    mp = ag.lmp.ExponentialGradient(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        effective_radius=0.6,
        mass_to_light_ratio=2.0,
        mass_to_light_gradient=0.5,
    )
    lmp = ag.lmp.ExponentialGradient(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        effective_radius=0.6,
        mass_to_light_ratio=2.0,
        mass_to_light_gradient=0.5,
    )

    assert mp.convergence_2d_from(grid=grid) == pytest.approx(
        lmp.convergence_2d_from(grid=grid).array, 1.0e-4
    )


def test__exponential_gradient__deflections_yx_2d_from__matches_lmp():
    mp = ag.lmp.ExponentialGradient(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        effective_radius=0.6,
        mass_to_light_ratio=2.0,
        mass_to_light_gradient=0.5,
    )
    lmp = ag.lmp.ExponentialGradient(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        effective_radius=0.6,
        mass_to_light_ratio=2.0,
        mass_to_light_gradient=0.5,
    )

    #    assert (mp.potential_2d_from(grid=grid) == lmp.potential_2d_from(grid=grid)).all()
    assert mp.deflections_yx_2d_from(grid=grid) == pytest.approx(
        lmp.deflections_yx_2d_from(grid=grid).array, 1.0e-4
    )


def test__core_sersic__image_2d_from__matches_lmp():
    lp = ag.lmp.SersicCore(
        ell_comps=(0.1, 0.05), effective_radius=0.6, sersic_index=2.0
    )
    lmp = ag.lmp.SersicCore(
        ell_comps=(0.1, 0.05),
        effective_radius=0.6,
        sersic_index=2.0,
        mass_to_light_ratio=2.0,
    )

    assert (lp.image_2d_from(grid=grid) == lmp.image_2d_from(grid=grid)).all()


def test__core_sersic__convergence_2d_from__matches_lmp():
    mp = ag.lmp.SersicCore(
        ell_comps=(0.1, 0.05),
        effective_radius=0.6,
        sersic_index=2.0,
        mass_to_light_ratio=2.0,
    )
    lmp = ag.lmp.SersicCore(
        ell_comps=(0.1, 0.05),
        effective_radius=0.6,
        sersic_index=2.0,
        mass_to_light_ratio=2.0,
    )

    assert (
        mp.convergence_2d_from(grid=grid) == lmp.convergence_2d_from(grid=grid)
    ).all()


def test__core_sersic__deflections_yx_2d_from__matches_lmp():
    mp = ag.lmp.SersicCore(
        ell_comps=(0.1, 0.05),
        effective_radius=0.6,
        sersic_index=2.0,
        mass_to_light_ratio=2.0,
    )
    lmp = ag.lmp.SersicCore(
        ell_comps=(0.1, 0.05),
        effective_radius=0.6,
        sersic_index=2.0,
        mass_to_light_ratio=2.0,
    )

    #    assert (mp.potential_2d_from(grid=grid) == lmp.potential_2d_from(grid=grid)).all()
    assert (
        mp.deflections_yx_2d_from(grid=grid) == lmp.deflections_yx_2d_from(grid=grid)
    ).all()


def test__chameleon__image_2d_from__matches_lmp():
    lp = ag.lmp.Chameleon(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        core_radius_0=0.1,
        core_radius_1=0.3,
    )
    lmp = ag.lmp.Chameleon(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        core_radius_0=0.1,
        core_radius_1=0.3,
        mass_to_light_ratio=2.0,
    )

    assert (lp.image_2d_from(grid=grid) == lmp.image_2d_from(grid=grid)).all()


def test__chameleon__convergence_2d_from__matches_lmp():
    mp = ag.lmp.Chameleon(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        core_radius_0=0.1,
        core_radius_1=0.3,
        mass_to_light_ratio=2.0,
    )
    lmp = ag.lmp.Chameleon(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        core_radius_0=0.1,
        core_radius_1=0.3,
        mass_to_light_ratio=2.0,
    )

    assert (
        mp.convergence_2d_from(grid=grid) == lmp.convergence_2d_from(grid=grid)
    ).all()


def test__chameleon__deflections_yx_2d_from__matches_lmp():
    mp = ag.lmp.Chameleon(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        core_radius_0=0.1,
        core_radius_1=0.3,
        mass_to_light_ratio=2.0,
    )
    lmp = ag.lmp.Chameleon(
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        core_radius_0=0.1,
        core_radius_1=0.3,
        mass_to_light_ratio=2.0,
    )

    #    assert (mp.potential_2d_from(grid=grid) == lmp.potential_2d_from(grid=grid)).all()
    assert (
        mp.deflections_yx_2d_from(grid=grid) == lmp.deflections_yx_2d_from(grid=grid)
    ).all()


def test__sersic_aperture_mass__light_and_mass_match_the_separate_profiles():
    light = dict(
        ell_comps=(0.1, 0.05), intensity=3.0, effective_radius=0.8, sersic_index=3.0
    )
    lp = ag.lp.Sersic(**light)
    mp = ag.mp.SersicApertureMass(**light, mass_ap=2.0, theta_ap=1.4)
    lmp = ag.lmp.SersicApertureMass(**light, mass_ap=2.0, theta_ap=1.4)

    assert lmp.image_2d_from(grid=grid) == pytest.approx(
        lp.image_2d_from(grid=grid).array, 1.0e-12
    )
    assert lmp.convergence_2d_from(grid=grid) == pytest.approx(
        mp.convergence_2d_from(grid=grid).array, 1.0e-12
    )
    assert lmp.deflections_yx_2d_from(grid=grid) == pytest.approx(
        mp.deflections_yx_2d_from(grid=grid).array, 1.0e-12
    )


def test__sersic_aperture_mass__model_has_the_free_intensity_of_the_light_profile():
    model = af.Model(ag.lmp.SersicApertureMass)

    intensity = af.Model(ag.lp.Sersic).intensity

    assert isinstance(model.intensity, af.LogUniformPrior)
    assert model.intensity.lower_limit == intensity.lower_limit
    assert model.intensity.upper_limit == intensity.upper_limit
    assert model.theta_ap == 1.0
    assert model.prior_count == 8


LINEAR_NAMES = [
    "Gaussian",
    "GaussianGradient",
    "Sersic",
    "SersicSph",
    "SersicGradient",
    "SersicCore",
    "Exponential",
    "DevVaucouleurs",
]

MASS_FUNCS = ["deflections_yx_2d_from", "convergence_2d_from", "potential_2d_from"]


@pytest.mark.parametrize("name", LINEAR_NAMES)
@pytest.mark.parametrize("solved_intensity", [3.0, 0.0])
def test__lmp_linear__result_keeps_the_mass_of_the_fit(name, solved_intensity):
    """
    A fit computes the mass from the `intensity` a linear light and mass profile is given and solves for the
    intensity of its light. The profile made for the result used the solved intensity for both, so its mass was not
    the mass that was fitted.
    """
    linear = getattr(ag.lmp_linear, name)(intensity=0.7)
    fitted = getattr(ag.lmp, name)(intensity=0.7)

    result = linear.lp_instance_from(
        linear_light_profile_intensity_dict={linear: solved_intensity}
    )
    loaded = from_dict(json.loads(json.dumps(to_dict(result))))

    for profile in (result, loaded):
        assert type(profile) is getattr(ag.lmp, name)
        assert profile.intensity == solved_intensity
        assert profile.image_2d_from(grid=grid).array == pytest.approx(
            fitted.image_2d_from(grid=grid).array * solved_intensity / 0.7, rel=1e-12
        )

    for func in MASS_FUNCS:
        expected = getattr(fitted, func)(grid=grid).array

        assert np.any(expected != 0.0)
        for profile in (linear, result, loaded):
            assert (getattr(profile, func)(grid=grid).array == expected).all()


def test__lmp_linear__deflections_memo_separates_masses_with_the_same_solved_intensity():
    memo_grid = ag.Grid2D.uniform(shape_native=(5, 5), pixel_scales=0.3)

    deflections = []
    for intensity in (0.7, 1.4):
        linear = ag.lmp_linear.Gaussian(ell_comps=(0.1, 0.0), intensity=intensity)
        profile = linear.lp_instance_from(
            linear_light_profile_intensity_dict={linear: 3.0}
        )
        deflections.append(
            ag.Galaxy(redshift=0.5, bulge=profile)
            .deflections_yx_2d_from(grid=memo_grid)
            .array
        )

    assert deflections[1] == pytest.approx(2.0 * deflections[0], rel=1e-12)


def test__lmp__dict_is_unchanged_without_a_mass_intensity():
    assert "attributes" not in to_dict(ag.lmp.Sersic())


@pytest.mark.parametrize("cls", [ag.lmp.Chameleon, ag.lmp.ChameleonSph])
def test__chameleon__defaults_give_positive_light_and_mass(cls):
    """The profile is a difference of two cores, positive only if core_radius_1 > core_radius_0."""
    profile = cls()
    grid = ag.Grid2DIrregular([(0.0, 0.01), (0.0, 1.0), (3.0, 4.0)])

    assert (profile.image_2d_from(grid=grid).array > 0.0).all()
    assert (profile.convergence_2d_from(grid=grid).array > 0.0).all()
