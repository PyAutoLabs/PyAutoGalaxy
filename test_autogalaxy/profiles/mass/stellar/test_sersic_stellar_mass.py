import numpy as np
import pytest

import autogalaxy as ag
from autogalaxy.profiles.mass.dark import mcr_util

REDSHIFTS = {"redshift_object": 0.5, "redshift_source": 1.0}


def mass_from_convergence(profile):
    """
    The mass of a profile in solar masses, its convergence integrated over the plane.
    """
    angles = (np.arange(64) + 0.5) * 2.0 * np.pi / 64
    log_radii = np.linspace(-16.0, 9.0, 8000)
    radii = np.exp(log_radii)

    grid = ag.Grid2DIrregular(
        np.stack(
            [
                np.outer(radii, np.sin(angles)).ravel(),
                np.outer(radii, np.cos(angles)).ravel(),
            ],
            axis=1,
        )
    )
    convergence = np.asarray(profile.convergence_2d_from(grid).array)
    convergence = convergence.reshape(len(radii), -1).mean(axis=1)

    return np.trapezoid(
        2.0 * np.pi * radii**2 * convergence, log_radii
    ) * mcr_util.critical_surface_density_arcsec2_from(**REDSHIFTS)


@pytest.mark.parametrize("use_jax", [False, True])
@pytest.mark.parametrize("ell_comps", [(0.0, 0.0), (0.2, 0.1)])
@pytest.mark.parametrize("sersic_index", [1.0, 2.5, 4.0, 6.0])
def test__convergence_integrates_to_stellar_mass(sersic_index, ell_comps, use_jax):
    convert = float

    if use_jax:
        convert = pytest.importorskip("jax.numpy").asarray

    profile = ag.mp.SersicStellarMass(
        ell_comps=ell_comps,
        effective_radius=convert(0.8),
        sersic_index=convert(sersic_index),
        stellar_mass=convert(3.0e11),
        **REDSHIFTS,
    )
    standard = ag.mp.Sersic(
        ell_comps=ell_comps,
        intensity=1.0,
        effective_radius=0.8,
        sersic_index=sersic_index,
        mass_to_light_ratio=float(profile.mass_to_light_ratio),
    )

    assert mass_from_convergence(standard) == pytest.approx(3.0e11, rel=1e-8)
    assert standard.stellar_mass_solar_masses(**REDSHIFTS) == pytest.approx(
        3.0e11, rel=1e-12
    )


def test__intensity_does_not_change_the_mass():
    grid = ag.Grid2DIrregular([(0.3, 0.5), (1.0, 0.4)])

    faint = ag.lmp.SersicStellarMass(intensity=0.1, stellar_mass=1.0e11)
    bright = ag.lmp.SersicStellarMass(intensity=10.0, stellar_mass=1.0e11)

    assert faint.convergence_2d_from(grid).array == pytest.approx(
        bright.convergence_2d_from(grid).array, rel=1e-12
    )
    assert bright.image_2d_from(grid).array == pytest.approx(
        100.0 * faint.image_2d_from(grid).array, rel=1e-12
    )


def test__gradient_matches_finite_differences():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    def ratio_from(vector):
        return jnp.log(
            ag.mp.SersicStellarMass(
                stellar_mass=10.0 ** vector[0],
                effective_radius=vector[1],
                sersic_index=vector[2],
            ).mass_to_light_ratio
        )

    vector = jnp.asarray([11.0, 0.8, 3.0])
    step = 1.0e-5

    differences = [
        (ratio_from(vector.at[i].add(step)) - ratio_from(vector.at[i].add(-step)))
        / (2.0 * step)
        for i in range(3)
    ]

    assert np.asarray(jax.grad(ratio_from)(vector)) == pytest.approx(
        np.asarray(differences), abs=1e-6
    )


def test__cored_sersic_has_no_total_stellar_mass():
    with pytest.raises(NotImplementedError):
        ag.mp.SersicCore().stellar_mass_solar_masses(**REDSHIFTS)
