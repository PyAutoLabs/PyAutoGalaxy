import numpy as np
import pytest

import autogalaxy as ag


def test__coord_function_f__from__r_less_than_1():
    mp = ag.mp.NFWTruncatedSph(
        centre=(0.0, 0.0), kappa_s=2.0, scale_radius=10.0, truncation_radius=3.0
    )

    coord_f = mp.coord_func_f(grid_radius=np.array([0.5, 1.0 / 3.0]))

    assert coord_f == pytest.approx([1.52069, 1.86967], 1.0e-4)


def test__coord_function_f__from__r_equals_1():
    mp = ag.mp.NFWTruncatedSph(
        centre=(0.0, 0.0), kappa_s=2.0, scale_radius=10.0, truncation_radius=3.0
    )

    coord_f = mp.coord_func_f(grid_radius=np.array([1.0, 1.0]))

    assert (coord_f == np.array([1.0, 1.0])).all()


# fmt: off
# coord_func, truncation_radius, grid_radius, expected
@pytest.mark.parametrize(
    "coord_func, truncation_radius, grid_radius, expected",
    [
        ("coord_func_f", 3.0, [2.0, 3.0], np.array([0.604599, 0.435209])),
        ("coord_func_g", 3.0, [2.0, 3.0], np.array([0.13180, 0.070598])),
        ("coord_func_g", 3.0, [0.5, 1.0 / 3.0], np.array([0.69425, 0.97838])),
        ("coord_func_g", 3.0, [1.0, 1.0], np.real(np.array([1.0 / 3.0, 1.0 / 3.0]))),
        ("coord_func_h", 3.0, [0.5, 3.0], np.array([0.134395, 0.840674])),
        ("coord_func_k", 2.0, [2.0, 3.0], np.array([-0.09983408, -0.06661738])),
        ("coord_func_k", 4.0, [2.0, 3.0], np.array([-0.19869011, -0.1329414])),
        ("coord_func_l", 2.0, [2.0, 2.0], np.array([0.00080191, 0.00080191])),
        ("coord_func_l", 3.0, [2.0, 2.0], np.array([0.00178711, 0.00178711])),
        ("coord_func_l", 3.0, [3.0, 3.0], np.array([0.00044044, 0.00044044])),
        ("coord_func_m", 2.0, [2.0, 2.0], np.array([0.0398826, 0.0398826])),
        ("coord_func_m", 3.0, [2.0, 2.0], np.array([0.06726646, 0.06726646])),
        ("coord_func_m", 3.0, [3.0, 3.0], np.array([0.06946888, 0.06946888])),
    ],
    ids=[
        "f__r_greater_than_1", "g__r_greater_than_1", "g__r_less_than_1", "g__r_equals_1", "h",
        "k__truncation_radius_2", "k__truncation_radius_4",
        "l__grid_radius_2_truncation_2", "l__grid_radius_2_truncation_3", "l__grid_radius_3_truncation_3",
        "m__grid_radius_2_truncation_2", "m__grid_radius_2_truncation_3", "m__grid_radius_3_truncation_3",
    ],
)
# fmt: on
def test__coord_function__from(coord_func, truncation_radius, grid_radius, expected):
    mp = ag.mp.NFWTruncatedSph(
        centre=(0.0, 0.0),
        kappa_s=2.0,
        scale_radius=10.0,
        truncation_radius=truncation_radius,
    )

    coord = getattr(mp, coord_func)(grid_radius=np.array(grid_radius))

    assert coord == pytest.approx(expected, 1.0e-4)


# When converting to kpc, the critical convergence is divided by kpc_per_arcsec**2.0 = 2.0**2.0
# The scale radius also becomes scale_radius*kpc_per_arcsec = 2.0 (arcsec_per_kpc_05 row)
#
# arcsec_per_kpc, kpc_per_arcsec, critical_surface_density, expected
@pytest.mark.parametrize(
    "arcsec_per_kpc, kpc_per_arcsec, critical_surface_density, expected",
    [
        (0.5, 2.0, 2.0, 0.5 / 2.0),
        (0.25, 4.0, 2.0, 0.5 / 4.0),
        (0.25, 4.0, 4.0, 0.25 / 4.0),
    ],
    ids=["arcsec_per_kpc_05", "arcsec_per_kpc_025", "critical_surface_density_4"],
)
def test__rho_at_scale_radius(
    arcsec_per_kpc, kpc_per_arcsec, critical_surface_density, expected
):
    cosmology = ag.m.MockCosmology(
        arcsec_per_kpc=arcsec_per_kpc,
        kpc_per_arcsec=kpc_per_arcsec,
        critical_surface_density=critical_surface_density,
    )

    mp = ag.mp.NFWSph(centre=(0.0, 0.0), kappa_s=1.0, scale_radius=1.0)

    rho = mp.rho_at_scale_radius_solar_mass_per_kpc3(
        redshift_object=0.5, redshift_source=1.0, cosmology=cosmology
    )
    assert rho == pytest.approx(expected, 1e-3)


# kappa_s, scale_radius, expected
@pytest.mark.parametrize(
    "kappa_s, scale_radius, expected",
    [
        (1.0, 1.0, 1.0),
        (3.0, 1.0, 3.0),
        (1.0, 4.0, 0.25),
    ],
    ids=["kappa_s_1", "kappa_s_3", "scale_radius_4"],
)
def test__delta_concentration(kappa_s, scale_radius, expected):
    mp = ag.mp.NFWSph(centre=(0.0, 0.0), kappa_s=kappa_s, scale_radius=scale_radius)

    cosmology = ag.m.MockCosmology(
        arcsec_per_kpc=1.0,
        kpc_per_arcsec=1.0,
        critical_surface_density=1.0,
        cosmic_average_density=1.0,
    )

    delta_concentration = mp.delta_concentration(
        redshift_object=0.5, redshift_source=1.0, cosmology=cosmology
    )
    assert delta_concentration == pytest.approx(expected, 1e-3)


def test__solve_concentration():
    cosmology = ag.m.MockCosmology(
        arcsec_per_kpc=1.0,
        kpc_per_arcsec=1.0,
        critical_surface_density=1.0,
        cosmic_average_density=1.0,
    )

    mp = ag.mp.NFWSph(centre=(0.0, 0.0), kappa_s=1.0, scale_radius=1.0)

    concentration = mp.concentration(
        redshift_profile=0.5, redshift_source=1.0, cosmology=cosmology
    )

    assert concentration == pytest.approx(0.0074263, 1.0e-4)


def test__radius_at_200__different_length_units_include_conversions():
    mp = ag.mp.NFWSph(centre=(0.0, 0.0), kappa_s=1.0, scale_radius=1.0)

    cosmology = ag.m.MockCosmology(arcsec_per_kpc=0.2, kpc_per_arcsec=5.0)

    concentration = mp.concentration(
        cosmology=cosmology, redshift_profile=0.5, redshift_source=1.0
    )

    radius_200 = mp.radius_at_200(
        redshift_object=0.5, redshift_source=1.0, cosmology=cosmology
    )

    assert radius_200 == concentration * 1.0


def test__mass_at_200__unit_conversions_work():
    mp = ag.mp.NFWSph(centre=(0.0, 0.0), kappa_s=1.0, scale_radius=1.0)

    cosmology = ag.m.MockCosmology(
        arcsec_per_kpc=1.0,
        kpc_per_arcsec=1.0,
        critical_surface_density=1.0,
        cosmic_average_density=1.0,
    )

    radius_at_200 = mp.radius_at_200(
        redshift_object=0.5, redshift_source=1.0, cosmology=cosmology
    )

    mass_at_200 = mp.mass_at_200_solar_masses(
        cosmology=cosmology, redshift_object=0.5, redshift_source=1.0
    )

    mass_calc = (
        200.0
        * ((4.0 / 3.0) * np.pi)
        * cosmology.cosmic_average_density
        * (radius_at_200**3.0)
    )
    assert mass_at_200 == pytest.approx(mass_calc, 1.0e-5)


# fmt: off
# density, rho, delta_concentration, concentration, radius_at_200, mass_at_200, total_mass
@pytest.mark.parametrize(
    "density, rho_expected, delta_concentration_expected, concentration_expected, radius_at_200_expected, mass_at_200_expected, total_mass_expected",
    [
        ("local", 29161077.6138, 214430.445767, 18.694005966122, 93.4700298306, 27664107754813.824, 7328007465285.967),
        ("profile", 29161077.6138651, 110450.279912950, 14.3904385787937, 71.9521928939688, 24499163428482.89, 7328007465286.096),
    ],
    ids=["local_density", "profile_density"],
)
# fmt: on
def test__values_of_quantities_for_real_cosmology(
    density,
    rho_expected,
    delta_concentration_expected,
    concentration_expected,
    radius_at_200_expected,
    mass_at_200_expected,
    total_mass_expected,
):

    from autogalaxy.cosmology.model import FlatLambdaCDM

    cosmology = FlatLambdaCDM(H0=70.0, Om0=0.3, m_nu=[0.06, 0.06, 0.06])

    mp = ag.mp.NFWTruncatedSph(kappa_s=0.5, scale_radius=5.0, truncation_radius=10.0)

    rho = mp.rho_at_scale_radius_solar_mass_per_kpc3(
        redshift_object=0.6, redshift_source=2.5, cosmology=cosmology
    )

    delta_concentration = mp.delta_concentration(
        redshift_object=0.6,
        redshift_source=2.5,
        redshift_of_cosmic_average_density=density,
        cosmology=cosmology,
    )

    concentration = mp.concentration(
        redshift_profile=0.6,
        redshift_source=2.5,
        redshift_of_cosmic_average_density=density,
        cosmology=cosmology,
    )

    radius_at_200 = mp.radius_at_200(
        redshift_object=0.6,
        redshift_source=2.5,
        redshift_of_cosmic_average_density=density,
        cosmology=cosmology,
    )

    mass_at_200 = mp.mass_at_200_solar_masses(
        redshift_object=0.6,
        redshift_source=2.5,
        redshift_of_cosmic_average_density=density,
        cosmology=cosmology,
    )

    total_mass = mp.total_mass_solar_masses(
        redshift_profile=0.6,
        redshift_source=2.5,
        redshift_of_cosmic_average_density=density,
        cosmology=cosmology,
    )

    assert rho == pytest.approx(rho_expected, rel=1e-4)
    assert delta_concentration == pytest.approx(delta_concentration_expected, 1.0e-4)
    assert concentration == pytest.approx(concentration_expected, 1.0e-4)
    assert radius_at_200 == pytest.approx(radius_at_200_expected, 1.0e-4)
    assert mass_at_200 == pytest.approx(mass_at_200_expected, 1.0e-4)
    assert total_mass == pytest.approx(total_mass_expected, 1.0e-4)
