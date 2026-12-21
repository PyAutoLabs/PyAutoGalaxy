import numpy as np
import pytest

import autogalaxy as ag


@pytest.fixture(name="grid_aperture")
def make_grid_aperture():
    # 0.05" pixels, extent +/- 2.6" so a 2.5" aperture about the origin fits.
    return ag.Grid2D.uniform(shape_native=(104, 104), pixel_scales=0.05)


def _nfw_sph_mass_within_circle(kappa_s, scale_radius, radius):
    # Closed-form projected mass of a spherical NFW inside x = R / r_s < 1
    # (Bartelmann 1996), in the convergence units of `ag.mp.NFWSph`.
    x = radius / scale_radius
    h = np.log(x / 2.0) + np.arccosh(1.0 / x) / np.sqrt(1.0 - x**2)
    return 4.0 * np.pi * kappa_s * scale_radius**2 * h


@pytest.mark.parametrize("radius", [1.0, 2.5])
def test__mass_angular_within_circle_via_grid_from__isothermal__matches_quadrature(
    grid_aperture, radius
):
    mass = ag.mp.Isothermal(centre=(0.0, 0.0), einstein_radius=1.0)

    mass_via_grid = ag.mass_angular_within_circle_via_grid_from(
        mass_obj=mass, radius=radius, centre=(0.0, 0.0), grid=grid_aperture
    )

    assert mass_via_grid == pytest.approx(
        mass.mass_angular_within_circle_from(radius=radius), rel=1.0e-3
    )
    assert mass_via_grid == pytest.approx(np.pi * radius, rel=1.0e-3)


@pytest.mark.parametrize("radius", [1.0, 2.5])
def test__mass_angular_within_circle_via_grid_from__nfw_sph__matches_closed_form(
    grid_aperture, radius
):
    # `NFWSph.mass_angular_within_circle_from` currently fails inside `scipy.integrate.quad`
    # (its `convergence_func` returns a length-1 array, not a scalar), so the oracle is the
    # closed-form NFW enclosed mass that this quadrature would integrate to.
    mass = ag.mp.NFWSph(centre=(0.0, 0.0), kappa_s=0.2, scale_radius=5.0)

    mass_via_grid = ag.mass_angular_within_circle_via_grid_from(
        mass_obj=mass, radius=radius, centre=(0.0, 0.0), grid=grid_aperture
    )

    assert mass_via_grid == pytest.approx(
        _nfw_sph_mass_within_circle(kappa_s=0.2, scale_radius=5.0, radius=radius),
        rel=1.0e-3,
    )


@pytest.mark.parametrize("radius", [0.5, 1.0])
def test__mass_angular_within_circle_via_grid_from__gaussian__matches_closed_form(
    grid_aperture, radius
):
    intensity, sigma, mass_to_light_ratio = 0.7, 0.5, 2.3

    mass = ag.lmp.Gaussian(
        centre=(0.0, 0.0),
        ell_comps=(0.0, 0.0),
        intensity=intensity,
        sigma=sigma,
        mass_to_light_ratio=mass_to_light_ratio,
    )

    mass_via_grid = ag.mass_angular_within_circle_via_grid_from(
        mass_obj=mass, radius=radius, centre=(0.0, 0.0), grid=grid_aperture
    )

    # Note: the profile's axis ratio is floored at 0.9999, which alone puts the exactly circular
    # closed form ~1e-4 away at large R / sigma; these radii keep that well inside the tolerance.
    closed_form = (
        2.0
        * np.pi
        * mass_to_light_ratio
        * intensity
        * sigma**2
        * (1.0 - np.exp(-(radius**2) / (2.0 * sigma**2)))
    )

    assert mass_via_grid == pytest.approx(closed_form, rel=1.0e-4)


def test__mass_angular_within_circle_via_grid_from__off_centre_aperture(grid_aperture):
    mass = ag.mp.Isothermal(centre=(0.3, -0.2), einstein_radius=1.0)

    mass_via_grid = ag.mass_angular_within_circle_via_grid_from(
        mass_obj=mass, radius=1.0, centre=(0.3, -0.2), grid=grid_aperture
    )

    assert mass_via_grid == pytest.approx(np.pi, rel=1.0e-3)


def test__mass_angular_within_circle_via_grid_from__basis__equals_sum_of_members(
    grid_aperture,
):
    gaussian_0 = ag.lmp.Gaussian(
        centre=(0.0, 0.0),
        ell_comps=(0.1, 0.05),
        intensity=1.0,
        sigma=0.3,
        mass_to_light_ratio=2.0,
    )
    gaussian_1 = ag.lmp.Gaussian(
        centre=(0.0, 0.0),
        ell_comps=(-0.05, 0.1),
        intensity=0.4,
        sigma=0.8,
        mass_to_light_ratio=2.0,
    )

    basis = ag.lp_basis.Basis(profile_list=[gaussian_0, gaussian_1])

    mass_basis = ag.mass_angular_within_circle_via_grid_from(
        mass_obj=basis, radius=1.0, centre=(0.0, 0.0), grid=grid_aperture
    )
    mass_0 = ag.mass_angular_within_circle_via_grid_from(
        mass_obj=gaussian_0, radius=1.0, centre=(0.0, 0.0), grid=grid_aperture
    )
    mass_1 = ag.mass_angular_within_circle_via_grid_from(
        mass_obj=gaussian_1, radius=1.0, centre=(0.0, 0.0), grid=grid_aperture
    )

    assert mass_basis == pytest.approx(mass_0 + mass_1, rel=1.0e-10)


def test__mass_angular_within_circle_via_grid_from__galaxy_and_galaxies__equal_profile(
    grid_aperture,
):
    mass = ag.mp.Isothermal(centre=(0.0, 0.0), einstein_radius=1.0)

    galaxy = ag.Galaxy(redshift=0.5, mass=mass)
    galaxies = ag.Galaxies(galaxies=[galaxy])

    mass_profile = ag.mass_angular_within_circle_via_grid_from(
        mass_obj=mass, radius=1.0, centre=(0.0, 0.0), grid=grid_aperture
    )
    mass_galaxy = ag.mass_angular_within_circle_via_grid_from(
        mass_obj=galaxy, radius=1.0, centre=(0.0, 0.0), grid=grid_aperture
    )
    mass_galaxies = ag.mass_angular_within_circle_via_grid_from(
        mass_obj=galaxies, radius=1.0, centre=(0.0, 0.0), grid=grid_aperture
    )

    assert mass_galaxy == pytest.approx(mass_profile, rel=1.0e-10)
    assert mass_galaxies == pytest.approx(mass_profile, rel=1.0e-10)


def test__mass_angular_within_circle_via_grid_from__circle_beyond_grid__raises(
    grid_aperture,
):
    mass = ag.mp.Isothermal(centre=(0.0, 0.0), einstein_radius=1.0)

    with pytest.raises(ValueError):
        ag.mass_angular_within_circle_via_grid_from(
            mass_obj=mass, radius=3.0, centre=(0.0, 0.0), grid=grid_aperture
        )


def _nfw_sph_mass_within_circle_any_x(kappa_s, scale_radius, radius):
    # Closed-form projected mass of a spherical NFW for any x = R / r_s (Bartelmann 1996).
    x = radius / scale_radius
    if x < 1.0:
        f = np.arccosh(1.0 / x) / np.sqrt(1.0 - x**2)
    elif x > 1.0:
        f = np.arccos(1.0 / x) / np.sqrt(x**2 - 1.0)
    else:
        f = 1.0
    return 4.0 * np.pi * kappa_s * scale_radius**2 * (np.log(x / 2.0) + f)


def test__einstein_radius_via_mean_convergence_from__isothermal_sph__matches_average_convergence_of_1_radius():
    mass = ag.mp.IsothermalSph(centre=(0.1, -0.2), einstein_radius=1.3)

    galaxy = ag.Galaxy(redshift=0.5, mass=mass)

    assert galaxy.einstein_radius_via_mean_convergence_from() == pytest.approx(
        mass.average_convergence_of_1_radius, abs=1.0e-6
    )
    assert ag.einstein_radius_via_mean_convergence_from(mass_obj=mass) == pytest.approx(
        1.3, abs=1.0e-6
    )


def test__einstein_radius_via_mean_convergence_from__nfw_sph_plus_sersic_sph__matches_scipy_reference():
    from scipy.integrate import quad
    from scipy.optimize import brentq
    from scipy.special import gammaincinv

    kappa_s, scale_radius = 0.2, 10.0
    intensity, effective_radius, sersic_index, mass_to_light_ratio = (
        1.0,
        0.8,
        3.0,
        1.5,
    )

    galaxy = ag.Galaxy(
        redshift=0.5,
        dark=ag.mp.NFWSph(
            centre=(0.0, 0.0), kappa_s=kappa_s, scale_radius=scale_radius
        ),
        bulge=ag.mp.SersicSph(
            centre=(0.0, 0.0),
            intensity=intensity,
            effective_radius=effective_radius,
            sersic_index=sersic_index,
            mass_to_light_ratio=mass_to_light_ratio,
        ),
    )

    # Independent reference: closed-form NFW enclosed mass plus a scipy quadrature of the
    # textbook Sersic convergence (exact b_n), root-solved with brentq.
    b_n = gammaincinv(2.0 * sersic_index, 0.5)

    def sersic_convergence(r):
        return (
            mass_to_light_ratio
            * intensity
            * np.exp(-b_n * ((r / effective_radius) ** (1.0 / sersic_index) - 1.0))
        )

    def mass_within(radius):
        mass_sersic = quad(
            lambda r: 2.0 * np.pi * r * sersic_convergence(r), 0.0, radius
        )[0]
        return mass_sersic + _nfw_sph_mass_within_circle_any_x(
            kappa_s=kappa_s, scale_radius=scale_radius, radius=radius
        )

    einstein_radius_reference = brentq(
        lambda radius: mass_within(radius) - np.pi * radius**2, 0.5, 10.0, xtol=1.0e-12
    )

    einstein_radius = galaxy.einstein_radius_via_mean_convergence_from()

    assert einstein_radius == pytest.approx(einstein_radius_reference, rel=1.0e-5)

    # Both components matter: the combined radius exceeds either one alone.
    assert (
        einstein_radius
        > ag.Galaxy(
            redshift=0.5, bulge=galaxy.bulge
        ).einstein_radius_via_mean_convergence_from()
    )


def test__einstein_radius_via_mean_convergence_from__grid_route_matches_quadrature():
    grid = ag.Grid2D.uniform(shape_native=(160, 160), pixel_scales=0.05)

    galaxy = ag.Galaxy(
        redshift=0.5,
        dark=ag.mp.NFWSph(centre=(0.0, 0.0), kappa_s=0.2, scale_radius=10.0),
        bulge=ag.mp.SersicSph(
            centre=(0.0, 0.0),
            intensity=1.0,
            effective_radius=0.8,
            sersic_index=3.0,
            mass_to_light_ratio=1.0,
        ),
    )

    assert galaxy.einstein_radius_via_mean_convergence_from(grid=grid) == pytest.approx(
        galaxy.einstein_radius_via_mean_convergence_from(), rel=1.0e-4
    )


def test__einstein_radius_via_mean_convergence_from__basis_is_expanded_into_members():
    gaussian_list = [
        ag.lmp.Gaussian(
            centre=(0.0, 0.0), intensity=intensity, sigma=sigma, mass_to_light_ratio=1.0
        )
        for intensity, sigma in [(8.0, 0.2), (3.0, 0.6), (1.0, 1.5)]
    ]

    galaxy_basis = ag.Galaxy(
        redshift=0.5, bulge=ag.lp_basis.Basis(profile_list=gaussian_list)
    )
    galaxy_members = ag.Galaxy(
        redshift=0.5, **{f"g{index}": g for index, g in enumerate(gaussian_list)}
    )

    assert galaxy_basis.einstein_radius_via_mean_convergence_from() == pytest.approx(
        galaxy_members.einstein_radius_via_mean_convergence_from(), rel=1.0e-10
    )


def test__einstein_radius_via_mean_convergence_from__galaxies_sum_every_galaxy():
    galaxy_0 = ag.Galaxy(
        redshift=0.5, mass=ag.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=0.6)
    )
    galaxy_1 = ag.Galaxy(
        redshift=0.5, mass=ag.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=0.7)
    )

    galaxies = ag.Galaxies(galaxies=[galaxy_0, galaxy_1, ag.Galaxy(redshift=1.0)])

    # Two concentric isothermal spheres add linearly in kappa, so theta_E = 0.6 + 0.7.
    assert galaxies.einstein_radius_via_mean_convergence_from() == pytest.approx(
        1.3, abs=1.0e-6
    )


def test__einstein_radius_via_mean_convergence_from__quadrature_refuses_unsupported_profiles():
    for galaxy in [
        ag.Galaxy(
            redshift=0.5,
            mass=ag.mp.Isothermal(
                centre=(0.0, 0.0), einstein_radius=1.0, ell_comps=(0.1, 0.0)
            ),
        ),
        ag.Galaxy(
            redshift=0.5,
            mass_0=ag.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=1.0),
            mass_1=ag.mp.IsothermalSph(centre=(0.5, 0.0), einstein_radius=0.2),
        ),
        ag.Galaxy(
            redshift=0.5,
            mass=ag.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=1.0),
            sheet=ag.mp.MassSheet(centre=(0.0, 0.0), kappa=0.1),
        ),
    ]:
        with pytest.raises(ValueError, match="grid route"):
            galaxy.einstein_radius_via_mean_convergence_from()


def test__einstein_radius_via_mean_convergence_from__grid_route__elliptical_and_mass_sheet():
    grid = ag.Grid2D.uniform(shape_native=(120, 120), pixel_scales=0.05)

    # A uniform sheet of kappa adds kappa to the mean convergence, so for an isothermal sphere
    # theta_E / (1 - kappa) is the radius where theta_E / r + kappa = 1.
    galaxy = ag.Galaxy(
        redshift=0.5,
        mass=ag.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=1.0),
        sheet=ag.mp.MassSheet(centre=(0.0, 0.0), kappa=0.2),
    )

    assert galaxy.einstein_radius_via_mean_convergence_from(grid=grid) == pytest.approx(
        1.25, rel=1.0e-3
    )

    galaxy_ell = ag.Galaxy(
        redshift=0.5,
        mass=ag.mp.Isothermal(
            centre=(0.0, 0.0), einstein_radius=1.0, ell_comps=(0.1, 0.0)
        ),
    )

    einstein_radius = galaxy_ell.einstein_radius_via_mean_convergence_from(grid=grid)

    # The circle has mean convergence one, so its radius lies between the lens's axes.
    axis_ratio = ag.convert.axis_ratio_from(ell_comps=(0.1, 0.0))
    assert np.sqrt(axis_ratio) * 0.9 < einstein_radius < 1.0 / np.sqrt(axis_ratio)


def test__einstein_radius_via_mean_convergence_from__sub_critical_or_no_mass__raises():
    with pytest.raises(ValueError, match="sub-critical"):
        ag.Galaxy(
            redshift=0.5,
            bulge=ag.mp.SersicSph(
                centre=(0.0, 0.0),
                intensity=0.01,
                effective_radius=1.0,
                sersic_index=1.0,
                mass_to_light_ratio=1.0,
            ),
        ).einstein_radius_via_mean_convergence_from()

    with pytest.raises(ValueError, match="no mass profiles"):
        ag.Galaxies(
            galaxies=[ag.Galaxy(redshift=0.5)]
        ).einstein_radius_via_mean_convergence_from()


def test__einstein_radius_via_mean_convergence_from__external_shear_is_ignored():
    mass = ag.mp.IsothermalSph(centre=(0.1, 0.0), einstein_radius=1.0)
    shear = ag.mp.ExternalShear(gamma_1=0.05, gamma_2=0.02)

    # The shear's nominal (0, 0) centre must neither fail the concentric check nor become the
    # default centre, whichever order the profiles are given in.
    for galaxy in [
        ag.Galaxy(redshift=0.5, mass=mass, shear=shear),
        ag.Galaxy(redshift=0.5, shear=shear, mass=mass),
    ]:
        assert galaxy.einstein_radius_via_mean_convergence_from() == pytest.approx(
            1.0, abs=1.0e-6
        )

    grid = ag.Grid2D.uniform(shape_native=(120, 120), pixel_scales=0.05)

    assert ag.Galaxy(
        redshift=0.5, shear=shear, mass=mass
    ).einstein_radius_via_mean_convergence_from(grid=grid) == pytest.approx(
        1.0, rel=1.0e-3
    )


def test__einstein_radius_via_mean_convergence_from__point_mass_adds_exact_enclosed_mass():
    # A point mass alone: M = pi theta_E^2 at every radius, so theta_E is its Einstein radius.
    point = ag.Galaxy(
        redshift=0.5, smbh=ag.mp.PointMass(centre=(0.0, 0.0), einstein_radius=0.4)
    )

    assert point.einstein_radius_via_mean_convergence_from() == pytest.approx(
        0.4, abs=1.0e-6
    )

    # Point mass plus isothermal sphere: pi r theta_iso + pi theta_pm^2 = pi r^2.
    galaxy = ag.Galaxy(
        redshift=0.5,
        mass=ag.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=1.0),
        smbh=ag.mp.PointMass(centre=(0.0, 0.0), einstein_radius=0.4),
    )

    expected = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * 0.4**2))

    assert galaxy.einstein_radius_via_mean_convergence_from() == pytest.approx(
        expected, abs=1.0e-6
    )

    grid = ag.Grid2D.uniform(shape_native=(120, 120), pixel_scales=0.05)

    assert galaxy.einstein_radius_via_mean_convergence_from(
        grid=grid
    ) == pytest.approx(expected, rel=1.0e-3)


def test__einstein_radius_via_mean_convergence_from__grid_route__radius_below_one_pixel__raises():
    grid = ag.Grid2D.uniform(shape_native=(40, 40), pixel_scales=0.05)

    galaxy = ag.Galaxy(
        redshift=0.5, mass=ag.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=0.02)
    )

    with pytest.raises(ValueError, match="smaller than one pixel"):
        galaxy.einstein_radius_via_mean_convergence_from(grid=grid)


def test__einstein_radius_via_mean_convergence_from__external_potential_routes_agree():
    grid = ag.Grid2D.uniform(shape_native=(120, 120), pixel_scales=0.05)

    for potential_centre in [(0.0, 0.0), (0.0, 0.5), (0.3, -0.2)]:
        galaxy = ag.Galaxy(
            redshift=0.5,
            potential=ag.mp.ExternalPotential(
                centre=potential_centre, tau_1=0.2, tau_2=0.1
            ),
            mass=ag.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=1.0),
        )

        # The linear convergence tau_1 x + tau_2 y has mean equal to its value at the circle
        # centre, kappa_0, so theta_E / r + kappa_0 = 1 gives theta_E / (1 - kappa_0).
        kappa_0 = 0.2 * (0.0 - potential_centre[1]) + 0.1 * (0.0 - potential_centre[0])

        einstein_radius = galaxy.einstein_radius_via_mean_convergence_from()

        assert einstein_radius == pytest.approx(1.0 / (1.0 - kappa_0), abs=1.0e-6)
        assert galaxy.einstein_radius_via_mean_convergence_from(
            grid=grid
        ) == pytest.approx(einstein_radius, rel=1.0e-3)


def test__einstein_radius_via_mean_convergence_from__smbh_binary_adds_both_point_masses():
    binary = ag.mp.SMBHBinary(
        centre=(0.0, 0.0),
        separation=0.02,
        mass=1.0e9,
        mass_ratio=1.0,
        redshift_object=0.5,
        redshift_source=1.0,
    )

    mass_point = np.pi * (
        binary.smbh_0.einstein_radius**2 + binary.smbh_1.einstein_radius**2
    )
    # Isothermal sphere plus total point mass: pi r + mass_point = pi r^2.
    expected = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * mass_point / np.pi))

    mass = ag.mp.IsothermalSph(centre=(0.0, 0.0), einstein_radius=1.0)

    galaxy = ag.Galaxy(redshift=0.5, mass=mass, binary=binary)

    grid = ag.Grid2D.uniform(shape_native=(120, 120), pixel_scales=0.05)

    assert galaxy.einstein_radius_via_mean_convergence_from(
        grid=grid
    ) == pytest.approx(expected, rel=1.0e-3)
    assert expected > 1.0 + 1.0e-3

    # Its black holes sit off the circle centre, so quadrature refuses it with a ValueError.
    with pytest.raises(ValueError, match="grid route"):
        galaxy.einstein_radius_via_mean_convergence_from()
