import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ellipk

import autofit as af
import autogalaxy as ag
from autogalaxy.profiles.mass.aperture import ring_mass_and_convergence_from


def _isothermal(radius, offset, einstein_radius=1.6):
    """
    The mass inside and the mean convergence on a circle whose centre is `offset` from the
    centre of an isothermal sphere, kappa = einstein_radius / (2 r).
    """

    def convergence_from(r):
        return (
            einstein_radius
            * ellipk(4.0 * r * offset / (r + offset) ** 2)
            / (np.pi * (r + offset))
        )

    mass = sum(
        quad(
            lambda r: 2.0 * np.pi * r * convergence_from(r),
            lower,
            upper,
            epsabs=0.0,
            epsrel=1.0e-10,
            limit=200,
        )[0]
        for lower, upper in ((0.0, offset), (offset, radius))
    )

    return mass, convergence_from(radius)


def _power_law(radius, mp):
    """
    The mass inside and the mean convergence on a circle about the centre of an elliptical
    power law, whose convergence is a power of the radius times a function of the angle.
    """
    angles = 2.0 * np.pi * np.arange(400) / 400
    grid = ag.Grid2DIrregular(
        np.stack((np.sin(angles), np.cos(angles)), axis=-1) * radius
        + np.array(mp.centre)
    )
    convergence = np.mean(mp.convergence_2d_from(grid=grid).array)

    return 2.0 * np.pi * radius**2 * convergence / (3.0 - mp.slope), convergence


@pytest.mark.parametrize("radius", [0.7, 1.6, 3.0])
def test__ring_mass_and_convergence_from__isothermal__circle_off_the_mass_centre(
    radius,
):
    mp = ag.mp.IsothermalSph(centre=(0.3, -0.2), einstein_radius=1.6)

    mass, convergence = ring_mass_and_convergence_from(
        mass_obj=mp, radius=radius, centre=(0.3, -0.2)
    )
    assert mass == pytest.approx(np.pi * 1.6 * radius, rel=1.0e-10)
    assert convergence == pytest.approx(0.5 * 1.6 / radius, rel=1.0e-10)

    mass, convergence = ring_mass_and_convergence_from(
        mass_obj=mp, radius=radius, centre=(0.3, 0.0)
    )
    mass_true, convergence_true = _isothermal(radius=radius, offset=0.2)
    assert mass == pytest.approx(mass_true, rel=1.0e-8)
    assert convergence == pytest.approx(convergence_true, rel=1.0e-5)


@pytest.mark.parametrize("slope", [1.7, 2.0, 2.3])
def test__ring_mass_and_convergence_from__elliptical_power_law(slope):
    mp = ag.mp.PowerLaw(
        centre=(0.3, -0.2), ell_comps=(0.15, 0.1), einstein_radius=1.6, slope=slope
    )

    mass, convergence = ring_mass_and_convergence_from(
        mass_obj=mp, radius=1.2, centre=mp.centre
    )
    mass_true, convergence_true = _power_law(radius=1.2, mp=mp)

    assert mass == pytest.approx(mass_true, rel=1.0e-8)
    assert convergence == pytest.approx(convergence_true, rel=1.0e-5)


def test__ring_mass_and_convergence_from__one_deflection_call():
    class Counter(ag.mp.IsothermalSph):
        shapes = []

        def deflections_yx_2d_from(self, grid, xp=np, **kwargs):
            self.shapes.append(grid.shape)
            return super().deflections_yx_2d_from(grid=grid, xp=xp, **kwargs)

    ring_mass_and_convergence_from(mass_obj=Counter(), radius=1.0)

    assert Counter.shapes == [(192, 2)]


def test__ring_mass_and_convergence_from__galaxy_is_the_sum_of_its_profiles():
    profiles = {
        "bulge": ag.mp.IsothermalSph(centre=(0.1, 0.0), einstein_radius=1.0),
        "halo": ag.mp.NFWSph(kappa_s=0.1, scale_radius=10.0),
    }
    galaxy = ag.Galaxy(redshift=0.5, **profiles)

    total = ring_mass_and_convergence_from(mass_obj=galaxy, radius=1.2)
    parts = [
        ring_mass_and_convergence_from(mass_obj=mp, radius=1.2)
        for mp in profiles.values()
    ]

    assert np.array(total) == pytest.approx(np.sum(parts, axis=0), rel=1.0e-10)


def test__ring_mass_and_convergence_from__jax_jit_and_grad_with_centre_traced():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    def ring_from(params, xp=jnp):
        mp = ag.mp.PowerLaw(
            centre=(params[0], params[1]),
            ell_comps=(0.15, 0.1),
            einstein_radius=params[2],
            slope=params[3],
        )
        return xp.stack(
            ring_mass_and_convergence_from(
                mass_obj=mp, radius=1.2, centre=(params[0] + 0.1, params[1]), xp=xp
            )
        )

    params = np.array([0.3, -0.2, 1.6, 2.1])

    assert np.asarray(jax.jit(ring_from)(jnp.array(params))) == pytest.approx(
        ring_from(params, xp=np), rel=1.0e-8
    )
    assert np.isfinite(jax.jit(jax.jacrev(ring_from))(jnp.array(params))).all()


def test__stars_and_dark_matter_model__encloses_the_total_aperture_mass():
    m_ap = af.UniformPrior(lower_limit=0.0, upper_limit=20.0)
    f_dm = af.UniformPrior(lower_limit=0.0, upper_limit=1.0)

    stars = af.Model(ag.mp.SersicApertureMass, mass_ap=(1.0 - f_dm) * m_ap)
    halo = af.Model(ag.mp.gNFWApertureMassSph, mass_ap=f_dm * m_ap)

    stars.theta_ap = 1.4
    halo.theta_ap = 1.4
    halo.centre = stars.centre

    model = af.Collection(
        galaxies=af.Collection(
            lens=af.Model(ag.Galaxy, redshift=0.5, stars=stars, halo=halo)
        )
    )

    # centre (2), stars: ell_comps (2), effective_radius, sersic_index, halo: inner_slope,
    # scale_radius, and m_ap and f_dm.
    assert model.prior_count == 10

    values = {
        m_ap: 7.0,
        f_dm: 0.3,
        stars.centre.centre_0: 0.1,
        stars.centre.centre_1: -0.05,
        stars.ell_comps.ell_comps_0: 0.1,
        stars.ell_comps.ell_comps_1: 0.15,
        stars.effective_radius: 1.1,
        stars.sersic_index: 3.5,
        halo.inner_slope: 1.4,
        halo.scale_radius: 12.0,
    }
    instance = model.instance_from_vector(
        [values[prior] for prior in model.priors_ordered_by_id]
    )
    lens = instance.galaxies.lens

    assert lens.stars.mass_ap == pytest.approx(4.9, rel=1.0e-12)
    assert lens.halo.mass_ap == pytest.approx(2.1, rel=1.0e-12)

    mass, _ = ring_mass_and_convergence_from(
        mass_obj=lens, radius=1.4, centre=lens.stars.centre
    )

    # The deflections of the stars are a fit by cored steep ellipsoids, accurate to ~1e-7.
    assert mass == pytest.approx(7.0, rel=1.0e-6)
