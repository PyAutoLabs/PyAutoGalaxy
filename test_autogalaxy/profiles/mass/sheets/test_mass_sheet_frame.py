import numpy as np
import pytest

import autofit as af
import autogalaxy as ag
from autogalaxy import exc
from autonerves.dictable import from_dict, from_json, output_to_json, to_dict

CENTRE = (0.03, -0.02)

grid = ag.Grid2DIrregular([[0.3, 1.1], [-0.9, 0.4], [1.2, -0.7], [0.05, -1.4]])


def _jax():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    return jax, jax.numpy


def _stars_and_halo(mass_offset=0.15, halo="sph"):
    f_dm = 0.6

    halo_kwargs = dict(
        centre=CENTRE, mass_ap=f_dm, inner_slope=1.5, scale_radius=10.0, theta_ap=1.2
    )

    return ag.mp.MassSheetFrame(
        profile_list=[
            ag.mp.SersicApertureMass(
                centre=CENTRE,
                ell_comps=(0.05, 0.11),
                effective_radius=1.1,
                sersic_index=3.5,
                mass_ap=1.0 - f_dm,
                theta_ap=1.2,
            ),
            (
                ag.mp.gNFWApertureMassSph(**halo_kwargs)
                if halo == "sph"
                else ag.mp.gNFWApertureMass(ell_comps=(-0.1, 0.05), **halo_kwargs)
            ),
        ],
        mass_offset=mass_offset,
        theta_ap=1.2,
    )


def _stars_and_elliptical_halo(mass_offset=0.15):
    return _stars_and_halo(mass_offset=mass_offset, halo="ell")


def _power_law(mass_offset=0.1, einstein_radius=1.0, slope=2.1):
    return ag.mp.MassSheetFrame(
        profile_list=[
            ag.mp.PowerLaw(
                centre=CENTRE,
                ell_comps=(0.12, -0.2),
                einstein_radius=einstein_radius,
                slope=slope,
            )
        ],
        mass_offset=mass_offset,
        theta_ap=1.25,
    )


all_frames = pytest.mark.parametrize(
    "frame_from", [_stars_and_halo, _stars_and_elliptical_halo, _power_law]
)
# The convergence of the existing gNFW profiles matches their deflections only to about 1e-4, so a
# test of a convergence takes this tolerance. Tests of the deflections do not need it.
all_frames_and_convergence_tolerance = pytest.mark.parametrize(
    "frame_from, tolerance",
    [
        (_stars_and_halo, 2.0e-4),
        (_stars_and_elliptical_halo, 2.0e-4),
        (_power_law, 1.0e-6),
    ],
)
both_backends = pytest.mark.parametrize("backend", ["numpy", "jax"])


def _xp_from(backend):
    return np if backend == "numpy" else _jax()[1]


def _deflections_from(mp, xp=np, points=grid):
    points = ag.Grid2DIrregular(xp.asarray(points.array), xp=xp)
    return np.asarray(mp.deflections_yx_2d_from(grid=points, xp=xp).array)


def _ring_and_disc_convergence_from(mp, radius):
    """
    The mean of the profile's `convergence_2d_from` on a circle about its centre, and inside it
    by a quadrature in polar coordinates.
    """
    nodes, weights = np.polynomial.legendre.leggauss(80)
    nodes = 0.5 * (nodes + 1.0)
    # r = radius u^4 is smooth enough at the cusp, and r dr = 4 radius^2 u^7 du.
    radii = np.append(radius * nodes**4, radius)

    angles = 2.0 * np.pi * np.arange(128) / 128
    directions = np.stack((np.sin(angles), np.cos(angles)), axis=-1)
    points = np.array(mp.centre) + radii[:, None, None] * directions[None]

    convergence = mp.convergence_2d_from(
        grid=ag.Grid2DIrregular(points.reshape(-1, 2))
    ).array.reshape(-1, 128)
    convergence = np.mean(convergence, axis=1)

    return convergence[-1], np.sum(4.0 * weights * nodes**7 * convergence[:-1])


def _ring_and_disc_convergence_via_deflections_from(mp, radius):
    """
    As above, from the flux of the deflections through circles. The flux through a circle is twice
    the integral of the convergence inside it, and its derivative gives the convergence on it.
    """
    angles = 2.0 * np.pi * np.arange(256) / 256
    directions = np.stack((np.sin(angles), np.cos(angles)), axis=-1)

    def mass_from(r):
        points = ag.Grid2DIrregular(np.array(mp.centre) + r * directions)
        normal = np.sum(_deflections_from(mp, points=points) * directions, axis=1)
        return np.pi * r * np.mean(normal)

    # A fourth-order central difference.
    step = 0.01 * radius
    derivative = (
        8.0 * (mass_from(radius + step) - mass_from(radius - step))
        - (mass_from(radius + 2.0 * step) - mass_from(radius - 2.0 * step))
    ) / (12.0 * step)

    return derivative / (2.0 * np.pi * radius), mass_from(radius) / (np.pi * radius**2)


def _gradient_from(func, step=1.0e-4):
    """
    The derivatives in y and in x of a function of the coordinates of `grid`.
    """
    return [
        (
            func(ag.Grid2DIrregular(grid.array + offset)).array
            - func(ag.Grid2DIrregular(grid.array - offset)).array
        )
        / (2.0 * step)
        for offset in (np.array([step, 0.0]), np.array([0.0, step]))
    ]


@both_backends
@all_frames
def test__source_plane_is_that_of_the_physical_lens_divided_by_lambda0(
    frame_from, backend, monkeypatch
):
    # With the memo, a JAX call on a fixed profile is evaluated by NumPy.
    monkeypatch.setenv("AUTOGALAXY_DEFLECTIONS_MEMO", "0")

    xp = _xp_from(backend)
    frame = frame_from()
    centre = np.array(CENTRE)

    lambda0, mass_scale = (
        float(value) for value in frame.lambda0_and_mass_scale_from(xp=xp)
    )

    for gamma_1, gamma_2 in ((0.0, 0.0), (0.05, -0.03)):
        shear = ag.mp.ExternalShear(gamma_1=gamma_1, gamma_2=gamma_2)
        shear_frame = ag.mp.ExternalShear(
            gamma_1=gamma_1 / lambda0, gamma_2=gamma_2 / lambda0
        )

        source_plane = (
            grid.array
            - mass_scale * sum(_deflections_from(mp, xp) for mp in frame.profile_list)
            - _deflections_from(shear, xp)
        )
        source_plane_frame = (
            grid.array
            - _deflections_from(frame, xp)
            - _deflections_from(shear_frame, xp)
        )

        assert source_plane_frame == pytest.approx(
            centre + (source_plane - centre) / lambda0, abs=1.0e-10
        )

    assert _deflections_from(frame.physical, xp) == pytest.approx(
        mass_scale * sum(_deflections_from(mp, xp) for mp in frame.profile_list),
        abs=1.0e-10,
    )


@pytest.mark.parametrize("via_deflections", [True, False])
@all_frames_and_convergence_tolerance
def test__lambda0_and_mass_scale__match_the_ring_and_aperture_of_the_profiles(
    frame_from, tolerance, via_deflections
):
    frame = frame_from()

    if via_deflections:
        tolerance = 1.0e-6
        convergence_from = _ring_and_disc_convergence_via_deflections_from
    else:
        convergence_from = _ring_and_disc_convergence_from

    ring, disc = np.sum(
        [convergence_from(mp, radius=frame.theta_ap) for mp in frame.profile_list],
        axis=0,
    )
    lambda0 = 1.0 - ring / disc
    disc_physical = 1.0 + lambda0 * frame.mass_offset

    assert frame.lambda0 == pytest.approx(lambda0, rel=tolerance)
    assert frame.mass_scale == pytest.approx(disc_physical / disc, rel=tolerance)
    assert frame.m_ap_physical == pytest.approx(
        np.pi * frame.theta_ap**2 * disc_physical, rel=tolerance
    )

    # The aperture mass is that of the physical lens, from its own fields.
    _, disc = convergence_from(frame.physical, radius=frame.theta_ap)
    assert disc == pytest.approx(disc_physical, rel=tolerance)


@all_frames
def test__lambda0_and_mass_scale__jax(frame_from, monkeypatch):
    _, jnp = _jax()
    monkeypatch.setenv("AUTOGALAXY_DEFLECTIONS_MEMO", "0")

    frame = frame_from()

    assert [float(v) for v in frame.lambda0_and_mass_scale_from(xp=jnp)] == (
        pytest.approx([frame.lambda0, frame.mass_scale], rel=1.0e-6)
    )
    assert float(frame.m_ap_physical_from(xp=jnp)) == pytest.approx(
        frame.m_ap_physical, rel=1.0e-6
    )


@all_frames_and_convergence_tolerance
def test__mean_convergence_inside_theta_ap_is_one_plus_mass_offset(
    frame_from, tolerance
):
    for mass_offset in (-0.2, 0.0, 0.3):
        frame = frame_from(mass_offset=mass_offset)

        for convergence_from, tol in (
            (_ring_and_disc_convergence_via_deflections_from, 1.0e-6),
            (_ring_and_disc_convergence_from, tolerance),
        ):
            ring, disc = convergence_from(frame, radius=frame.theta_ap)

            assert disc == pytest.approx(1.0 + mass_offset, abs=tol)

            if mass_offset == 0.0:
                assert ring == pytest.approx(0.0, abs=tol)
            else:
                assert abs(ring) > 1.0e-2


@both_backends
@pytest.mark.parametrize("slope", [1.6, 2.0, 2.4])
def test__lambda0__circular_power_law(slope, backend):
    frame = ag.mp.MassSheetFrame(
        profile_list=[
            ag.mp.PowerLawSph(centre=CENTRE, einstein_radius=1.4, slope=slope)
        ],
        theta_ap=0.9,
    )

    lambda0, _ = frame.lambda0_and_mass_scale_from(xp=_xp_from(backend))

    assert float(lambda0) == pytest.approx(0.5 * (slope - 1.0), abs=1.0e-6)


def test__lambda0__has_a_floor():
    # A uniform sheet has lambda_0 = 0, and a slope of 1.02 has 0.01.
    for mp in (
        ag.mp.MassSheet(centre=CENTRE, kappa=0.7),
        ag.mp.PowerLawSph(centre=CENTRE, einstein_radius=1.0, slope=1.02),
    ):
        frame = ag.mp.MassSheetFrame(profile_list=[mp])

        assert frame.lambda0 == 0.02
        assert np.isfinite(_deflections_from(frame)).all()


@both_backends
def test__amplitude_of_the_profiles_has_no_effect(backend):
    xp = _xp_from(backend)

    frame_0 = _power_law(einstein_radius=1.0)
    frame_1 = _power_law(einstein_radius=1.9)

    assert _deflections_from(frame_0, xp) == pytest.approx(
        _deflections_from(frame_1, xp), abs=1.0e-10
    )
    assert abs(frame_0.mass_scale / frame_1.mass_scale - 1.0) > 0.1


@all_frames_and_convergence_tolerance
def test__potential_and_convergence_are_consistent_with_the_deflections(
    frame_from, tolerance
):
    frame = frame_from()

    # The existing Sersic potential matches its deflections only to about 2e-3.
    potential_tolerance = 1.0e-6 if frame_from is _power_law else 4.0e-3

    for mp in (frame, frame.physical):
        gradient = np.stack(_gradient_from(mp.potential_2d_from), axis=-1)

        assert gradient == pytest.approx(_deflections_from(mp), abs=potential_tolerance)

        derivative_y, derivative_x = _gradient_from(mp.deflections_yx_2d_from)
        divergence = derivative_y[:, 0] + derivative_x[:, 1]

        assert mp.convergence_2d_from(grid=grid).array == pytest.approx(
            0.5 * divergence, abs=tolerance
        )


def test__mass_within_circle_and_einstein_radius__known_profile():
    # An isothermal sphere encloses pi theta_E r. At theta_ap = 1.25 and mass_offset = 0.2 its
    # lambda_0 is 0.5, so the physical lens has theta_E = 1.25 (1 + 0.5 x 0.2).
    frame = ag.mp.MassSheetFrame(
        profile_list=[ag.mp.IsothermalSph(centre=CENTRE, einstein_radius=0.7)],
        mass_offset=0.2,
        theta_ap=1.25,
    )
    einstein_radius = 1.25 * 1.1

    for radius in (1.0e-4, 0.5, 3.0, 1.0e4):
        mass = np.pi * einstein_radius * radius

        assert frame.physical.mass_angular_within_circle_from(
            radius=radius
        ) == pytest.approx(mass, rel=1.0e-8)
        assert frame.mass_angular_within_circle_from(radius=radius) == pytest.approx(
            2.0 * mass - np.pi * radius**2, rel=1.0e-8
        )

    assert frame.physical.average_convergence_of_1_radius == pytest.approx(
        einstein_radius, rel=1.0e-8
    )
    assert frame.average_convergence_of_1_radius == pytest.approx(
        einstein_radius, rel=1.0e-8
    )


@all_frames
def test__einstein_radius_is_that_of_the_physical_lens(frame_from):
    frame = frame_from()
    radius = frame.average_convergence_of_1_radius

    assert frame.physical.average_convergence_of_1_radius == pytest.approx(
        radius, rel=1.0e-8
    )

    _, disc = _ring_and_disc_convergence_via_deflections_from(
        frame.physical, radius=radius
    )

    assert disc == pytest.approx(1.0, abs=1.0e-6)


def test__over_sampled_grid__galaxy_with_the_frame_and_a_shear():
    frame = _power_law()
    shear = ag.mp.ExternalShear(gamma_1=0.05, gamma_2=-0.03)
    galaxy = ag.Galaxy(redshift=0.5, mass=frame, shear=shear)

    # The wrapped profile is not counted again by the galaxy.
    assert galaxy.cls_list_from(cls=ag.mp.MassProfile) == [frame, shear]

    grid_2d = ag.Grid2D.uniform(
        shape_native=(6, 6), pixel_scales=0.3, over_sample_size=4
    )
    sheet = ag.mp.MassSheet(centre=CENTRE, kappa=1.0 - 1.0 / frame.lambda0)
    amplitude = frame.mass_scale / frame.lambda0

    for method in (
        "deflections_yx_2d_from",
        "convergence_2d_from",
        "potential_2d_from",
    ):
        expected = (
            amplitude * getattr(frame.profile_list[0], method)(grid=grid_2d).array
            + getattr(sheet, method)(grid=grid_2d).array
            + getattr(shear, method)(grid=grid_2d).array
        )

        assert getattr(galaxy, method)(grid=grid_2d).array == pytest.approx(
            expected, abs=1.0e-10
        )


def test__empty_profile_list__raises():
    with pytest.raises(exc.ProfileException, match="profile_list is empty"):
        ag.mp.MassSheetFrame(profile_list=[])


@all_frames
def test__dict_and_json_round_trip(frame_from, tmp_path):
    frame = frame_from()

    file_path = tmp_path / "frame.json"
    output_to_json(frame, file_path)

    for loaded in (from_dict(to_dict(frame)), from_json(file_path)):
        assert isinstance(loaded, ag.mp.MassSheetFrame)
        assert loaded.mass_offset == frame.mass_offset
        assert loaded.theta_ap == frame.theta_ap
        assert (_deflections_from(loaded) == _deflections_from(frame)).all()


def _stars_and_halo_model():
    """
    The model of stars and dark matter in which one prior sets the dark fraction.
    """
    f_dm = af.UniformPrior(lower_limit=0.0, upper_limit=1.0)

    stars = af.Model(
        ag.mp.SersicApertureMass,
        centre=CENTRE,
        ell_comps=(0.05, 0.11),
        effective_radius=1.1,
        sersic_index=3.5,
        mass_ap=1.0 - f_dm,
        theta_ap=1.2,
    )
    halo = af.Model(
        ag.mp.gNFWApertureMassSph,
        centre=CENTRE,
        mass_ap=f_dm,
        inner_slope=af.UniformPrior(lower_limit=0.0, upper_limit=2.5),
        scale_radius=10.0,
        theta_ap=1.2,
    )

    return af.Model(ag.mp.MassSheetFrame, profile_list=[stars, halo], theta_ap=1.2)


def _power_law_model():
    return af.Model(
        ag.mp.MassSheetFrame,
        profile_list=[af.Model(ag.mp.PowerLaw, einstein_radius=1.0)],
        theta_ap=1.25,
    )


def test__model__default_priors_and_one_shared_dark_fraction():
    model = _stars_and_halo_model()

    assert model.prior_count == 3
    assert model.mass_offset.lower_limit == -1.0
    assert model.mass_offset.upper_limit == 1.0
    assert af.Model(ag.mp.MassSheetFrame).theta_ap == 1.0

    instance = model.instance_from_unit_vector([0.6, 0.6, 0.6])
    stars, halo = instance.profile_list

    assert halo.mass_ap == pytest.approx(0.6, abs=1.0e-12)
    assert stars.mass_ap == pytest.approx(0.4, abs=1.0e-12)

    # (0.6, 1.5, 0.2) are the dark fraction, the inner slope and the offset of `_stars_and_halo`.
    assert _deflections_from(instance) == pytest.approx(
        _deflections_from(_stars_and_halo(mass_offset=0.2)), abs=1.0e-10
    )


@pytest.mark.parametrize(
    "model_from, vector",
    [
        (_stars_and_halo_model, [0.6, 1.5, 0.15]),
        (_power_law_model, [0.03, -0.02, 0.12, -0.2, 2.1, 0.1]),
    ],
)
def test__jax__model_instance_through_jit_and_reverse_mode_gradient(model_from, vector):
    jax, jnp = _jax()
    from autofit.jax.pytrees import register_model

    model = model_from()

    def deflections_from_instance(instance, xp=jnp):
        return instance.deflections_yx_2d_from(
            grid=ag.Grid2DIrregular(xp.asarray(grid.array), xp=xp), xp=xp
        ).array

    def deflections_from_vector(vector, xp=jnp):
        return deflections_from_instance(
            model.instance_from_vector(vector, xp=xp), xp=xp
        )

    expected = deflections_from_vector(vector, xp=np)

    assert np.asarray(
        jax.jit(deflections_from_vector)(jnp.array(vector))
    ) == pytest.approx(expected, abs=1.0e-6)

    assert register_model(model)

    instance = model.instance_from_vector(vector)
    deflections, returned = jax.jit(
        lambda instance: (deflections_from_instance(instance), instance)
    )(instance)

    assert np.asarray(deflections) == pytest.approx(expected, abs=1.0e-6)
    assert isinstance(returned, ag.mp.MassSheetFrame)
    assert len(returned.profile_list) == len(instance.profile_list)
    assert np.asarray(deflections_from_instance(returned)) == pytest.approx(
        expected, abs=1.0e-6
    )

    gradient = np.asarray(jax.jacrev(deflections_from_vector)(jnp.array(vector)))

    step = 1.0e-4
    finite_difference = np.stack(
        [
            (
                deflections_from_vector(jnp.array(vector) + offset)
                - deflections_from_vector(jnp.array(vector) - offset)
            )
            / (2.0 * step)
            for offset in step * np.eye(len(vector))
        ],
        axis=-1,
    )

    assert np.isfinite(gradient).all()
    assert gradient == pytest.approx(finite_difference, abs=1.0e-4)


def test__physical_profile_list():
    """
    The profiles in physical units sum to the physical lens, and give back the stellar mass, M200 and
    concentration of the halo and stars the frame was built from.
    """
    redshifts = {"redshift_object": 0.5, "redshift_source": 1.0}

    stars = ag.lmp.SersicStellarMass(stellar_mass=3.0e11, effective_radius=0.8)
    halo = ag.mp.gNFWM200Sph(mass_at_200=1.0e13, c200=6.0, inner_slope=1.3)

    theta_ap = 1.2
    mass_ap = [
        np.pi
        * theta_ap
        * profile.deflections_yx_2d_from(ag.Grid2DIrregular([(0.0, theta_ap)])).array[
            0, 1
        ]
        for profile in (stars, halo)
    ]
    total = sum(mass_ap)

    frame = ag.mp.MassSheetFrame(
        profile_list=[
            ag.mp.SersicApertureMass(
                effective_radius=0.8,
                sersic_index=4.0,
                mass_ap=mass_ap[0] / total,
                theta_ap=theta_ap,
            ),
            ag.mp.gNFWApertureMassSph(
                mass_ap=mass_ap[1] / total,
                inner_slope=1.3,
                scale_radius=halo.scale_radius,
                theta_ap=theta_ap,
            ),
        ],
        theta_ap=theta_ap,
    )
    # The mass offset which gives the frame the mass of the stars and halo.
    frame.mass_offset = (total / (np.pi * theta_ap**2) - 1.0) / frame.lambda0

    physical_stars, physical_halo = frame.physical_profile_list

    assert type(physical_stars) is ag.mp.Sersic
    assert type(physical_halo) is ag.mp.gNFWSph

    grid = ag.Grid2DIrregular([(0.3, 0.5), (1.0, 0.4), (2.0, -1.1)])
    summed = (
        physical_stars.deflections_yx_2d_from(grid).array
        + physical_halo.deflections_yx_2d_from(grid).array
    )

    assert summed == pytest.approx(
        frame.physical.deflections_yx_2d_from(grid).array, abs=1e-6
    )
    # The aperture mass of the stars comes from their light profile and not from the deflections
    # used here, which differ from it by the error of the deflections.
    assert physical_stars.stellar_mass_solar_masses(**redshifts) == pytest.approx(
        3.0e11, rel=1e-2
    )
    assert physical_halo.mass_at_200_solar_masses(**redshifts) == pytest.approx(
        1.0e13, rel=1e-4
    )
    assert physical_halo.concentration(
        redshift_profile=0.5, redshift_source=1.0
    ) == pytest.approx(6.0, rel=1e-4)


def test__physical_profile_list__profile_without_an_amplitude():
    frame = ag.mp.MassSheetFrame(profile_list=[ag.mp.PowerLawSph(slope=2.1)])

    with pytest.raises(ag.exc.ProfileException, match="PowerLawSph"):
        frame.physical_profile_list
