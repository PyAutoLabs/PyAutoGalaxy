"""
NumPy tests of the elliptical multipole; its JAX tests are in autolens_workspace_test.
"""

import numpy as np
import pytest

import autofit as af
import autogalaxy as ag

# The (potential, deflection y, deflection x) of an elliptical multipole at the three points of
# `REFERENCE_GRID`, keyed by (m, slope). Generated with the original `eplmp` code of Leon Roman Ecker,
#
#     eplmp.OrdinaryFourierMultipole(160).evaluate(
#         x, y, m=m, a_m=-0.02, varphi_m=0.12, gamma=slope, q=0.65, phi_ref=np.radians(23.0),
#         center_x=-0.07, center_y=0.13, theta_E=theta_E, r_ref=theta_E,
#     )
#
# with theta_E = 1.3 * sqrt(q) * (2 / (1 + q)) ** (1 / (slope - 1)), which is the intermediate-axis
# radius of a `PowerLaw` with einstein_radius=1.3. The values change by less than 1e-17 between 96 and
# 160 harmonics.
REFERENCE_GRID = [[0.7, 0.4], [-0.6, 1.1], [1.2, -0.8]]
REFERENCE = {
    (1, 1.8): [
        [4.5598145111231860e-03, -5.2590189101516700e-03, 9.2272922950499200e-04],
        [-1.1332767090205230e-03, 3.1683408490091082e-03, -5.5743441012263608e-03],
        [3.1150691952185544e-04, 2.0968938466985835e-04, -1.6854883432230667e-03],
    ],
    (1, 2.0): [
        [4.7484436594089092e-03, -6.8375834755290887e-03, 1.3031118435668588e-04],
        [-1.5435464952262836e-03, 2.9967215770671800e-03, -6.3562546352527241e-03],
        [3.7112926672338978e-04, -1.9399981234998658e-05, -2.2376120948145047e-03],
    ],
    (1, 2.2): [
        [5.1615911400101008e-03, -8.7076530241870856e-03, -6.9365941441665866e-04],
        [-1.8966716303547553e-03, 2.9318656373702586e-03, -7.1314043029400941e-03],
        [4.2733068273445731e-04, -1.7088969660779729e-04, -2.7103190890808522e-03],
    ],
    (3, 1.8): [
        [-3.1749318138537668e-04, -3.9139332668680898e-03, 8.2176955422233397e-03],
        [-4.0088036793226103e-03, -5.1235836220841222e-04, -3.6498454485497343e-03],
        [6.5668401346096503e-04, -3.4693186867216599e-03, -6.9874870465339439e-03],
    ],
    (3, 2.0): [
        [-2.5226851609020453e-04, -4.0329657675670059e-03, 8.4641540326605199e-03],
        [-3.5107191441916094e-03, -7.8390824016224875e-04, -2.7171336898786304e-03],
        [6.0090142888287912e-04, -3.0740103527972453e-03, -6.0858916981174540e-03],
    ],
    (3, 2.2): [
        [-2.1412679208702285e-04, -4.2428690513211078e-03, 8.7915093420719674e-03],
        [-3.1229942366746747e-03, -1.0110976281946470e-03, -1.9907040395075095e-03],
        [5.5114265816761873e-04, -2.7827902560728871e-03, -5.3899829550777285e-03],
    ],
    (4, 1.8): [
        [-2.2681325444524900e-03, -5.0731749241086548e-03, 3.6159713489137060e-04],
        [2.5734980787771688e-03, -9.4788529437755085e-03, -3.2746709012166824e-03],
        [5.3847293064013821e-03, 4.2880582953481270e-03, -2.5663736872043349e-03],
    ],
    (4, 2.0): [
        [-2.0562359109108285e-03, -4.8174775823961215e-03, 1.4675027894786358e-03],
        [1.7600668722247349e-03, -7.6414534561573301e-03, -3.2634138040770213e-03],
        [4.2222404139656425e-03, 2.8781003721774583e-03, -1.5653055010078944e-03],
    ],
    (4, 2.2): [
        [-1.9687058789129765e-03, -4.7013113478434248e-03, 2.3506016279582365e-03],
        [1.2000750378241348e-03, -6.3892434345292192e-03, -3.1658869033735215e-03],
        [3.3981255087836741e-03, 1.9218685963530936e-03, -9.0698768346455919e-04],
    ],
}

MACRO = dict(
    centre=(0.13, -0.07),
    ell_comps=ag.convert.ell_comps_from(axis_ratio=0.65, angle=23.0),
    einstein_radius=1.3,
)


def multipole_from(m, slope, method="ordinary", amplitude=-0.02, varphi_m=0.12):
    """A multipole at an eccentric angle `varphi_m` (radians) from the major axis, as in `eplmp`."""
    phi_m = varphi_m + np.radians(23.0)
    return ag.mp.PowerLawMultipoleElliptical(
        **MACRO,
        slope=slope,
        multipole_comps=(amplitude * np.sin(m * phi_m), amplitude * np.cos(m * phi_m)),
        m=m,
        method=method,
    )


@pytest.mark.parametrize("method", ["ordinary", "weighted"])
@pytest.mark.parametrize("m, slope", list(REFERENCE))
def test__potential_and_deflections__match_eplmp(m, slope, method):
    profile = multipole_from(m=m, slope=slope, method=method)
    grid = ag.Grid2DIrregular(REFERENCE_GRID)
    reference = np.array(REFERENCE[(m, slope)])

    np.testing.assert_allclose(
        profile.potential_2d_from(grid).array, reference[:, 0], atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        profile.deflections_yx_2d_from(grid).array,
        reference[:, 1:],
        atol=1e-12,
        rtol=0,
    )


@pytest.mark.parametrize("m", [1, 3, 4])
@pytest.mark.parametrize("slope", [1.5, 2.0, 2.5])
def test__convergence__is_cosine_in_eccentric_angle_times_power_law(m, slope):
    amplitude, varphi_m = 0.03, 0.2
    profile = multipole_from(m=m, slope=slope, amplitude=amplitude, varphi_m=varphi_m)
    power_law = ag.mp.PowerLaw(**MACRO, slope=slope)

    # Points on an ellipse of the mass distribution at known eccentric angles.
    q, angle = 0.65, np.radians(23.0)
    varphi = np.linspace(0.0, 2.0 * np.pi, 17)
    x, y = 1.1 * np.cos(varphi), 1.1 * q * np.sin(varphi)
    grid = ag.Grid2DIrregular(
        np.column_stack(
            (
                MACRO["centre"][0] + x * np.sin(angle) + y * np.cos(angle),
                MACRO["centre"][1] + x * np.cos(angle) - y * np.sin(angle),
            )
        )
    )

    np.testing.assert_allclose(
        profile.convergence_2d_from(grid).array,
        amplitude
        * np.cos(m * (varphi - varphi_m))
        / (3.0 - slope)
        * power_law.convergence_2d_from(grid).array,
        atol=1e-13,
        rtol=0,
    )


@pytest.mark.parametrize("method", ["ordinary", "weighted"])
@pytest.mark.parametrize("m", [1, 3, 4])
@pytest.mark.parametrize("slope", [1.5, 2.0, 2.5])
def test__deflections__are_potential_gradient_and_their_half_divergence_is_convergence(
    m, slope, method
):
    profile = multipole_from(m=m, slope=slope, method=method)
    points = np.array(REFERENCE_GRID)
    step = 1.0e-3

    def derivative(func, axis):
        """Fourth-order central difference along y (axis=0) or x (axis=1)."""
        offset = np.eye(2)[axis] * step

        def at(n):
            return np.asarray(func(ag.Grid2DIrregular(points + n * offset)).array)

        return (8.0 * (at(1) - at(-1)) - (at(2) - at(-2))) / (12.0 * step)

    deflections_dy = derivative(profile.deflections_yx_2d_from, axis=0)
    deflections_dx = derivative(profile.deflections_yx_2d_from, axis=1)
    grid = ag.Grid2DIrregular(points)

    np.testing.assert_allclose(
        0.5 * (deflections_dy[:, 0] + deflections_dx[:, 1]),
        profile.convergence_2d_from(grid).array,
        atol=1e-10,
        rtol=0,
    )
    np.testing.assert_allclose(
        np.column_stack(
            [derivative(profile.potential_2d_from, axis=axis) for axis in (0, 1)]
        ),
        profile.deflections_yx_2d_from(grid).array,
        atol=1e-10,
        rtol=0,
    )


@pytest.mark.parametrize("method", ["ordinary", "weighted"])
@pytest.mark.parametrize("m", [1, 3, 4])
@pytest.mark.parametrize("slope", [1.5, 2.0, 2.5])
def test__exact_centre(m, slope, method):
    profile = multipole_from(m=m, slope=slope, method=method)
    grid = ag.Grid2DIrregular([MACRO["centre"], (0.7, 0.4)])

    deflections = profile.deflections_yx_2d_from(grid).array
    potential = profile.potential_2d_from(grid).array
    convergence = profile.convergence_2d_from(grid).array

    assert (deflections[0] == 0.0).all()
    assert potential[0] == 0.0
    # The convergence diverges, and is evaluated at the solver's minimum radius along the major axis.
    angle = np.radians(23.0)
    near = ag.Grid2DIrregular([(1e-12 * np.sin(angle), 1e-12 * np.cos(angle))])
    centred = ag.mp.PowerLawMultipoleElliptical(
        **{**MACRO, "centre": (0.0, 0.0)},
        slope=slope,
        multipole_comps=profile.multipole_comps,
        m=m,
    )
    assert np.isfinite(convergence[0])
    assert convergence[0] == pytest.approx(
        centred.convergence_2d_from(near).array[0], rel=1e-6
    )

    # The other coordinates do not depend on the centre being in the grid.
    alone = ag.Grid2DIrregular([(0.7, 0.4)])
    np.testing.assert_array_equal(
        deflections[1], profile.deflections_yx_2d_from(alone).array[0]
    )
    assert potential[1] == profile.potential_2d_from(alone).array[0]
    assert convergence[1] == profile.convergence_2d_from(alone).array[0]


def fields_from(ell_comps, m, method="ordinary", multipole_comps=(0.012, 0.02)):
    """The potential, deflections and convergence, for parameters which are not at a special angle."""
    profile = ag.mp.PowerLawMultipoleElliptical(
        centre=(0.13, -0.07),
        ell_comps=ell_comps,
        einstein_radius=1.3,
        slope=2.1,
        multipole_comps=multipole_comps,
        m=m,
        method=method,
    )
    grid = ag.Grid2DIrregular(REFERENCE_GRID)
    return np.column_stack(
        (
            profile.potential_2d_from(grid).array,
            profile.deflections_yx_2d_from(grid).array,
            profile.convergence_2d_from(grid).array,
        )
    )


@pytest.mark.parametrize("method", ["ordinary", "weighted"])
@pytest.mark.parametrize("m", [1, 3, 4])
@pytest.mark.parametrize("ellipticity", [0.02, 0.2, 0.5])
def test__continuous_where_position_angle_jumps(ellipticity, m, method):
    above, below = (-ellipticity, 1e-10), (-ellipticity, -1e-10)

    # The major axis reverses between these two almost identical ellipses.
    assert ag.convert.angle_from(above) == pytest.approx(-45.0, abs=1e-6)
    assert ag.convert.angle_from(below) == pytest.approx(135.0, abs=1e-6)

    np.testing.assert_allclose(
        fields_from(above, m, method), fields_from(below, m, method), atol=1e-9, rtol=0
    )


@pytest.mark.parametrize("m", [1, 3, 4])
def test__circular_limit__does_not_depend_on_position_angle(m):
    circular = fields_from((0.0, 0.0), m)

    for angle in np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False):
        ell_comps = (1e-9 * np.sin(angle), 1e-9 * np.cos(angle))
        np.testing.assert_allclose(
            fields_from(ell_comps, m), circular, atol=1e-8, rtol=0
        )


@pytest.mark.parametrize("m", [3, 4])
@pytest.mark.parametrize("slope", [1.8, 2.0, 2.2])
def test__circular__same_as_power_law_multipole(m, slope):
    """For a circle, the two profiles are the same mass distribution for the same components."""
    parameters = dict(centre=(0.13, -0.07), einstein_radius=1.3, slope=slope, m=m)
    comps = (0.012, 0.02)
    grid = ag.Grid2DIrregular(REFERENCE_GRID)

    elliptical = ag.mp.PowerLawMultipoleElliptical(**parameters, multipole_comps=comps)
    circular = ag.mp.PowerLawMultipole(**parameters, multipole_comps=comps)

    for name in ("convergence_2d_from", "deflections_yx_2d_from"):
        np.testing.assert_allclose(
            getattr(elliptical, name)(grid).array,
            getattr(circular, name)(grid).array,
            atol=1e-12,
            rtol=0,
        )


@pytest.mark.parametrize("m", [1, 3, 4])
def test__rotating_ellipse_and_multipole_rotates_mass_distribution(m):
    """A rotation of the whole lens adds the same angle to `angle()` and to the multipole's angle."""

    def convergence_from(rotation):
        profile = ag.mp.PowerLawMultipoleElliptical(
            ell_comps=ag.convert.ell_comps_from(axis_ratio=0.6, angle=20.0 + rotation),
            multipole_comps=ag.convert.multipole_comps_from(
                k_m=0.03, phi_m=35.0 + rotation, m=m
            ),
            m=m,
        )
        phi = np.radians(np.array([10.0, 75.0, 200.0]) + rotation)
        grid = ag.Grid2DIrregular(np.column_stack((np.sin(phi), np.cos(phi))))
        return profile.convergence_2d_from(grid).array

    for rotation in (60.0, 114.0, 116.0, 180.0, 290.0):
        np.testing.assert_allclose(
            convergence_from(rotation), convergence_from(0.0), atol=1e-12, rtol=0
        )


@pytest.mark.parametrize("m", [1, 3, 4])
def test__k_m_and_varphi_m_from(m):
    k_m, varphi_m = multipole_from(
        m=m, slope=2.0, amplitude=0.03, varphi_m=np.radians(10.0)
    ).k_m_and_varphi_m_from()

    assert k_m == pytest.approx(0.03)
    assert varphi_m == pytest.approx(10.0)


def test__zero_amplitude_and_array_wrappers():
    profile = ag.mp.PowerLawMultipoleElliptical(ell_comps=(0.1, 0.2))

    for grid in (
        ag.Grid2DIrregular([[1.0, 0.5], [-0.5, 1.0]]),
        ag.Grid2D.uniform(shape_native=(4, 4), pixel_scales=0.2),
    ):
        for method in (
            profile.potential_2d_from,
            profile.deflections_yx_2d_from,
            profile.convergence_2d_from,
        ):
            result = method(grid)
            assert isinstance(result.array, np.ndarray)
            np.testing.assert_array_equal(result.array, 0)


@pytest.mark.parametrize("m", [1, 3, 4])
@pytest.mark.parametrize("slope", [1.5, 2.0, 2.5])
def test__weighted_and_ordinary_agree_for_elongated_ellipse(m, slope):
    parameters = dict(
        m=m,
        slope=slope,
        centre=(0.1, -0.2),
        ell_comps=ag.convert.ell_comps_from(0.3, 23.0),
        einstein_radius=1.3,
        multipole_comps=(-0.013, 0.019),
    )
    ordinary = ag.mp.PowerLawMultipoleElliptical(**parameters)
    weighted = ag.mp.PowerLawMultipoleElliptical(**parameters, method="weighted")
    grid = ag.Grid2DIrregular(REFERENCE_GRID)

    for name in ("potential_2d_from", "deflections_yx_2d_from", "convergence_2d_from"):
        np.testing.assert_allclose(
            getattr(weighted, name)(grid).array,
            getattr(ordinary, name)(grid).array,
            atol=2e-10,
            rtol=1e-8,
        )


@pytest.mark.parametrize("slope", [1.8, 2.0, 2.2])
def test__einstein_radius_intermediate_from(slope):
    profile = multipole_from(m=4, slope=slope)
    intermediate = ag.mp.PowerLawIntermediate(
        **{**MACRO, "einstein_radius": profile.einstein_radius_intermediate_from()},
        slope=slope,
    )

    assert intermediate.einstein_radius_major_from() == pytest.approx(1.3, rel=1e-13)


def test__convergence_func__is_mean_in_circle():
    profile = ag.mp.PowerLawMultipoleElliptical(
        ell_comps=ag.convert.ell_comps_from(0.6, 0),
        slope=2.2,
        multipole_comps=(0.01, 0.02),
    )
    phi = np.linspace(0, 2 * np.pi, 8192, endpoint=False)
    grid = ag.Grid2DIrregular(np.column_stack((np.sin(phi), np.cos(phi))))
    expected = np.mean(profile.convergence_2d_from(grid).array)

    assert abs(expected) > 1e-7
    assert profile.convergence_func(1.0) == pytest.approx(expected, abs=1e-13)

    profile = multipole_from(m=3, slope=2.2)
    assert profile.mass_angular_within_circle_from(radius=1.0) == 0.0


@pytest.mark.parametrize("method", ["ordinary", "weighted"])
def test__model__tied_to_power_law_and_json_round_trip(method):
    mass = af.Model(ag.mp.PowerLaw)
    multipole = af.Model(ag.mp.PowerLawMultipoleElliptical)
    multipole.method = method
    for name in ("centre", "ell_comps", "einstein_radius", "slope"):
        setattr(multipole, name, getattr(mass, name))
    model = af.Collection(mass=mass, multipole=multipole)

    assert multipole.einstein_radius is mass.einstein_radius
    assert multipole.slope is mass.slope
    assert multipole.m == 4
    assert model.prior_count == 8

    instance = model.instance_from_prior_medians()
    restored = af.from_dict(af.to_dict(instance.multipole))
    grid = ag.Grid2DIrregular(REFERENCE_GRID)

    np.testing.assert_array_equal(
        restored.deflections_yx_2d_from(grid).array,
        instance.multipole.deflections_yx_2d_from(grid).array,
    )
    assert restored.truncation == 96
    assert isinstance(restored.truncation, int)
    assert restored.method == method


def test__latent_parameters__amplitude_and_angle():
    model = af.Model(ag.mp.PowerLawMultipoleElliptical, m=3)
    values = dict(
        multipole_comps_0=0.03 * np.sin(3 * np.radians(10.0)),
        multipole_comps_1=0.03 * np.cos(3 * np.radians(10.0)),
        ell_comps_1=0.2,
    )
    samples = np.array([[values.get(path[-1], 0.0) for path in model.unique_prior_paths]])

    latent = model.latent_parameters_from(samples)
    columns = dict(zip(latent.names, latent.parameter_array[0]))

    assert columns["k_m"] == pytest.approx(0.03)
    assert columns["phi_m"] == pytest.approx(10.0)
    assert columns["axis_ratio"] == pytest.approx(2.0 / 3.0)


@pytest.mark.parametrize(
    "parameters",
    [
        dict(slope=1),
        dict(slope=3),
        dict(einstein_radius=0),
        dict(m=2),
        dict(method="unknown"),
        dict(truncation=4.5),
        dict(projection_grid=3),
    ],
)
def test__invalid_parameters(parameters):
    with pytest.raises(ValueError):
        ag.mp.PowerLawMultipoleElliptical(**parameters)
