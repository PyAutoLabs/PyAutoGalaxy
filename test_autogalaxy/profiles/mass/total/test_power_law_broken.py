import importlib.util

import numpy as np
import pytest

import autogalaxy as ag

requires_jax = pytest.mark.skipif(
    importlib.util.find_spec("jax") is None, reason="jax not installed"
)

grid = ag.Grid2DIrregular([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [2.0, 4.0]])


def test__deflections_yx_2d_from__power_law_broken_sph__single_and_multi_grid():
    mp = ag.mp.PowerLawBrokenSph(
        centre=(0, 0),
        einstein_radius=1.0,
        inner_slope=1.5,
        outer_slope=2.5,
        break_radius=0.1,
    )

    deflections = mp.deflections_yx_2d_from(grid=ag.Grid2DIrregular([[0.5, 1.0]]))

    assert deflections[0, 0] == pytest.approx(0.404076, 1e-3)
    assert deflections[0, 1] == pytest.approx(0.808152, 1e-3)

    deflections = mp.deflections_yx_2d_from(
        grid=ag.Grid2DIrregular([[0.5, 1.0], [0.5, 1.0]])
    )

    assert deflections[0, 0] == pytest.approx(0.404076, 1e-3)
    assert deflections[0, 1] == pytest.approx(0.808152, 1e-3)
    assert deflections[1, 0] == pytest.approx(0.404076, 1e-3)
    assert deflections[1, 1] == pytest.approx(0.808152, 1e-3)


# fmt: off
# ell_comps, deflection_y, deflection_x, rel
@pytest.mark.parametrize(
    "ell_comps, deflection_y, deflection_x, rel",
    [
        ((0.096225, 0.055555), 0.40392, 0.811619, 1e-3),
        ((-0.07142, -0.085116), 0.4005338, 0.8067221, 1e-3),
        ((0.109423, 0.019294), 0.399651, 0.813372, 1e-3),
        ((-0.216506, -0.125), 0.402629, 0.798795, 1e-3),
    ],
    ids=["power_law_broken_ell_config_1", "power_law_broken_ell_config_2", "power_law_broken_ell_config_3", "power_law_broken_ell_config_4"],
)
# fmt: on
def test__deflections_yx_2d_from__power_law_broken_ell(
    ell_comps, deflection_y, deflection_x, rel
):
    mp = ag.mp.PowerLawBroken(
        centre=(0, 0),
        ell_comps=ell_comps,
        einstein_radius=1.0,
        inner_slope=1.5,
        outer_slope=2.5,
        break_radius=0.1,
    )

    deflections = mp.deflections_yx_2d_from(grid=ag.Grid2DIrregular([[0.5, 1.0]]))

    assert deflections[0, 0] == pytest.approx(deflection_y, rel)
    assert deflections[0, 1] == pytest.approx(deflection_x, rel)


# fmt: off
# profile_cls, kwargs, expected, rel
@pytest.mark.parametrize(
    "profile_cls, kwargs, expected, rel",
    [
        (ag.mp.PowerLawBrokenSph, dict(centre=(0, 0), einstein_radius=1.0, inner_slope=1.5, outer_slope=2.5, break_radius=0.1), 0.0355237, 1e-4),
        (ag.mp.PowerLawBroken, dict(centre=(0, 0), ell_comps=(0.096225, 0.055555), einstein_radius=1.0, inner_slope=1.5, outer_slope=2.5, break_radius=0.1), 0.05006035, 1e-4),
        (ag.mp.PowerLawBroken, dict(centre=(0, 0), ell_comps=(-0.113433, 0.135184), einstein_radius=1.0, inner_slope=1.8, outer_slope=2.2, break_radius=0.1), 0.034768, 1e-4),
        (ag.mp.PowerLawBroken, dict(centre=(0, 0), ell_comps=(0.113433, -0.135184), einstein_radius=1.0, inner_slope=1.8, outer_slope=2.2, break_radius=0.1), 0.03622852, 1e-4),
        (ag.mp.PowerLawBroken, dict(centre=(0, 0), ell_comps=(-0.173789, -0.030643), einstein_radius=1.0, inner_slope=1.8, outer_slope=2.2, break_radius=0.1), 0.026469, 1e-4),
    ],
    ids=["power_law_broken_sph_single_grid", "power_law_broken_ell_config_1", "power_law_broken_ell_config_2", "power_law_broken_ell_config_3", "power_law_broken_ell_config_4"],
)
# fmt: on
def test__convergence_2d_from(profile_cls, kwargs, expected, rel):
    mp = profile_cls(**kwargs)

    convergence = mp.convergence_2d_from(grid=ag.Grid2DIrregular([[0.5, 1.0]]))

    assert convergence == pytest.approx(expected, rel)


def test__convergence_2d_from__power_law_broken_sph_two_grids():
    mp = ag.mp.PowerLawBrokenSph(
        centre=(0, 0),
        einstein_radius=1.0,
        inner_slope=1.5,
        outer_slope=2.5,
        break_radius=0.1,
    )

    convergence = mp.convergence_2d_from(
        grid=ag.Grid2DIrregular([[0.5, 1.0], [0.5, 1.0]])
    )

    assert convergence == pytest.approx([0.0355237, 0.0355237], 1e-4)


# Use of ratio avoids normalization definition difference effects.
# inner_slope, outer_slope, slope
@pytest.mark.parametrize(
    "inner_slope, outer_slope, slope",
    [
        (1.999, 2.0001, 2.0),
        (2.399, 2.4001, 2.4),
    ],
    ids=["slope_2", "slope_24"],
)
def test__deflections_yx_2d_from__compare_to_power_law(inner_slope, outer_slope, slope):
    mp = ag.mp.PowerLawBrokenSph(
        centre=(0, 0),
        einstein_radius=2.0,
        inner_slope=inner_slope,
        outer_slope=outer_slope,
        break_radius=0.0001,
    )
    deflections = mp.deflections_yx_2d_from(grid=ag.Grid2DIrregular([[0.5, 1.0]]))

    broken_yx_ratio = deflections[0, 0] / deflections[0, 1]

    power_law = ag.mp.PowerLawSph(centre=(0, 0), einstein_radius=2.0, slope=slope)
    deflections = power_law.deflections_yx_2d_from(
        grid=ag.Grid2DIrregular([[0.5, 1.0]])
    )

    power_law_yx_ratio = deflections[0, 0] / deflections[0, 1]

    assert broken_yx_ratio == pytest.approx(power_law_yx_ratio, 1.0e-4)


def test__convergence_func__matches_private_helper():
    """Regression: PowerLawBroken must override the abstract `convergence_func` so
    `MGEDecomposer.decompose_convergence_via_mge` (reached by `potential_2d_from`,
    which uses the `three_D=False` MGE path) doesn't fall through to the abstract
    NotImplementedError. The shim delegates to the `_convergence` radial helper that
    `convergence_2d_from` already uses."""

    mp = ag.mp.PowerLawBroken(
        centre=(0.0, 0.0),
        ell_comps=(0.1, 0.05),
        einstein_radius=1.0,
        inner_slope=1.5,
        outer_slope=2.5,
        break_radius=0.4,
    )

    # Scalar radius, inside and outside the break radius.
    assert mp.convergence_func(0.2) == pytest.approx(mp._convergence(0.2), 1e-12)
    assert mp.convergence_func(1.5) == pytest.approx(mp._convergence(1.5), 1e-12)

    # 1-D array of radii spanning the break: shape preserved, element-wise equality.
    radii = np.array([0.1, 0.4, 0.5, 1.0, 2.5])
    expected = mp._convergence(radii)
    actual = mp.convergence_func(radii)
    assert actual.shape == radii.shape
    assert actual == pytest.approx(expected, 1e-12)

    # PowerLawBrokenSph inherits the override from PowerLawBroken.
    sph = ag.mp.PowerLawBrokenSph(
        centre=(0.0, 0.0),
        einstein_radius=1.0,
        inner_slope=1.5,
        outer_slope=2.5,
        break_radius=0.4,
    )
    assert sph.convergence_func(0.2) == pytest.approx(sph._convergence(0.2), 1e-12)


def test__potential_2d_from__raises_not_implemented():
    """The broken power law's convergence is piecewise (a slope kink at break_radius), which
    is incompatible with the MGE potential decomposition (it integrates the convergence along
    a complex contour and requires an analytic profile, producing values wrong by orders of
    magnitude otherwise). `potential_2d_from` therefore raises a clear NotImplementedError
    rather than returning numerically-invalid values. Convergence/deflections/convergence_func
    remain available."""

    mp = ag.mp.PowerLawBroken(
        centre=(0.0, 0.0),
        ell_comps=(0.1, 0.05),
        einstein_radius=1.0,
        inner_slope=1.5,
        outer_slope=2.5,
        break_radius=0.4,
    )

    grid = ag.Grid2D.uniform(shape_native=(5, 5), pixel_scales=0.2)

    with pytest.raises(NotImplementedError):
        mp.potential_2d_from(grid=grid)


# Reference deflections of `PowerLawBroken` at high ellipticity (PyAutoGalaxy#821), from an independent
# Keeton (2001) 1-D integral of the library's own convergence, generated once (mpmath, 30 digits) and
# hard-coded. In the frame rotated onto the major axis (x' along it), with q the axis ratio,
#
#   alpha_x' = q x' J_0,  alpha_y' = q y' J_1,
#   J_n = int_0^1 kappa(xi(u)) / (1 - (1 - q^2) u)^(n + 1/2) du,  xi(u)^2 = u (x'^2 + y'^2 / (1 - (1 - q^2) u)),
#
# where kappa(xi) is `convergence_2d_from` on the major axis at x' = xi (elliptical radius q xi). The
# quadrature is split where q xi(u) = break_radius (kappa has a kink there), and the u -> 0 end is
# made regular by substituting u = w^(1 / p), p = 1 - inner_slope / 2. The deflection is then rotated
# back. This agrees with the old 20-term series to 1e-16 at |ell_comps| = 0.1 and with the spherical
# closed form to 1e-16.
#
# Each case is (ell_comps, inner_slope, outer_slope, break_radius, (y, x) points, (alpha_y, alpha_x)
# references), with centre (0.05, -0.1) and einstein_radius 1.3. |ell_comps| is 0.1, 0.3, 0.5, 0.6,
# 0.7 and 0.8, each at position angles 0, 30 and 125 degrees; the points lie at elliptical radii
# 1e-3, 0.5, 2 and 100 times the break radius, on the minor axis and at 33 degrees from the major
# axis in the rotated frame (the minor axis is where the series converges slowest).
# fmt: off
HIGH_ELLIPTICITY_REFERENCES = [
    (
        (0.0, 0.1), 0.3, 2.9, 0.01,
        [
            [0.050010000000000006, -0.1],
            [0.05000544639035015, -0.09998974958194734],
            [0.055, -0.1],
            [0.052723195175075135, -0.09487479097366686],
            [0.07, -0.1],
            [0.06089278070030055, -0.07949916389466741],
            [1.05, -0.09999999999999994],
            [0.5946390350150271, 0.9250418052666295],
        ],
        [
            [0.42556133145545233, 0.0],
            [0.22649594183318364, 0.35432042412431164],
            [32.979279399450775, 0.0],
            [17.552518042503273, 27.458397651323576],
            [51.9318491506657, 0.0],
            [25.161781484635252, 42.07172931797392],
            [1.6844269928016022, 1.1648287165825714e-16],
            [0.6845641988839215, 1.2839360031626148],
        ],
    ),
    (
        (0.086602540378, 0.05), 1.5, 2.5, 0.1,
        [
            [0.0500866025403785, -0.1000499999999999],
            [0.05009841921428479, -0.09993846072742052],
            [0.09330127018924968, -0.12499999999995196],
            [0.09920960714239449, -0.06923036371025741],
            [0.2232050807569987, -0.19999999999980778],
            [0.24683842856957794, 0.02307854515897039],
            [8.710254037849936, -5.099999999990389],
            [9.891921428478895, 6.053927257948521],
        ],
        [
            [259.69611112803136, -149.93561966686917],
            [237.49251915814813, 137.20438487410445],
            [11.613963159491766, -6.705324756473784],
            [10.620988339705855, 6.135966627790605],
            [5.355024812474393, -3.0917250169912918],
            [4.8154150854520505, 2.833339444366511],
            [0.16215913374730923, -0.09362261952032558],
            [0.1377708106870265, 0.08556942899351763],
        ],
    ),
    (
        (-0.093969262079, -0.034202014333), 1.9, 1.2, 1.0,
        [
            [0.04942642356365005, -0.10081915204428976],
            [0.050527272973466535, -0.10103408200470776],
            [-0.23678821817497608, -0.5095760221448788],
            [0.3136364867332653, -0.617041002353874],
            [-1.0971528726999045, -1.7383040885795153],
            [1.1045459469330612, -2.168164009415496],
            [-57.30764363499522, -82.01520442897578],
            [52.77729734665305, -103.5082004707748],
        ],
        [
            [-472.7876492153486, -675.2107388411041],
            [321.8370520042103, -644.393343489879],
            [-1.760326062244078, -2.514006157017221],
            [1.1982930420857292, -2.3992640221554646],
            [-0.5141437369061004, -0.7342733530434762],
            [0.3495913117096258, -0.7038711258650441],
            [-0.05297435702366941, -0.07565522239201362],
            [0.0355779244972139, -0.07779066088375644],
        ],
    ),
    (
        (0.0, 0.3), 0.3, 2.9, 0.1,
        [
            [0.050100000000000006, -0.1],
            [0.0500544639035015, -0.09984424689452442],
            [0.1, -0.1],
            [0.07723195175075136, -0.02212344726221062],
            [0.25, -0.09999999999999998],
            [0.1589278070030054, 0.21150621095115754],
            [10.05, -0.09999999999999887],
            [5.49639035015027, 15.475310547557878],
        ],
        [
            [0.03657602694400523, 0.0],
            [0.018563220371373538, 0.029889215651648975],
            [2.834493932479608, 0.0],
            [1.4385743861818592, 2.316293143070853],
            [4.758192394950712, 4.448033456777886e-16],
            [1.7940821570925598, 3.5655046936294066],
            [0.18165857522941378, 2.04493652136354e-17],
            [0.03707460750702392, 0.10482006236778027],
        ],
    ),
    (
        (0.259807621135, 0.15), 1.5, 2.5, 1.0,
        [
            [0.05086602540378458, -0.10049999999999977],
            [0.051250436767592764, -0.09892345805690633],
            [0.48301270189228845, -0.3499999999998803],
            [0.6752183837963804, 0.4382709715468322],
            [1.7820508075691537, -1.0999999999995214],
            [2.550873535185522, 2.053083886187329],
            [86.65254037845769, -50.09999999997606],
            [125.09367675927606, 107.55419430936644],
        ],
        [
            [40.06127433921344, -23.129387523809758],
            [28.02029014983743, 19.831057518013793],
            [1.7915946537549883, -1.0343776556234765],
            [1.253105470486092, 0.8868718535197377],
            [0.84025105099191, -0.48511917047673564],
            [0.556919208761082, 0.41458712914155704],
            [0.02743199138015649, -0.015837867607730732],
            [0.014926178109911495, 0.012647901286637103],
        ],
    ),
    (
        (-0.281907786236, -0.102606042998), 1.9, 1.2, 0.01,
        [
            [0.04999426423563649, -0.1000081915204429],
            [0.05000963462630747, -0.10001339505290827],
            [0.04713211781824616, -0.10409576022144594],
            [0.054817313153732714, -0.10669752645412675],
            [0.03852847127298464, -0.11638304088578373],
            [0.06926925261493085, -0.12679010581650696],
            [-0.5235764363507682, -0.9191520442891864],
            [1.0134626307465422, -1.439505290825348],
        ],
        [
            [-8285.289454942005, -11832.619620355794],
            [5191.533704115538, -7575.478357165017],
            [-30.848544764156017, -44.056287715856115],
            [19.32959140862993, -28.205711397531644],
            [-8.969810042933783, -12.810216333680527],
            [5.61810549646926, -8.319247867447793],
            [-0.842105140198577, -1.2026507774427548],
            [0.5506114438244267, -0.9915914636277088],
        ],
    ),
    (
        (0.0, 0.5), 0.3, 2.9, 1.0,
        [
            [0.051000000000000004, -0.1],
            [0.05054463903501503, -0.09748398829616373],
            [0.55, -0.09999999999999991],
            [0.32231951750751353, 1.158005851918136],
            [2.05, -0.09999999999999964],
            [1.1392780700300542, 4.932023407672545],
            [100.05, -0.09999999999998163],
            [54.5139035015027, 251.50117038362723],
        ],
        [
            [0.007062261607086918, 0.0],
            [0.003408921537256731, 0.005629237118062961],
            [0.5472966679928821, 4.010228842420081e-17],
            [0.2641776108828348, 0.4362430747348822],
            [0.9765003786834258, 8.375210232798875e-17],
            [0.2789156857649594, 0.6691181529662839],
            [0.04753434169145548, 8.55044845249125e-18],
            [0.004079191750525069, 0.01840959714606573],
        ],
    ),
    (
        (0.433012701892, 0.25), 1.5, 2.5, 0.01,
        [
            [0.05000866025403785, -0.10000500000000001],
            [0.050017296770921336, -0.09998093389465769],
            [0.05433012701892247, -0.10249999999999954],
            [0.05864838546066473, -0.09046694732883624],
            [0.06732050807568987, -0.10999999999999811],
            [0.08459354184265891, -0.06186778931534495],
            [0.9160254037844935, -0.5999999999999049],
            [1.7796770921329454, 1.8066105342327528],
        ],
        [
            [1849.4886001838383, -1067.8027411797523],
            [939.6654352846167, 777.6835308832059],
            [82.71164467247358, -47.753590316757304],
            [42.02311578803834, 34.77906480075825],
            [39.43029434461808, -22.765091054085676],
            [18.21759230270975, 16.356822619998056],
            [1.4336911241134687, -0.8277419564414787],
            [0.4544100192450488, 0.48968079903123474],
        ],
    ),
    (
        (-0.469846310393, -0.171010071663), 1.9, 1.2, 0.1,
        [
            [0.04994264235636491, -0.10008191520442891],
            [0.05017486040138518, -0.10018892672058362],
            [0.02132117818245343, -0.1409576022144536],
            [0.13743020069258663, -0.19446336029181074],
            [-0.06471528727018629, -0.26383040885781445],
            [0.3997208027703464, -0.47785344116724304],
            [-5.685764363509314, -8.291520442890722],
            [17.536040138517322, -18.992672058362153],
        ],
        [
            [-3026.592077735668, -4322.421443041087],
            [1466.8996681480403, -1698.3862094813237],
            [-11.268883447064914, -16.09363343313976],
            [5.46169452781515, -6.323586314633516],
            [-3.2633951401486434, -4.660611264616578],
            [1.5845244056791874, -1.8784775389162929],
            [-0.27049344191738706, -0.3863046699112453],
            [0.15602828560788354, -0.24346401010676194],
        ],
    ),
    (
        (0.0, 0.6), 0.3, 2.9, 0.01,
        [
            [0.050010000000000006, -0.1],
            [0.05000544639035015, -0.09996645317728219],
            [0.055, -0.1],
            [0.052723195175075135, -0.08322658864109153],
            [0.07, -0.1],
            [0.06089278070030055, -0.03290635456436608],
            [1.05, -0.09999999999999976],
            [0.5946390350150271, 3.254682271781696],
        ],
        [
            [0.2014273970830151, 0.0],
            [0.09465643028112472, 0.1580982920923635],
            [15.609807367566832, 0.0],
            [7.335489929317057, 12.251977240644933],
            [28.66862216662841, 0.0],
            [7.038759466742725, 18.695755460383914],
            [1.6579736980231146, 4.022024749182867e-16],
            [0.08315511654960324, 0.49559887862077495],
        ],
    ),
    (
        (0.519615242271, 0.3), 1.5, 2.5, 0.1,
        [
            [0.05008660254037844, -0.10005000000000001],
            [0.05021490123761085, -0.0997367079448517],
            [0.09330127018921844, -0.12500000000000608],
            [0.15745061880542016, 0.03164602757415375],
            [0.22320508075687373, -0.20000000000002427],
            [0.47980247522168057, 0.426584110296615],
            [8.710254037843685, -5.100000000001214],
            [21.54012376108403, 26.229205514830745],
        ],
        [
            [197.3604155859253, -113.94608906594348],
            [82.96096104935364, 73.30106013214777],
            [8.826226106354513, -5.095824018433932],
            [3.7101269677011883, 3.278123065565753],
            [4.240983312221538, -2.4485328569406084],
            [1.58558534675773, 1.5439344842831728],
            [0.16612262564486538, -0.09591094263458153],
            [0.038152887960835484, 0.04556289139423047],
        ],
    ),
    (
        (-0.563815572472, -0.205212085995), 1.9, 1.2, 1.0,
        [
            [0.04942642356364859, -0.10081915204428875],
            [0.052435602724069864, -0.10237030888147355],
            [-0.23678821817570472, -0.5095760221443687],
            [1.2678013620349322, -1.2851544407367732],
            [-1.0971528727028188, -1.7383040885774748],
            [4.9212054481397285, -4.840617762947093],
            [-57.30764363514095, -82.01520442887373],
            [243.6102724069865, -237.13088814735465],
        ],
        [
            [-444.86314836683715, -635.3304186125209],
            [176.75590670728016, -186.07077885655934],
            [-1.656355015833784, -2.3655201143180893],
            [0.6581137001966948, -0.6927956810776679],
            [-0.4787823849378578, -0.6837721087115919],
            [0.19082723526098108, -0.20667776603007756],
            [-0.036571452830546525, -0.05222944746355896],
            [0.018983927378707924, -0.02794966697259013],
        ],
    ),
    (
        (0.0, 0.7), 0.3, 2.9, 0.1,
        [
            [0.050100000000000006, -0.1],
            [0.0500544639035015, -0.09952475334483094],
            [0.1, -0.09999999999999999],
            [0.07723195175075136, 0.13762332758453677],
            [0.25, -0.09999999999999994],
            [0.1589278070030054, 0.8504933103381471],
            [10.05, -0.09999999999999654],
            [5.49639035015027, 47.42466551690735],
        ],
        [
            [0.01762685492437685, 0.0],
            [0.008047957433477594, 0.013585554737354058],
            [1.366009856902552, 8.402815840962366e-17],
            [0.6236841018564093, 1.0528254621901203],
            [2.5795635675986275, 2.5875776723567e-16],
            [0.5388590828780292, 1.594540774815653],
            [0.187870269768837, 6.25041728541139e-17],
            [0.00489637366230373, 0.04071289841261071],
        ],
    ),
    (
        (0.606217782649, 0.35), 1.5, 2.5, 1.0,
        [
            [0.05086602540378446, -0.10049999999999998],
            [0.052847904516060015, -0.09615656275310891],
            [0.483012701892229, -0.34999999999998327],
            [1.4739522580300062, 1.8217186234455534],
            [1.7820508075689159, -1.099999999999933],
            [5.745809032120024, 7.586874493782214],
            [86.65254037844579, -50.09999999999666],
            [284.8404516060013, 384.24372468911076],
        ],
        [
            [28.062791639884875, -16.202060307498613],
            [9.43093875103221, 8.835712670707393],
            [1.2550061949039115, -0.7245781644623567],
            [0.42176440277889804, 0.3951450832271595],
            [0.6077446142466932, -0.3508815166338424],
            [0.17748108248067795, 0.18620839380823898],
            [0.026259362977265645, -0.015160850283671064],
            [0.004123050554837343, 0.00540862229619017],
        ],
    ),
    (
        (-0.65778483455, -0.239414100328), 1.9, 1.2, 0.01,
        [
            [0.04999426423563649, -0.1000081915204429],
            [0.050035806005744296, -0.10003172045007527],
            [0.047132117818244994, -0.10409576022144512],
            [0.06790300287214661, -0.11586022503763509],
            [0.03852847127297998, -0.11638304088578047],
            [0.12161201148858644, -0.16344090015054036],
            [-0.5235764363510012, -0.9191520442890233],
            [3.6306005744293213, -3.272045007527017],
        ],
        [
            [-10973.78408788277, -15672.187871526383],
            [3342.317748727536, -3231.8521141316323],
            [-40.85859299284289, -58.35211814102265],
            [12.444422038414363, -12.03312632059341],
            [-11.790006995540278, -16.8378749901584],
            [3.607140708833153, -3.6067334190928797],
            [-0.8122534524806229, -1.1600181491297374],
            [0.3636188657969257, -0.5086772437619516],
        ],
    ),
    (
        (0.0, 0.8), 0.3, 2.9, 1.0,
        [
            [0.051000000000000004, -0.1],
            [0.05054463903501503, -0.09245196488849118],
            [0.55, -0.09999999999999973],
            [0.32231951750751353, 3.6740175557544092],
            [2.05, -0.09999999999999891],
            [1.1392780700300542, 14.996070223017638],
            [100.05, -0.0999999999999449],
            [54.5139035015027, 754.7035111508819],
        ],
        [
            [0.002973716675626458, 0.0],
            [0.001314588230896525, 0.0022412530011979683],
            [0.2304509969571282, 1.953361355013187e-17],
            [0.10187526299370546, 0.17368802912282125],
            [0.44707200895092863, 4.905690770549179e-17],
            [0.07845147699421362, 0.26047623482989335],
            [0.04545034176685036, 2.3446922641719873e-17],
            [0.0004999541769121568, 0.006411343698647676],
        ],
    ),
    (
        (0.692820323028, 0.4), 1.5, 2.5, 0.01,
        [
            [0.05000866025403785, -0.10000500000000001],
            [0.05004245688795979, -0.09993735529362271],
            [0.05433012701892184, -0.10250000000000062],
            [0.07122844397989549, -0.06867764681135222],
            [0.06732050807568737, -0.11000000000000242],
            [0.13491377591958198, 0.025289412754591182],
            [0.9160254037843688, -0.600000000000121],
            [4.295688795979097, 6.1644706377295595],
        ],
        [
            [1272.916457082209, -734.9186591527276],
            [321.25363475179984, 317.2956510567021],
            [56.926554554296935, -32.86656159597196],
            [14.36689930647886, 14.189892894555156],
            [27.78534197819071, -16.041874670639395],
            [5.946162283333461, 6.685114163607395],
            [1.380706643138063, -0.7971513520879224],
            [0.13352056705194787, 0.19098421783119104],
        ],
    ),
    (
        (-0.751754096629, -0.273616114661), 1.9, 1.2, 0.1,
        [
            [0.04994264235636492, -0.10008191520442891],
            [0.05058705962751713, -0.10047755172596527],
            [0.02132117818245652, -0.14095760221445577],
            [0.3435298137585627, -0.3387758629826341],
            [-0.06471528727017392, -0.2638304088578231],
            [1.2241192550342508, -1.0551034519305362],
            [-5.685764363508697, -8.291520442891153],
            [58.75596275171254, -47.85517259652682],
        ],
        [
            [-3251.0917409519175, -4643.040189578328],
            [678.1640719005857, -607.4370718828982],
            [-12.104761052539827, -17.287390369282257],
            [2.5250022758111714, -2.261665063762412],
            [-3.4872095460736667, -4.980251362319465],
            [0.7317627464316745, -0.6814116053214593],
            [-0.20898478411704866, -0.2984612028763308],
            [0.07489114565835547, -0.10013395205441818],
        ],
    ),
]
# fmt: on

HIGH_ELLIPTICITY_RTOL = 1e-10


def _high_ellipticity_profile(ell_comps, inner_slope, outer_slope, break_radius):
    return ag.mp.PowerLawBroken(
        centre=(0.05, -0.1),
        ell_comps=ell_comps,
        einstein_radius=1.3,
        inner_slope=inner_slope,
        outer_slope=outer_slope,
        break_radius=break_radius,
    )


def _assert_matches_reference(deflections, reference):
    """
    Each deflection agrees with its reference to `HIGH_ELLIPTICITY_RTOL` relative to the
    magnitude of the reference deflection (a component can be zero, e.g. on the minor axis).
    """
    deflections = np.asarray(deflections)
    reference = np.asarray(reference)
    magnitude = np.linalg.norm(reference, axis=1, keepdims=True)

    assert np.all(np.isfinite(deflections))
    assert np.all(np.abs(deflections - reference) <= HIGH_ELLIPTICITY_RTOL * magnitude)


@pytest.mark.parametrize(
    "ell_comps, inner_slope, outer_slope, break_radius, points, reference",
    HIGH_ELLIPTICITY_REFERENCES,
)
def test__deflections_yx_2d_from__high_ellipticity_matches_keeton_reference(
    ell_comps, inner_slope, outer_slope, break_radius, points, reference
):
    """
    The hypergeometric series in the deflection is evaluated through its Pfaff transformation, which
    converges over the whole ellipse; the old series in u diverged once q < 1/3 (|ell_comps| > 0.5)
    and was wrong by 2e-7 at |ell_comps| = 0.4 (PyAutoGalaxy#821).
    """
    mp = _high_ellipticity_profile(ell_comps, inner_slope, outer_slope, break_radius)

    deflections = mp.deflections_yx_2d_from(grid=ag.Grid2DIrregular(points))

    _assert_matches_reference(deflections.array, reference)


@requires_jax
@pytest.mark.parametrize(
    "ell_comps, inner_slope, outer_slope, break_radius, points, reference",
    # One case per |ell_comps| (each JAX evaluation compiles its series loop).
    HIGH_ELLIPTICITY_REFERENCES[::3],
)
def test__deflections_yx_2d_from__high_ellipticity_matches_keeton_reference__jax(
    ell_comps, inner_slope, outer_slope, break_radius, points, reference
):
    import jax
    import jax.numpy as jnp

    mp = _high_ellipticity_profile(ell_comps, inner_slope, outer_slope, break_radius)

    with jax.enable_x64(True):
        deflections = mp.deflections_yx_2d_from(grid=ag.Grid2DIrregular(points), xp=jnp)

        _assert_matches_reference(deflections.array, reference)


def _traced_profile(params):
    """
    A `PowerLawBroken` with every parameter taken from ``params``, so all of them (including
    ``ell_comps``) can be traced under JAX.
    """
    return ag.mp.PowerLawBroken(
        centre=(params[0], params[1]),
        ell_comps=(params[2], params[3]),
        einstein_radius=params[4],
        inner_slope=params[5],
        outer_slope=params[6],
        break_radius=params[7],
    )


TRACED_POINTS = np.array([[0.3, 0.7], [-0.004, 0.002], [1.2, -2.0]])


@requires_jax
def test__deflections_and_convergence__jit_with_all_parameters_traced():
    """
    The axis-ratio dependent normalisation is computed with ``xp`` where it is used, so under
    `jax.jit` every parameter, ``ell_comps`` included, can be traced, and the values match NumPy.
    """
    import jax
    import jax.numpy as jnp

    values = np.array([0.05, -0.1, 0.3, -0.4, 1.2, 1.5, 2.3, 0.1])
    grid = ag.Grid2DIrregular(TRACED_POINTS)

    with jax.enable_x64(True):
        deflections, convergence = jax.jit(
            lambda p: (
                _traced_profile(p).deflections_yx_2d_from(grid=grid, xp=jnp).array,
                _traced_profile(p).convergence_2d_from(grid=grid, xp=jnp).array,
            )
        )(jnp.asarray(values, dtype=jnp.float64))

    profile = _traced_profile(values)

    assert np.asarray(deflections) == pytest.approx(
        profile.deflections_yx_2d_from(grid=grid).array, rel=1e-12
    )
    assert np.asarray(convergence) == pytest.approx(
        profile.convergence_2d_from(grid=grid).array, rel=1e-12
    )


@requires_jax
@pytest.mark.parametrize(
    "ell_comps", [(0.0, 0.0), (0.06, 0.08), (0.3, -0.4), (0.4, -0.69282)]
)
def test__deflections_yx_2d_from__jax_grad_finite(ell_comps):
    """
    The series is a rolled `jax.lax.fori_loop` under JAX; the gradient of the deflections with
    respect to every parameter, ``ell_comps`` included, is finite and matches a central finite
    difference at |ell_comps| = 0.1, 0.5 and 0.8. At ell_comps = (0, 0) the axis ratio has a kink, so
    the gradient is only required to be finite there (traced ``ell_comps`` are nudged off the
    origin, `convert._nudge_off_origin`).
    """
    import jax
    import jax.numpy as jnp

    values = np.array([0.05, -0.1, *ell_comps, 1.2, 1.5, 2.3, 0.1])
    grid = ag.Grid2DIrregular(TRACED_POINTS)

    def summed(params, xp):
        return xp.sum(
            _traced_profile(params).deflections_yx_2d_from(grid=grid, xp=xp).array
        )

    with jax.enable_x64(True):
        gradient = np.asarray(
            jax.jit(jax.grad(lambda p: summed(p, jnp)))(
                jnp.asarray(values, dtype=jnp.float64)
            )
        )

    assert np.all(np.isfinite(gradient))

    if ell_comps == (0.0, 0.0):
        return

    step = 1e-6
    finite_difference = [
        (summed(values + step * e, np) - summed(values - step * e, np)) / (2 * step)
        for e in np.eye(len(values))
    ]

    assert gradient == pytest.approx(finite_difference, rel=1e-6)
