"""
The analytical Hessian of the elliptical PIE / dPIE (``PIEMass``, ``dPIEMassB0``, ``dPIEMass``).

Kassiola & Kovner's Eq. 4.1.4 (Lenstool's ``mdci05``), used before, is 0/0 on the minor axis at
y' = 2 c sqrt(eps) for c = ra and c = rs: NaN exactly there and garbage next to it. The Hessian is now
the closed-form derivative of the arctan / arctanh deflections (Keeton 2001; ``_pie_hessian_unit``),
with the dPIE difference PIE(ra) - PIE(rs) formed without cancellation outside rs
(``_pie_hessian_unit_difference``).

The reference values are pinned (mpmath is not a test dependency). They were generated with mpmath 1.3
at 50 digits as ``mpmath.diff`` of the closed arctan / arctanh deflection
(1 - eps) / e (arctan(e x' / (psi + s)), arctanh(e y' / (psi + q^2 s))), s = c (1 + eps),
psi = sqrt(q^2 (s^2 + x'^2) + y'^2) (dPIE: PIE(ra) - PIE(rs), unit b0), evaluated on the float64 inputs
the tests form below; that deflection was checked against Kassiola & Kovner's complex-log Eq. 4.1.2 at
50 digits at generic points.
"""

import importlib.util

import numpy as np
import pytest

import autogalaxy as ag
from autogalaxy.profiles.mass.total import dual_pseudo_isothermal_mass as dpie

requires_jax = pytest.mark.skipif(
    importlib.util.find_spec("jax") is None,
    reason="requires jax",
)

RA = 0.5
RS = 10.0
OFFSETS = (1.0e-12, 1.0e-9, 1.0e-6, 1.0e-3)


def _backends():
    return [
        pytest.param("numpy", id="numpy"),
        pytest.param("jax", id="jax", marks=requires_jax),
    ]


def _eps(q):
    return (1.0 - q) / (1.0 + q)


def _helper_hessian(kind, x, y, eps, backend):
    """(hxx, hxy, hyy) of the unit PIE (core RA) or dPIE (RA, RS) at frame coordinates (x, y)."""
    if backend == "numpy":
        xp = np
    else:
        import jax.numpy as jnp

        xp = jnp

    def evaluate():
        xs = xp.array([x], dtype=float)
        ys = xp.array([y], dtype=float)
        if kind == "pie":
            hxx, hxy, hyx, hyy = dpie._mdci05(xs, ys, eps, RA, 1.0, xp=xp)
        else:
            hxx, hxy, hyx, hyy = dpie._mdci05f(xs, ys, eps, RA, RS, xp=xp)
        assert float(np.asarray(hxy)[0]) == float(np.asarray(hyx)[0])
        return np.array([float(np.asarray(h)[0]) for h in (hxx, hxy, hyy)])

    if backend == "numpy":
        return evaluate()

    import jax

    with jax.enable_x64(True):
        return evaluate()


def _close(h, ref, rtol=1.0e-12):
    ref = np.asarray(ref, dtype=float)
    return np.max(np.abs(h - ref)) <= rtol * np.max(np.abs(ref))


# fmt: off
# q, minor-axis point of c, offset axis, offset, dPIE (hxx, hxy, hyy), PIE(ra) (hxx, hxy, hyy)
MINOR_AXIS_REFERENCE = [
    (0.2, "ra", "y", 0, (0.18341505018420505, 0.0, 0.11945636358006845), (0.19999999999999995, 0.0, 0.19999999999999996)),
    (0.2, "ra", "y", 1e-9, (0.18341505006682587, 0.0, 0.11945636323387907), (0.19999999988242445, 0.0, 0.19999999964727345)),
    (0.2, "ra", "x", 1e-6, (0.18341505018412735, -1.1737918416131614e-7, 0.1194563635801348), (0.19999999999992219, -1.1757550765354511e-7, 0.2000000000000662)),
    (0.2, "ra", "y", -1e-3, (0.18353249575334575, 0.0, 0.11980303205882649), (0.20011764178152831, 0.0, 0.20035320229926748)),
    (0.2, "rs", "y", 0, (0.0094203618801318936, 0.0, -0.0090090104204773747), None),
    (0.2, "rs", "y", 1e-9, (0.0094203618792944398, 0.0, -0.0090090104197139706), None),
    (0.2, "rs", "x", 1e-6, (0.0094203618801318359, -8.3745367237666219e-10, -0.0090090104204773171), None),
    (0.2, "rs", "y", -1e-3, (0.0094211993914370101, 0.0, -0.0090097738733025848), None),
    (0.6, "ra", "y", 0, (0.56253118939237935, 0.0, 0.53769029482195975), (0.6, 0.0, 0.6)),
    (0.6, "ra", "y", 1e-9, (0.56253118900850388, 0.0, 0.53769029367071826), (0.59999999961600001, 0.0, 0.59999999884800003)),
    (0.6, "ra", "x", 1e-6, (0.56253118939171907, -3.8387548423723106e-7, 0.53769029482206739), (0.59999999999933952, -3.839999999994888e-7, 0.60000000000010752)),
    (0.6, "ra", "y", -1e-3, (0.56291517232310297, 0.0, 0.53884284327819759), (0.60038410732293294, 0.0, 0.60115330618844564)),
    (0.6, "rs", "y", 0, (0.040541569773027949, 0.0, -0.025594248594839398), None),
    (0.6, "rs", "y", 1e-9, (0.040541569767357791, 0.0, -0.025594248592813448), None),
    (0.6, "rs", "x", 1e-6, (0.040541569773027274, -5.6701572298613192e-9, -0.025594248594838788), None),
    (0.6, "rs", "y", -1e-3, (0.040547240539576207, 0.0, -0.02559627458366028), None),
    (0.99, "ra", "y", 0, (0.94025188440620885, 0.0, 0.93975065350349896), (0.98999999999999999, 0.0, 0.98999999999999999)),
    (0.99, "ra", "y", 1e-9, (0.94025188426726817, 0.0, 0.93975065308667763), (0.98999999986104159, 0.0, 0.98999999958312478)),
    (0.99, "ra", "x", 1e-6, (0.94025188440330786, -1.3894068163430119e-7, 0.93975065350255797), (0.98999999999709863, -1.3895840276715677e-7, 0.98999999999905887)),
    (0.99, "ra", "y", -1e-3, (0.94038988356209753, 0.0, 0.94016472723506994), (0.99013801675204033, 0.0, 0.99041412723098888)),
    (0.99, "rs", "y", 0, (0.44674060150375927, 0.0, 0.11646675635577227), None),
    (0.99, "rs", "y", 1e-9, (0.4467406012705685, 0.0, 0.1164667561744791), None),
    (0.99, "rs", "x", 1e-6, (0.446740601503515, -2.3319074607273763e-7, 0.11646675635587327), None),
    (0.99, "rs", "y", -1e-3, (0.44697389328226679, 0.0, 0.11664819417072239), None),
]

# q, x', y', dPIE (hxx, hxy, hyy), PIE(ra) (hxx, hxy, hyy): far outside rs (where PIE(ra) - PIE(rs)
# cancels to ~ s / r^2 of each piece), generic points, and the circular case.
GENERIC_REFERENCE = [
    (0.7, 3000.0, 4000.0, (1.0328538959460397e-7, -3.5272706094906757e-7, -1.0298328685791173e-7), (0.00011665876815010803, -8.7479545402924478e-5, 6.5629034618199324e-5)),
    (0.7, 0.0, 100000.0, (9.2032938949583724e-10, 0.0, -9.2030153339990763e-10), (8.2352456749556267e-6, 0.0, 4.8442621616975368e-11)),
    (0.7, 10000.0, 0.0, (-9.196186537557892e-8, 0.0, 9.2043078399144595e-8), (4.8440911780996183e-9, 0.0, 0.00011764221452880969)),
    (0.3, 0.3, 0.2, (0.36453807086959173, -0.068759969327250639, 0.98530259455584911), (0.38760224480530428, -0.068774941556709353, 1.0621257100730306)),
    (0.3, -1.7, 0.9, (0.099587092758418521, 0.11113013109350937, 0.23829506097547172), (0.12232213385497247, 0.11149675056167474, 0.31313909660607392)),
    (1.0, 0.6, -0.8, (0.4452567928485314, 0.16386876637396425, 0.34966667913038555), (0.49504330560994028, 0.16398757751993943, 0.39938388538997558)),
]
# fmt: on


@pytest.mark.parametrize("backend", _backends())
def test__hessian_helpers__match_mpmath_at_minor_axis_points(backend):
    """
    At the minor-axis points (0, 2 c sqrt(eps)), c = ra and c = rs, and next to them, the Hessian is
    finite and equals the 50-digit reference (Kassiola & Kovner's Eq. 4.1.4 gave NaN at the point).
    """
    for q, c, axis, offset, dpie_ref, pie_ref in MINOR_AXIS_REFERENCE:
        eps = _eps(q)
        y0 = 2.0 * (RA if c == "ra" else RS) * np.sqrt(eps)
        x, y = (offset, y0) if axis == "x" else (0.0, y0 + offset)

        h = _helper_hessian("dpie", x, y, eps, backend)
        assert np.all(np.isfinite(h))
        assert _close(h, dpie_ref), (q, c, axis, offset, h, dpie_ref)

        if pie_ref is not None:
            h = _helper_hessian("pie", x, y, eps, backend)
            assert np.all(np.isfinite(h))
            assert _close(h, pie_ref), (q, c, axis, offset, h, pie_ref)


@pytest.mark.parametrize("backend", _backends())
def test__hessian_helpers__match_mpmath_far_outside_rs_and_at_generic_points(backend):
    """
    Far outside rs the dPIE Hessian is ~ s / r^2 of each PIE piece; the difference form keeps full
    relative precision there (the plain difference of the pieces loses log10(r / rs) digits).
    """
    for q, x, y, dpie_ref, pie_ref in GENERIC_REFERENCE:
        eps = _eps(q)

        assert _close(_helper_hessian("dpie", x, y, eps, backend), dpie_ref), (q, x, y)
        assert _close(_helper_hessian("pie", x, y, eps, backend), pie_ref), (q, x, y)


def _frame_to_observer(profile, x_frame, y_frame):
    """Observer (y, x) of frame points (x', y'), with the profile's centre and position angle."""
    _, angle = ag.convert.axis_ratio_and_angle_from(ell_comps=profile.ell_comps)
    phi = np.deg2rad(angle)
    c, s = np.cos(phi), np.sin(phi)
    x = c * x_frame - s * y_frame + profile.centre[1]
    y = s * x_frame + c * y_frame + profile.centre[0]
    return np.stack([y, x], axis=1), np.array([[c, s], [-s, c]])


def _minor_axis_points(eps):
    """Frame (x', y'): the points 2 c sqrt(eps), c = ra, rs, offsets from them in y' and x', generic points."""
    xs, ys = [], []
    for c in (RA, RS):
        y0 = 2.0 * c * np.sqrt(eps)
        xs.append(0.0)
        ys.append(y0)
        for offset in OFFSETS:
            xs += [0.0, 0.0, offset]
            ys += [y0 + offset, y0 - offset, y0]
    xs += [0.7, -2.0, 40.0]
    ys += [0.3, 1.1, -25.0]
    return np.array(xs), np.array(ys)


@requires_jax
@pytest.mark.parametrize("backend", _backends())
@pytest.mark.parametrize("q", [0.2, 0.5, 0.99])
@pytest.mark.parametrize("angle", [0.0, 37.0, 120.0])
def test__analytical_hessian_2d_from__matches_jacfwd_of_deflections(backend, q, angle):
    """
    ``analytical_hessian_2d_from`` (components in the profile's frame, as before) equals ``jax.jacfwd`` of
    ``deflections_yx_2d_from`` (observer frame) rotated into the profile frame, to 1e-8 relative, at and
    next to the minor-axis points for c = ra and c = rs, for PIEMass and dPIEMassB0.
    """
    import jax
    import jax.numpy as jnp

    ell_comps = ag.convert.ell_comps_from(axis_ratio=q, angle=angle)
    profiles = [
        ag.mp.PIEMass(centre=(0.1, -0.2), ell_comps=ell_comps, ra=RA, b0=1.3),
        ag.mp.dPIEMassB0(centre=(0.1, -0.2), ell_comps=ell_comps, ra=RA, rs=RS, b0=1.3),
    ]

    with jax.enable_x64(True):
        for profile in profiles:
            x_frame, y_frame = _minor_axis_points(float(profile._ellip()))
            points, rotation = _frame_to_observer(profile, x_frame, y_frame)

            def total_deflection(p):
                grid = ag.Grid2DIrregular(values=p, xp=jnp)
                return jnp.sum(
                    profile.deflections_yx_2d_from(grid=grid, xp=jnp).array, axis=0
                )

            # Each point's deflection depends on that point only: d(sum alpha)/d p_i is its Jacobian.
            jac = np.asarray(
                jax.jacfwd(total_deflection)(jnp.asarray(points))
            )  # [(ay, ax), i, (y, x)]
            hess_obs = np.stack(
                [
                    np.stack([jac[1, :, 1], jac[1, :, 0]], axis=-1),
                    np.stack([jac[0, :, 1], jac[0, :, 0]], axis=-1),
                ],
                axis=1,
            )  # [i, (x, y), (x, y)]
            ref = np.einsum("ab,ibc,dc->iad", rotation, hess_obs, rotation)

            xp = np if backend == "numpy" else jnp
            hyy, hxy, hyx, hxx = [
                np.asarray(getattr(h, "array", h))
                for h in profile.analytical_hessian_2d_from(
                    grid=ag.Grid2DIrregular(values=points), xp=xp
                )
            ]
            h = np.stack([np.stack([hxx, hxy], -1), np.stack([hyx, hyy], -1)], axis=1)

            assert np.all(np.isfinite(h))
            scale = np.max(np.abs(ref), axis=(1, 2))
            err = np.max(np.abs(h - ref), axis=(1, 2)) / scale
            assert np.max(err) < 1.0e-8, (type(profile).__name__, q, angle, err)


@pytest.mark.parametrize("backend", _backends())
def test__analytical_hessian_2d_from__dpie_mass_and_zero_ellipticity(backend):
    """
    ``dPIEMass`` inherits ``dPIEMassB0``'s Hessian; at ell_comps = (0, 0) the elliptical dPIE equals
    ``dPIEMassB0Sph`` exactly (no 1e-5 ellipticity floor).
    """
    grid = ag.Grid2DIrregular(
        [(0.0, 0.3), (1.0e-9, 0.0), (0.3, 0.7), (-0.5, 0.2), (2.0, -1.0), (0.0, 40.0)]
    )

    def hessian(profile):
        if backend == "numpy":
            h = profile.analytical_hessian_2d_from(grid=grid)
            return np.array([np.asarray(getattr(v, "array", v)) for v in h])
        import jax
        import jax.numpy as jnp

        with jax.enable_x64(True):
            h = profile.analytical_hessian_2d_from(grid=grid, xp=jnp)
            return np.array([np.asarray(getattr(v, "array", v)) for v in h])

    lenstool = ag.mp.dPIEMass(
        centre=(0.1, 0.0), ellipticity=0.3, angle_pos=40.0, r_core=0.15, r_cut=12.0
    )
    internal = ag.mp.dPIEMassB0(
        centre=lenstool.centre,
        ell_comps=lenstool.ell_comps,
        ra=lenstool.ra,
        rs=lenstool.rs,
        b0=lenstool.b0,
    )
    assert np.all(np.isfinite(hessian(lenstool)))
    assert hessian(lenstool) == pytest.approx(hessian(internal), rel=1.0e-14)

    elliptical = ag.mp.dPIEMassB0(ell_comps=(0.0, 0.0), ra=0.05, rs=5.0, b0=0.3)
    spherical = ag.mp.dPIEMassB0Sph(ra=0.05, rs=5.0, b0=0.3)
    far = np.array([0, 2, 3, 4, 5])  # dPIEMassB0Sph's closed form cancels at r = 1e-9
    assert hessian(elliptical)[:, far] == pytest.approx(
        hessian(spherical)[:, far], rel=1.0e-12, abs=1.0e-14
    )

    # At r = 1e-9 << ra the Hessian is the central convergence kappa_0 times the identity.
    kappa_0 = 0.3 / 2.0 * 5.0 / (5.0 - 0.05) * (1.0 / 0.05 - 1.0 / 5.0)
    hyy, hxy, hyx, hxx = hessian(elliptical)[:, 1]
    assert hxx == pytest.approx(kappa_0, rel=1.0e-14)
    assert hyy == pytest.approx(kappa_0, rel=1.0e-14)
    assert hxy == 0.0


@pytest.mark.parametrize("backend", _backends())
def test__analytical_hessian_2d_from__centre(backend):
    """
    A cored PIEMass is regular at its centre: psi_xx = b0 (1 - eps) / (s (1 + q)) = q psi_yy,
    s = ra (1 + eps), so (psi_xx + psi_yy) / 2 = b0 / (2 ra), the central convergence. A zero core diverges like 1 / r: psi_xx = psi_yy = inf (the convergence
    is infinite there) and psi_xy = 0, so the magnification is 0; main gave NaN.
    """
    if backend == "numpy":
        xp = np
    else:
        import jax.numpy as jnp

        xp = jnp

    def run():
        grid = ag.Grid2D.uniform(shape_native=(3, 3), pixel_scales=0.1)
        centre = 4

        eps = 0.2
        q = _eps(eps)  # (1 - eps) / (1 + eps)
        cored = ag.mp.PIEMass(ell_comps=(0.0, eps), ra=0.5, b0=1.3)
        hyy, hxy, hyx, hxx = [
            np.asarray(getattr(h, "array", h))
            for h in cored.analytical_hessian_2d_from(grid=grid, xp=xp)
        ]
        expected = 1.3 * (1.0 - eps) / (0.5 * (1.0 + eps) * (1.0 + q))
        assert hxx[centre] == pytest.approx(expected, rel=1.0e-14)
        assert hyy[centre] == pytest.approx(expected / q, rel=1.0e-14)
        assert hxy[centre] == 0.0
        assert (hxx[centre] + hyy[centre]) / 2.0 == pytest.approx(1.3 / (2.0 * 0.5))

        for profile in [
            ag.mp.PIEMass(ell_comps=(0.1, 0.2), ra=0.0, b0=1.3),
            ag.mp.dPIEMassB0(ell_comps=(0.1, 0.2), ra=0.0, rs=5.0, b0=1.3),
        ]:
            hyy, hxy, hyx, hxx = [
                np.asarray(getattr(h, "array", h))
                for h in profile.analytical_hessian_2d_from(grid=grid, xp=xp)
            ]
            assert hxx[centre] == np.inf and hyy[centre] == np.inf
            assert hxy[centre] == 0.0 and hyx[centre] == 0.0
            others = np.arange(9) != centre
            assert np.all(np.isfinite(np.stack([hxx, hxy, hyy])[:, others]))

            magnification = np.asarray(
                profile.analytical_magnification_2d_from(grid=grid, xp=xp).array
            )
            assert magnification[centre] == 0.0
            assert np.all(np.isfinite(magnification))

    if backend == "numpy":
        run()
    else:
        import jax

        with jax.enable_x64(True):
            run()


@requires_jax
def test__analytical_hessian_2d_from__jax_gradient_finite_at_minor_axis_points():
    """
    Under ``jax.jit``, the gradient of the Hessian with respect to (ell_comps, ra, rs, b0) at the
    minor-axis points is finite and matches central differences.
    """
    import jax
    import jax.numpy as jnp

    with jax.enable_x64(True):
        eps = 1.0 / 3.0
        points = jnp.array(
            [[2.0 * RA * np.sqrt(eps), 0.0], [2.0 * RS * np.sqrt(eps), 0.0], [0.3, 0.2]]
        )

        def total(p):
            profile = ag.mp.dPIEMassB0(
                centre=(0.0, 0.0), ell_comps=(p[0], p[1]), ra=p[2], rs=p[3], b0=p[4]
            )
            grid = ag.Grid2DIrregular(values=points, xp=jnp)
            return sum(
                jnp.sum(h)
                for h in profile.analytical_hessian_2d_from(grid=grid, xp=jnp)
            )

        p = jnp.array([0.0, eps, RA, RS, 1.0])
        gradient = np.asarray(jax.jit(jax.grad(total))(p))
        assert np.all(np.isfinite(gradient))

        step = 1.0e-6
        central = np.array(
            [
                (total(p.at[i].add(step)) - total(p.at[i].add(-step))) / (2.0 * step)
                for i in range(5)
            ]
        )
        assert gradient == pytest.approx(central, rel=1.0e-6, abs=1.0e-8)
