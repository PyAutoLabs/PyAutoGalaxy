"""
Audit of every concrete mass profile at, and next to, its own centre (PyAutoGalaxy#769, phase 1).

For each profile this evaluates, with the profile centred on the origin:

- ``deflections_yx_2d_from`` at r = 0 and at radii 1e-12" to 1e-3" along the x axis and the
  diagonal, in NumPy float64 and JAX float64;
- ``convergence_2d_from`` and ``potential_2d_from`` at r = 0;
- ``jax.grad`` of the summed deflections at r = 0 and r = 1e-9", taken with respect to the
  profile centre (equivalent to the gradient with respect to the grid point) and to every other
  free parameter.

and flags NaN / inf, exact zeros at r > 0 (cancellation), and abrupt changes in the log-log slope
of |alpha|(r) (jumps, false cores, precision loss).

PyAutoGalaxy#819 adds the isolated off-centre points where a closed form has a removable 0/0
(``off_centre_points``): the minor-axis points at 2 c sqrt(eps) of the elliptical dPIE family (c = ra
and c = rs) and the foci (+-e r_s, 0) of the elliptical NFW family. The deflection and ``jax.grad``
are checked for NaN / inf at each of them and at offsets of 1e-12" to 1e-3" in both axes (their
accuracy is tested in ``test_off_centre_singularities.py``). It changes no library code; run it with

    python test_autogalaxy/profiles/mass/centre_audit.py [--markdown]
"""

import inspect
import sys
import warnings

import numpy as np

import autogalaxy as ag

warnings.filterwarnings("ignore")

RADII = np.logspace(-12.0, -3.0, 19)

SKIP = {
    "MassProfile",  # abstract base
    "ExternalShear",  # no centre
    "GaussianRandomField",
    "InputDeflections",
    "InputPotential",
}

# Representative parameters where the class defaults are not a meaningful profile.
OVERRIDES = {
    "dPIEMassB0Sph": dict(ra=0.05, rs=5.0, b0=0.3),
    "dPIEMassB0": dict(ell_comps=(0.1, 0.05), ra=0.05, rs=5.0, b0=0.3),
    "dPIEPotentialSph": dict(ra=0.05, rs=5.0, b0=0.3),
    "dPIEPotential": dict(ell_comps=(0.1, 0.05), ra=0.05, rs=5.0, b0=0.3),
    "PIEMass": dict(ell_comps=(0.1, 0.05), ra=0.05, b0=0.3),
    "NFWSph": dict(kappa_s=0.25, scale_radius=100.0),
    "Isothermal": dict(ell_comps=(0.0, 0.111111), einstein_radius=1.6),
    "MassSheet": dict(kappa=0.1),
    "MassSheetFrame": dict(profile_list=[ag.mp.Isothermal(ell_comps=(0.1, 0.05), einstein_radius=1.0)]),
    "ExternalPotential": dict(gamma_1=0.05, gamma_2=0.02, tau_1=0.01, tau_2=0.01, delta_1=0.01, delta_2=0.01),
    "PowerLawMultipole": dict(multipole_comps=(0.05, 0.02)),
    "PowerLawMultipoleElliptical": dict(multipole_comps=(0.05, 0.02)),
    "PointMass": dict(einstein_radius=1.0),
}

ELLIPTICAL_DEFAULT = (0.1, 0.05)


def profile_classes():
    from autogalaxy.profiles.mass.abstract.abstract import MassProfile

    classes = []
    for name in sorted(dir(ag.mp)):
        cls = getattr(ag.mp, name)
        if (
            inspect.isclass(cls)
            and issubclass(cls, MassProfile)
            and not inspect.isabstract(cls)
            and name not in SKIP
        ):
            classes.append((name, cls))
    return classes


def kwargs_for(name, cls):
    kwargs = dict(OVERRIDES.get(name, {}))
    params = inspect.signature(cls.__init__).parameters
    if "centre" in params:
        kwargs["centre"] = (0.0, 0.0)
    if "ell_comps" in params and "ell_comps" not in kwargs:
        kwargs["ell_comps"] = ELLIPTICAL_DEFAULT
    return kwargs


def grid_from(points, xp=np):
    return ag.Grid2DIrregular(values=[tuple(p) for p in points])


def axis_points(radii):
    return np.stack([np.zeros_like(radii), radii], axis=1)


def diagonal_points(radii):
    return np.stack([radii, radii], axis=1) / np.sqrt(2.0)


def deflection_magnitude(profile, points, xp=np):
    grid = ag.Grid2DIrregular(values=[tuple(p) for p in points])
    if xp is np:
        d = np.asarray(profile.deflections_yx_2d_from(grid=grid))
    else:
        d = np.asarray(profile.deflections_yx_2d_from(grid=grid, xp=xp).array)
    return np.hypot(d[:, 0], d[:, 1]), d


def slope_flags(radii, mag):
    """Flag points where the log-log slope of |alpha| changes abruptly."""
    with np.errstate(all="ignore"):
        logm = np.log10(mag)
        slope = np.diff(logm) / np.diff(np.log10(radii))
    finite = np.isfinite(slope)
    jumps = []
    for i in range(1, len(slope)):
        if finite[i] and finite[i - 1] and abs(slope[i] - slope[i - 1]) > 0.3:
            jumps.append(radii[i])
    return slope, jumps


def scalar_at_centre(profile, method):
    grid = ag.Grid2DIrregular(values=[(0.0, 0.0)])
    try:
        v = np.asarray(getattr(profile, method)(grid=grid)).ravel()[0]
    except Exception as e:  # noqa: BLE001
        return f"error: {type(e).__name__}"
    return v


def jax_grad_check(name, cls, kwargs, point, centre_only=False):
    """Finite gradient of the summed deflections w.r.t. centre and every float parameter."""
    import jax
    import jax.numpy as jnp

    float_keys = [
        k
        for k, v in kwargs.items()
        if isinstance(v, float) and k not in ("redshift_object", "redshift_source")
    ]
    tuple_keys = [k for k, v in kwargs.items() if isinstance(v, tuple)]
    if centre_only:
        float_keys, tuple_keys = [], ["centre"]

    flat0 = []
    layout = []
    for k in tuple_keys:
        flat0.extend(kwargs[k])
        layout.append((k, len(kwargs[k])))
    for k in float_keys:
        flat0.append(kwargs[k])
        layout.append((k, 0))

    grid = ag.Grid2DIrregular(values=[tuple(point)])

    def f(flat):
        kw = dict(kwargs)
        i = 0
        for k, n in layout:
            if n:
                kw[k] = tuple(flat[i + j] for j in range(n))
                i += n
            else:
                kw[k] = flat[i]
                i += 1
        profile = cls(**kw)
        return jnp.sum(profile.deflections_yx_2d_from(grid=grid, xp=jnp).array)

    try:
        g = np.asarray(jax.grad(f)(jnp.asarray(flat0, dtype=jnp.float64)))
    except Exception as e:  # noqa: BLE001
        return f"error: {type(e).__name__}", None
    names = []
    for k, n in layout:
        names.extend([f"{k}[{j}]" for j in range(n)] if n else [k])
    bad = [n for n, v in zip(names, g) if not np.isfinite(v)]
    return ("ok" if not bad else "NaN: " + ",".join(bad)), g


OFF_CENTRE_OFFSETS = (0.0, 1e-12, 1e-9, 1e-6, 1e-3)


def off_centre_points(profile):
    """
    The (y, x) points away from the centre where the profile's closed form has (or had) a removable
    0/0: the elliptical dPIE family on its minor axis at 2 c sqrt(eps) (c = ra, rs), the elliptical
    NFW family at its foci (+-e r_s, 0). Empty for every other profile.
    """
    import math

    from autogalaxy.profiles.mass.dark.nfw import NFW
    from autogalaxy.profiles.mass.total.dual_pseudo_isothermal_mass import (
        PIEMass,
        dPIEMassB0,
    )

    if not isinstance(profile, (NFW, PIEMass, dPIEMassB0)):
        return []
    ell = tuple(float(v) for v in profile.ell_comps)
    eps = math.hypot(*ell)
    if eps == 0.0:
        return []
    _, angle = ag.convert.axis_ratio_and_angle_from(ell_comps=ell, xp=np)
    phi = math.radians(float(angle))
    if isinstance(profile, NFW):
        e = 2.0 * math.sqrt(eps) / (1.0 + eps) * float(profile.scale_radius)
        frame = [(e, 0.0), (-e, 0.0)]
    else:
        cores = [float(profile.ra)] + ([float(profile.rs)] if hasattr(profile, "rs") else [])
        frame = [(0.0, 2.0 * c * math.sqrt(min(eps, 0.99999))) for c in cores if c > 0.0]
    cy, cx = (float(c) for c in profile.centre)
    return [
        (cy + xf * math.sin(phi) + yf * math.cos(phi), cx + xf * math.cos(phi) - yf * math.sin(phi))
        for xf, yf in frame
    ]


def axis_aligned_kwargs(kwargs):
    """
    The same profile rotated to position angle 0, where `off_centre_points` are exact floating-point
    points (at other angles the rotation rounds them off the singular point by ~1e-16).
    """
    import math

    aligned = dict(kwargs)
    if "ell_comps" in aligned:
        aligned["ell_comps"] = (0.0, math.hypot(*aligned["ell_comps"]))
    elif "angle_pos" in aligned:
        aligned["angle_pos"] = 0.0
    return aligned


def off_centre_issues(name, cls, kwargs, profile):
    """NaN / inf in the deflection (NumPy, JAX) or its JAX gradient at and next to `off_centre_points`."""
    issues = []
    for kw in (kwargs, axis_aligned_kwargs(kwargs)):
        issues.extend(_off_centre_issues_one(name, cls, kw, cls(**kw)))
    return issues


def _off_centre_issues_one(name, cls, kwargs, profile):
    import jax.numpy as jnp

    issues = []
    for point in off_centre_points(profile):
        pts = [(point[0] + d, point[1]) for d in OFF_CENTRE_OFFSETS] + [
            (point[0], point[1] + d) for d in OFF_CENTRE_OFFSETS[1:]
        ]
        for xp_label, xp in (("np", np), ("jax", jnp)):
            _, d = deflection_magnitude(profile, np.array(pts), xp=xp)
            if not np.all(np.isfinite(d)):
                issues.append(f"NaN/inf off-centre {xp_label} at {point}")
        status, _ = jax_grad_check(name, cls, kwargs, point)
        if status != "ok" and not status.startswith("error"):
            issues.append(f"d/dparams off-centre {point}: {status}")
    return issues


def audit_one(name, cls):
    import jax.numpy as jnp

    row = dict(name=name, module=cls.__module__.split(".")[-1])
    kwargs = kwargs_for(name, cls)
    try:
        profile = cls(**kwargs)
    except Exception as e:  # noqa: BLE001
        row["error"] = f"construct: {type(e).__name__}: {e}"
        return row

    issues = []

    # Exact centre.
    try:
        mag0, d0 = deflection_magnitude(profile, np.array([[0.0, 0.0]]))
        row["alpha0_np"] = d0[0]
        if not np.all(np.isfinite(d0)):
            issues.append("NaN/inf at r=0 (np)")
    except Exception as e:  # noqa: BLE001
        row["alpha0_np"] = None
        issues.append(f"np error at r=0: {type(e).__name__}")

    try:
        mag0j, d0j = deflection_magnitude(profile, np.array([[0.0, 0.0]]), xp=jnp)
        row["alpha0_jax"] = d0j[0]
        if not np.all(np.isfinite(d0j)):
            issues.append("NaN/inf at r=0 (jax)")
    except Exception as e:  # noqa: BLE001
        row["alpha0_jax"] = None
        issues.append(f"jax error at r=0: {type(e).__name__}")

    for method, label in (("convergence_2d_from", "kappa"), ("potential_2d_from", "psi")):
        v = scalar_at_centre(profile, method)
        row[f"{label}0"] = v
        if isinstance(v, str):
            if "NotImplementedError" not in v:
                issues.append(f"{label} r=0 {v}")
        elif not np.isfinite(v):
            issues.append(f"{label} NaN/inf at r=0")

    # Small radii, both directions, numpy + jax.
    for direction, pts in (("axis", axis_points(RADII)), ("diag", diagonal_points(RADII))):
        for xp_label, xp in (("np", np), ("jax", jnp)):
            try:
                mag, _ = deflection_magnitude(profile, pts, xp=xp)
            except Exception as e:  # noqa: BLE001
                issues.append(f"{xp_label} {direction} error: {type(e).__name__}")
                continue
            row[f"mag_{direction}_{xp_label}"] = mag
            nonfinite = RADII[~np.isfinite(mag)]
            if nonfinite.size:
                issues.append(
                    f"NaN/inf {direction} {xp_label} r<={nonfinite.max():.0e}"
                )
            zeros = RADII[mag == 0.0]
            if zeros.size:
                issues.append(f"alpha=0 {direction} {xp_label} r<={zeros.max():.0e}")
            if xp is np:
                ok = np.isfinite(mag) & (mag > 0)
                if ok.sum() > 2:
                    slope, jumps = slope_flags(RADII[ok], mag[ok])
                    row[f"slope_{direction}"] = slope
                    if jumps:
                        issues.append(
                            f"slope break {direction} at r~{', '.join(f'{j:.0e}' for j in jumps[:3])}"
                        )

        try:
            if "mag_axis_np" in row and "mag_axis_jax" in row and direction == "axis":
                a, b = row["mag_axis_np"], row["mag_axis_jax"]
                both = np.isfinite(a) & np.isfinite(b) & (np.abs(a) > 0)
                if both.any():
                    rel = np.max(np.abs(a[both] - b[both]) / np.abs(a[both]))
                    if rel > 1e-6:
                        issues.append(f"np/jax differ {rel:.1e}")
        except Exception:  # noqa: BLE001
            pass

    # Gradients at the centre and just off it.
    if "centre" in kwargs:
        for label, point in (("r=0", (0.0, 0.0)), ("r=1e-9", (0.0, 1e-9))):
            status, _ = jax_grad_check(name, cls, kwargs, point, centre_only=True)
            row[f"grad_centre_{label}"] = status
            if status != "ok":
                issues.append(f"d/dcentre {label}: {status}")
            status, _ = jax_grad_check(name, cls, kwargs, point)
            row[f"grad_params_{label}"] = status
            if status.startswith("error"):
                row["params_not_traceable"] = status
            elif status != "ok":
                bad = ",".join(n for n in status[5:].split(",") if not n.startswith("centre"))
                if bad:
                    issues.append(f"d/dparams {label}: NaN {bad}")

    issues.extend(off_centre_issues(name, cls, kwargs, profile))

    row["issues"] = issues
    return row


def main(markdown=False):
    import jax

    jax.config.update("jax_enable_x64", True)

    rows = [audit_one(name, cls) for name, cls in profile_classes()]

    if markdown:
        print("| Profile | Module | α(0) (np) | Issues |")
        print("|---|---|---|---|")
    for row in rows:
        if "error" in row:
            line = (row["name"], row["module"], "-", row["error"])
        else:
            a0 = row.get("alpha0_np")
            a0s = "-" if a0 is None else f"({a0[0]:.3g}, {a0[1]:.3g})"
            line = (
                row["name"],
                row["module"],
                a0s,
                "; ".join(row["issues"]) if row["issues"] else "clean",
            )
        if markdown:
            print("| " + " | ".join(f"`{line[0]}`" if i == 0 else str(x) for i, x in enumerate(line)) + " |")
        else:
            print(" | ".join(str(x) for x in line))
    return rows


if __name__ == "__main__":
    main(markdown="--markdown" in sys.argv)
