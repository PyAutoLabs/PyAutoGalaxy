"""
Every mass profile must be finite at, and next to, its own centre (PyAutoGalaxy#769).

Parametrised over every concrete mass profile exported by ``ag.mp`` (the same registry and
representative parameters as ``centre_audit.py``, which prints the full audit table). Each check is
a separate test so a fix shows up as one ``xfail`` turning into a pass:

- ``deflections_yx_2d_from`` is finite at r = 0, in NumPy and in JAX float64;
- it is finite at radii 1e-12" to 1e-3" along the x axis and the diagonal, in NumPy and JAX;
- ``jax.grad`` of the summed deflections with respect to the profile centre (the same as with
  respect to the grid point) is finite at r = 0;
- ``potential_2d_from`` is finite at r = 0, in NumPy (profiles whose potential is not implemented
  are skipped).
- ``jax.grad`` of the summed deflections at an off-centre point with respect to ``ell_comps`` is
  finite at ``ell_comps = (0, 0)``, where ``sqrt(e1^2 + e2^2)`` has a 0/0 derivative
  (PyAutoGalaxy#774).

NumPy-only profiles (``NUMPY_ONLY``, scipy quadrature) skip the JAX checks of the profile itself.

Profiles that fail a check on ``main`` today are listed in ``KNOWN_FAILURES`` and run as
``xfail(strict=True)``: the test suite stays green, and fixing a profile without removing it from
the list fails loudly, so the list can only shrink.
"""

import importlib.util
import inspect

import numpy as np
import pytest

import autogalaxy as ag

from test_autogalaxy.profiles.mass.centre_audit import (
    RADII,
    axis_points,
    diagonal_points,
    kwargs_for,
    profile_classes,
)

requires_jax = pytest.mark.skipif(
    importlib.util.find_spec("jax") is None,
    reason="requires jax",
)

CLASSES = profile_classes()

# (profile, check) pairs that fail on main, run as strict xfails. Empty since PyAutoGalaxy#774: the
# phase 1 audit list (5a2968f, PyAutoGalaxy#769) was cleared by phase 2 (cored dPIE, NFW / cNFW /
# tNFW spherical families, elliptical NFW), phase 3 PR 1 (power-law family, isothermal, sheets,
# point mass, dPIEPotential; PyAutoGalaxy#771) and phase 3 PR 2 (Kaplinghat / Yang small radii, the
# potential at the centre of NFWSph, dPIEMass and PowerLawCore; PyAutoGalaxy#774). A new failure
# goes here with the issue that tracks it.
KNOWN_FAILURES = {
    "centre_np": set(),
    "centre_jax": set(),
    "small_radii_np": set(),
    "small_radii_jax": set(),
    "grad_centre": set(),
    # The potential at r = 0 (NumPy), which must be finite for every profile.
    "psi_centre_np": set(),
}

# Profiles computed by scipy quadrature, which JAX cannot trace; they are documented as NumPy-only.
# Their JAX checks are skipped, not xfailed: making them traceable is a separate task.
NUMPY_ONLY = {
    "IsothermalCore",
    "KaplinghatCoredNFWMCRLudlowSph",
    "KaplinghatCoredNFWSph",
    "PowerLawCore",
    "YangSIDMMCRLudlowSph",
    "YangSIDMSph",
}
NUMPY_ONLY_CHECKS = {"small_radii_jax", "grad_centre"}
NUMPY_ONLY_REASON = (
    "NumPy-only profile (scipy quadrature, not JAX-traceable); making it traceable is "
    "draft/bug/autogalaxy/make_the_six_jax_untraceable_mass_profiles.md"
)


def _params(check):
    params = []
    for name, cls in CLASSES:
        marks = []
        if name in KNOWN_FAILURES[check]:
            marks.append(
                pytest.mark.xfail(strict=True, reason="PyAutoGalaxy#769: fails on main")
            )
        if check in NUMPY_ONLY_CHECKS and name in NUMPY_ONLY:
            marks.append(pytest.mark.skip(reason=NUMPY_ONLY_REASON))
        params.append(pytest.param(name, cls, id=name, marks=marks))
    return params


def _deflections(profile, points, xp=np):
    grid = ag.Grid2DIrregular(values=[tuple(p) for p in points])
    if xp is np:
        return np.asarray(profile.deflections_yx_2d_from(grid=grid))
    return np.asarray(profile.deflections_yx_2d_from(grid=grid, xp=xp).array)


@pytest.mark.parametrize("name, cls", _params("centre_np"))
def test__deflections_finite_at_centre__numpy(name, cls):
    profile = cls(**kwargs_for(name, cls))

    deflections = _deflections(profile, np.array([[0.0, 0.0]]))

    assert np.all(np.isfinite(deflections))


@requires_jax
@pytest.mark.parametrize("name, cls", _params("centre_jax"))
def test__deflections_finite_at_centre__jax(name, cls):
    import jax
    import jax.numpy as jnp

    with jax.enable_x64(True):
        profile = cls(**kwargs_for(name, cls))
        deflections = _deflections(profile, np.array([[0.0, 0.0]]), xp=jnp)

    assert np.all(np.isfinite(deflections))


@pytest.mark.parametrize("name, cls", _params("small_radii_np"))
def test__deflections_finite_and_nonzero_at_small_radii__numpy(name, cls):
    profile = cls(**kwargs_for(name, cls))

    for points in (axis_points(RADII), diagonal_points(RADII)):
        deflections = _deflections(profile, points)
        magnitude = np.hypot(deflections[:, 0], deflections[:, 1])

        assert np.all(np.isfinite(magnitude))
        assert np.all(magnitude > 0.0)


@requires_jax
@pytest.mark.parametrize("name, cls", _params("small_radii_jax"))
def test__deflections_finite_and_nonzero_at_small_radii__jax(name, cls):
    import jax
    import jax.numpy as jnp

    with jax.enable_x64(True):
        profile = cls(**kwargs_for(name, cls))
        for points in (axis_points(RADII), diagonal_points(RADII)):
            deflections = _deflections(profile, points, xp=jnp)
            magnitude = np.hypot(deflections[:, 0], deflections[:, 1])

            assert np.all(np.isfinite(magnitude))
            assert np.all(magnitude > 0.0)


@requires_jax
@pytest.mark.parametrize("name, cls", _params("grad_centre"))
def test__jax_grad_wrt_centre_finite_at_centre(name, cls):
    import jax
    import jax.numpy as jnp

    kwargs = kwargs_for(name, cls)
    if "centre" not in kwargs:
        pytest.skip("profile has no centre")

    grid = ag.Grid2DIrregular(values=[(0.0, 0.0)])

    def summed(centre):
        profile = cls(**{**kwargs, "centre": (centre[0], centre[1])})
        return jnp.sum(profile.deflections_yx_2d_from(grid=grid, xp=jnp).array)

    with jax.enable_x64(True):
        gradient = np.asarray(jax.grad(summed)(jnp.zeros(2, dtype=jnp.float64)))

    assert np.all(np.isfinite(gradient))


@pytest.mark.parametrize("name, cls", _params("psi_centre_np"))
def test__potential_finite_at_centre__numpy(name, cls):
    profile = cls(**kwargs_for(name, cls))
    grid = ag.Grid2DIrregular(values=[(0.0, 0.0)])

    try:
        potential = np.asarray(profile.potential_2d_from(grid=grid))
    except NotImplementedError:
        pytest.skip("potential_2d_from is not implemented for this profile")

    assert np.all(np.isfinite(potential))


ELLIPTICAL = [
    (name, cls)
    for name, cls in CLASSES
    if "ell_comps" in inspect.signature(cls.__init__).parameters
    and name not in NUMPY_ONLY
]


# Profiles that cannot take traced ell_comps at all (not a centre issue): skipped with the reason.
ELL_COMPS_NOT_TRACEABLE = {
    "PowerLawBroken": "computes its axis ratio with NumPy in __init__, so ell_comps cannot be traced",
}


@requires_jax
@pytest.mark.parametrize(
    "name, cls",
    [
        pytest.param(
            name,
            cls,
            id=name,
            marks=(
                [pytest.mark.skip(reason=ELL_COMPS_NOT_TRACEABLE[name])]
                if name in ELL_COMPS_NOT_TRACEABLE
                else []
            ),
        )
        for name, cls in ELLIPTICAL
    ],
)
def test__jax_grad_wrt_ell_comps_finite_at_zero_ellipticity(name, cls):
    import jax
    import jax.numpy as jnp

    kwargs = kwargs_for(name, cls)
    grid = ag.Grid2DIrregular(values=[(0.3, 0.7), (-0.5, 0.2)])

    def summed(ell_comps):
        profile = cls(**{**kwargs, "ell_comps": (ell_comps[0], ell_comps[1])})
        return jnp.sum(profile.deflections_yx_2d_from(grid=grid, xp=jnp).array)

    with jax.enable_x64(True):
        gradient = np.asarray(jax.grad(summed)(jnp.zeros(2, dtype=jnp.float64)))

    assert np.all(np.isfinite(gradient))
