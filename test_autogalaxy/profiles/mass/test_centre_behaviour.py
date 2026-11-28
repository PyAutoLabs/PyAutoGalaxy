"""
Every mass profile must be finite at, and next to, its own centre (PyAutoGalaxy#769).

Parametrised over every concrete mass profile exported by ``ag.mp`` (the same registry and
representative parameters as ``centre_audit.py``, which prints the full audit table). Each check is
a separate test so a fix shows up as one ``xfail`` turning into a pass:

- ``deflections_yx_2d_from`` is finite at r = 0, in NumPy and in JAX float64;
- it is finite at radii 1e-12" to 1e-3" along the x axis and the diagonal, in NumPy and JAX;
- ``jax.grad`` of the summed deflections with respect to the profile centre (the same as with
  respect to the grid point) is finite at r = 0.

Profiles that fail a check on ``main`` today are listed in ``KNOWN_FAILURES`` and run as
``xfail(strict=True)``: the test suite stays green, and fixing a profile without removing it from
the list fails loudly, so the list can only shrink.
"""

import importlib.util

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

# (profile, check) pairs that fail on main at 5a2968f (PyAutoGalaxy#769 phase 1 audit).
KNOWN_FAILURES = {
    "centre_np": {
        "IsothermalCoreSph",
        "PowerLawBroken",
        "PowerLawBrokenSph",
        "PowerLawCoreSph",
        "PowerLawSph",
        "dPIEMassB0Sph",
        "dPIEMassSph",
        "dPIEPotential",
        "dPIEPotentialSph",
    },
    "centre_jax": {
        "IsothermalCoreSph",
        "PowerLawBroken",
        "PowerLawBrokenSph",
        "PowerLawCoreSph",
        "PowerLawSph",
        "dPIEMassB0Sph",
        "dPIEMassSph",
        "dPIEPotential",
        "dPIEPotentialSph",
    },
    "small_radii_np": {
        "IsothermalCoreSph",
        "KaplinghatCoredNFWMCRLudlowSph",
        "KaplinghatCoredNFWSph",
        "NFW",
        "NFWMCRDuffySph",
        "NFWMCRLudlow",
        "NFWMCRLudlowSph",
        "NFWMCRScatterLudlow",
        "NFWMCRScatterLudlowSph",
        "NFWSph",
        "NFWVirialMassConcSph",
        "PowerLawBroken",
        "PowerLawCoreSph",
        "YangSIDMMCRLudlowSph",
        "YangSIDMSph",
        "dPIEMassB0Sph",
        "dPIEMassSph",
    },
    "small_radii_jax": {
        "IsothermalCoreSph",
        "KaplinghatCoredNFWMCRLudlowSph",
        "KaplinghatCoredNFWSph",
        "NFW",
        "NFWMCRDuffySph",
        "NFWMCRLudlow",
        "NFWMCRLudlowSph",
        "NFWMCRScatterLudlow",
        "NFWMCRScatterLudlowSph",
        "NFWSph",
        "NFWVirialMassConcSph",
        "PowerLawCoreSph",
        "YangSIDMMCRLudlowSph",
        "YangSIDMSph",
        "dPIEMassB0Sph",
        "dPIEMassSph",
    },
    "grad_centre": {
        "ExternalPotential",
        "IsothermalCore",
        "IsothermalCoreSph",
        "IsothermalSph",
        "KaplinghatCoredNFWMCRLudlowSph",
        "KaplinghatCoredNFWSph",
        "MassSheet",
        "NFWMCRDuffySph",
        "NFWMCRLudlowSph",
        "NFWMCRScatterLudlowSph",
        "NFWSph",
        "NFWTruncatedMCRDuffySph",
        "NFWTruncatedMCRLudlowSph",
        "NFWTruncatedMCRScatterLudlowSph",
        "NFWTruncatedSph",
        "NFWVirialMassConcSph",
        "PowerLawBroken",
        "PowerLawBrokenSph",
        "PowerLawCore",
        "PowerLawCoreSph",
        "PowerLawMultipole",
        "PowerLawSph",
        "SMBHBinary",
        "YangSIDMMCRLudlowSph",
        "YangSIDMSph",
        "cNFWMCRLudlowSph",
        "cNFWMCRScatterLudlowSph",
        "cNFWSph",
        "dPIEMassB0Sph",
        "dPIEMassSph",
        "dPIEPotential",
        "dPIEPotentialSph",
    },
}


def _params(check):
    params = []
    for name, cls in CLASSES:
        marks = []
        if name in KNOWN_FAILURES[check]:
            marks.append(
                pytest.mark.xfail(strict=True, reason="PyAutoGalaxy#769: fails on main")
            )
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
