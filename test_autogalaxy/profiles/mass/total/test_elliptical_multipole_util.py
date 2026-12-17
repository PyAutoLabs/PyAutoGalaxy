"""
Accuracy of the elliptical multipole solvers over the axis ratios and slopes of a lens model.

The fields are compared with a converged ordinary expansion, and its coefficients with independent
quadrature. The radii span six decades, and errors are relative to the largest value at each radius so
that angular zeros do not matter. Derived from the tests of ``eplmp`` by Leon Roman Ecker.
"""

import numpy as np
import pytest
from scipy.integrate import quad

from autogalaxy.profiles.mass.total.elliptical_multipole_util import (
    OrdinaryFourierMultipole,
    WeightedFourierMultipole,
)

Q_VALUES = (0.3, 0.5, 0.9, 0.999999, 1.0)
GAMMAS = (1.2, 1.5, 2 - 1e-8, 2.0, 2 + 1e-8, 2.5, 2.8)


@pytest.fixture(scope="module")
def backends():
    return (
        OrdinaryFourierMultipole(192, 4096),
        OrdinaryFourierMultipole(96, 2048),
        WeightedFourierMultipole(96, 2048),
    )


@pytest.mark.parametrize("m", (1, 3, 4))
def test__fields__match_converged_reference_over_prior_domain(backends, m):
    reference, ordinary, weighted = backends
    phi = np.linspace(-np.pi, np.pi, 37, endpoint=False) + 0.019
    radius = np.geomspace(1e-3, 1e3, 7)[:, None]
    x, y = radius * np.cos(phi), radius * np.sin(phi)
    for q in Q_VALUES:
        for gamma in GAMMAS:
            p = dict(m=m, q=q, gamma=gamma, theta_E=1.13, a_cos=0.019, a_sin=-0.013)
            ref = reference._fields(x, y, xp=np, **p)
            for name, backend in (("ordinary", ordinary), ("weighted", weighted)):
                actual = backend._fields(x, y, xp=np, **p)
                for value, expected in zip(actual, ref):
                    # Normalize separately at each radius so outer pixels
                    # cannot hide inner-radius failures (or vice versa).
                    scale = np.maximum(
                        np.max(np.abs(expected), axis=-1, keepdims=True), 1e-15
                    )
                    error = np.max(np.abs(value - expected) / scale)
                    assert error < 2e-7, (name, m, q, gamma, error)


@pytest.mark.parametrize("m", (1, 3, 4))
@pytest.mark.parametrize("q", Q_VALUES)
def test__coefficients__match_independent_quadrature(backends, m, q):
    ordinary = backends[1]
    n, a, b = ordinary.coefficients(m=m, q=q, gamma=2.3, a_cos=1.0, a_sin=1.0)
    for harmonic in (n[0], n[2], n[-1]):

        def source(angle, sine):
            scale = np.sqrt(q * np.cos(angle) ** 2 + np.sin(angle) ** 2 / q)
            varphi = np.arctan2(np.sin(angle), q * np.cos(angle))
            return scale ** (-1.3) * (
                np.sin(m * varphi) if sine else np.cos(m * varphi)
            )

        factor = 1 / (2 * np.pi) if harmonic == 0 else 1 / np.pi
        ac = (
            factor
            * quad(
                lambda t: source(t, False) * np.cos(harmonic * t),
                -np.pi,
                np.pi,
                epsabs=1e-11,
                limit=300,
            )[0]
        )
        bs = (
            quad(
                lambda t: source(t, True) * np.sin(harmonic * t),
                -np.pi,
                np.pi,
                epsabs=1e-11,
                limit=300,
            )[0]
            / np.pi
        )
        index = np.flatnonzero(n == harmonic)[0]
        np.testing.assert_allclose(
            [a[index], b[index]], [ac, bs], atol=2e-11, rtol=1e-9
        )
