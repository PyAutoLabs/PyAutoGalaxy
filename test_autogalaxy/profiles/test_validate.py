"""
Regression tests for PyAutoGalaxy#440 — profile constructor validation (B9, B11,
B12) and the B10 Ell/Sph tolerance pin.

The guard tests are built from @rhayes777's own snippets in the issue body and
assert the *failure*: that the input is rejected at construction with a message
naming the offending parameter, rather than accepted and surfaced as an all-NaN
array or a bare ZeroDivisionError several calls later.

Each finding is paired with a control asserting the valid input still works, so a
guard cannot pass by rejecting everything.

Tests are numpy-only, per phase 1. Tracer-safety is asserted against the
concreteness gate the guards branch on (`autoarray.validate.is_concrete_scalar`)
rather than by importing JAX into the library unit tests.
"""

from functools import partial

import numpy as np
import pytest

import autofit as af
import autogalaxy as ag
from autofit.non_linear.fitness import Fitness
from autogalaxy.profiles import validate


class _NotAConcreteScalar:
    """
    Stand-in for a JAX tracer: not a concrete Python/NumPy scalar, and raises if
    anything resolves it to a bool — exactly as a tracer does inside `jax.jit`.
    """

    def __bool__(self):
        raise AssertionError(
            "a guard compared a non-concrete value — the TracerBoolConversionError path"
        )

    def __lt__(self, other):
        return self

    def __le__(self, other):
        return self

    def __mul__(self, other):
        return self

    def __add__(self, other):
        return self


@pytest.mark.parametrize(
    "constructor",
    [
        lambda: ag.mp.NFW(scale_radius=0.0),
        lambda: ag.lp.Sersic(sersic_index=0.0),
        lambda: ag.lp.Sersic(ell_comps=(1.0, 1.0)),
        lambda: ag.Galaxy(redshift=-1.0),
    ],
)
def test__invalid_model_parameters_are_value_errors_and_fit_exceptions(constructor):
    """
    The same narrow error contract serves direct API calls and model fitting:
    users see ``ValueError`` while PyAutoFit treats the candidate as resampleable.
    """
    with pytest.raises(ag.exc.ModelParameterException) as error:
        constructor()

    assert isinstance(error.value, ValueError)
    assert isinstance(error.value, af.exc.FitException)


def test__invalid_sampled_profile_is_returned_as_a_resample_figure_of_merit():
    """Exercise the PyAutoFit boundary that non-linear searches call."""

    class Model:
        @staticmethod
        def instance_from_vector(vector, xp):
            return ag.lp.Sersic(sersic_index=vector[0])

    class Analysis(af.Analysis):
        @staticmethod
        def log_likelihood_function(instance):
            return 1.0

    fitness = Fitness(
        model=Model(),
        analysis=Analysis(),
        resample_figure_of_merit=-1.0e99,
    )

    assert fitness.call([0.0]) == fitness.resample_figure_of_merit
    assert fitness.call([1.0]) == 1.0


# ======================================================================================
# B9 — scale_radius must be finite and positive
# ======================================================================================


@pytest.mark.parametrize("scale_radius", [0.0, -1.0, float("nan"), float("inf")])
def test__b9__nfw_rejects_non_positive_or_non_finite_scale_radius(scale_radius):
    with pytest.raises(ValueError, match="scale_radius"):
        ag.mp.NFW(scale_radius=scale_radius)


@pytest.mark.parametrize(
    "profile_cls", [ag.mp.NFW, ag.mp.NFWSph, ag.mp.gNFW, ag.mp.gNFWSph, ag.mp.cNFW]
)
def test__b9__every_nfw_family_profile_rejects_a_zero_scale_radius(profile_cls):
    """The reporter named `NFW`; the same hole was open across the halo family."""
    with pytest.raises(ValueError, match="scale_radius"):
        profile_cls(scale_radius=0.0)


def test__b9__control__a_positive_scale_radius_builds_and_returns_finite_deflections():
    grid = ag.Grid2D.uniform(shape_native=(20, 20), pixel_scales=0.1)

    deflections = ag.mp.NFW(scale_radius=1.0).deflections_yx_2d_from(grid=grid)

    assert np.isfinite(np.asarray(deflections)).all()


# ======================================================================================
# B11 — sersic_index must be finite and positive
# ======================================================================================


@pytest.mark.parametrize("sersic_index", [0.0, -1.0, float("nan"), float("inf")])
def test__b11__sersic_rejects_non_positive_or_non_finite_sersic_index(sersic_index):
    with pytest.raises(ValueError, match="sersic_index"):
        ag.lp.Sersic(sersic_index=sersic_index)


def test__b11__the_stellar_mass_sersic_is_guarded_too():
    with pytest.raises(ValueError, match="sersic_index"):
        ag.mp.Sersic(sersic_index=0.0)


def test__b11__control__a_normal_sersic_index_still_produces_a_finite_image():
    grid = ag.Grid2D.uniform(shape_native=(20, 20), pixel_scales=0.1)

    image = ag.lp.Sersic(sersic_index=1.0).image_2d_from(grid=grid)

    assert np.isfinite(np.asarray(image)).all()


# ======================================================================================
# B12 — ell_comps must lie inside the unit circle
# ======================================================================================


@pytest.mark.parametrize("ell_comps", [(2.0, 0.0), (0.0, 2.0), (0.9, 0.9), (1.0, 0.0)])
def test__b12__elliptical_profiles_reject_ell_comps_of_magnitude_one_or_above(
    ell_comps,
):
    """
    `q = (1 - f) / (1 + f)` is a valid axis ratio only for `f < 1`. At `f == 1` the
    ellipse degenerates to `q == 0`; beyond it `q` is negative and meaningless.
    """
    with pytest.raises(ValueError, match="ell_comps"):
        ag.lp.Sersic(ell_comps=ell_comps)


def test__b12__the_guard_is_on_the_shared_elliptical_base_not_one_subclass():
    """`EllProfile` is the single base every elliptical light and mass profile uses."""
    with pytest.raises(ValueError, match="ell_comps"):
        ag.mp.Isothermal(ell_comps=(2.0, 0.0))

    with pytest.raises(ValueError, match="ell_comps"):
        ag.lp.Gaussian(ell_comps=(2.0, 0.0))

    with pytest.raises(ValueError, match="ell_comps"):
        ag.mp.NFW(ell_comps=(2.0, 0.0), scale_radius=1.0)


def test__b12__the_message_reports_the_magnitude():
    with pytest.raises(ValueError) as error:
        ag.lp.Sersic(ell_comps=(3.0, 4.0))

    assert "5.0" in str(error.value)


@pytest.mark.parametrize("ell_comps", [(0.0, 0.0), (0.3, 0.4), (0.0, 0.9)])
def test__b12__control__ell_comps_inside_the_unit_circle_still_build(ell_comps):
    profile = ag.lp.Sersic(ell_comps=ell_comps)

    assert 0.0 < profile.axis_ratio() <= 1.0


# ======================================================================================
# Negative redshift (the PyAutoLens#532 half that lives in this repo)
# ======================================================================================
#
# Filed on PyAutoLens#532 because the reporter reached it through `al.Galaxy`, but
# `al.Galaxy` IS `ag.Galaxy` — the class and its `redshift` assignment live here, so
# the guard belongs here. The `Tracer(galaxies=...)` half of that issue is in
# PyAutoLens.


@pytest.mark.parametrize("redshift", [-0.5, -1.0, float("nan"), float("inf")])
def test__galaxy_rejects_a_negative_or_non_finite_redshift(redshift):
    with pytest.raises(ValueError, match="redshift"):
        ag.Galaxy(redshift=redshift)


def test__control__zero_and_tiny_redshifts_are_still_accepted():
    """
    Zero places a galaxy at the observer and is legitimate. `1e-12` was flagged by the
    reporter as degenerate, but it is not *invalid* — rejecting it would break
    single-plane work where the redshift is a label, so it stays accepted.
    """
    assert ag.Galaxy(redshift=0.0).redshift == 0.0
    assert ag.Galaxy(redshift=1e-12).redshift == 1e-12


def test__control__a_lens_redshift_above_the_source_redshift_still_constructs():
    """
    PHASE 4 GUARD-RAIL — deliberately pinning today's permissive behaviour.

    `z_lens > z_source` must NOT raise: multi-plane lensing genuinely supports
    geometries that look inverted under two-plane naming. Whether it should even
    *warn* is an open question put to @rhayes777 on PyAutoLens#532. This test exists
    so that phase 4 cannot quietly turn it into an error.
    """
    lens = ag.Galaxy(redshift=1.0, mass=ag.mp.IsothermalSph(einstein_radius=1.0))
    source = ag.Galaxy(redshift=0.5, bulge=ag.lp.Sersic(intensity=1.0))

    assert lens.redshift == 1.0
    assert source.redshift == 0.5


# ======================================================================================
# Tracer safety
# ======================================================================================


def test__guards_pass_through_non_concrete_values__never_compare_them():
    tracer_like = _NotAConcreteScalar()

    validate.validate_scale_radius(scale_radius=tracer_like)
    validate.validate_sersic_index(sersic_index=tracer_like)
    validate.validate_ell_comps(ell_comps=(tracer_like, tracer_like))


def test__profile_constructors_accept_tracer_like_parameters():
    """Profile parameters are free model parameters; under a trace they arrive traced."""
    tracer_like = _NotAConcreteScalar()

    assert ag.mp.NFW(scale_radius=tracer_like).scale_radius is tracer_like
    assert ag.lp.Sersic(sersic_index=tracer_like).sersic_index is tracer_like
    assert ag.lp.Sersic(ell_comps=(tracer_like, tracer_like)).ell_comps == (
        tracer_like,
        tracer_like,
    )


# ======================================================================================
# B10 — Isothermal(ell_comps=(0,0)) vs IsothermalSph agreement, pinned at a tolerance
# ======================================================================================
#
# These two are analytically identical: the elliptical form at zero ellipticity IS the
# spherical form. Numerically they differ, because the `Ell` form takes a different
# evaluation route even at the degenerate point.
#
# This is a TOLERANCE PIN, not a bug fix. Bit-identity is explicitly not the goal — the
# point is that a future refactor which makes the agreement materially worse gets
# caught. Measured values on `main` at the time of writing are in each test.


def _isothermal_pair():
    ell = ag.mp.Isothermal(ell_comps=(0.0, 0.0), einstein_radius=1.0)
    sph = ag.mp.IsothermalSph(einstein_radius=1.0)
    return ell, sph


def test__b10__deflections_agree_between_elliptical_and_spherical_isothermal():
    """Measured max|diff| = 2.357e-06 (relative 2.36e-06). Pinned an order looser."""
    grid = ag.Grid2D.uniform(shape_native=(40, 40), pixel_scales=0.1)
    ell, sph = _isothermal_pair()

    difference = np.max(
        np.abs(
            np.asarray(ell.deflections_yx_2d_from(grid=grid))
            - np.asarray(sph.deflections_yx_2d_from(grid=grid))
        )
    )

    assert difference < 1.0e-5


def test__b10__convergence_agrees_between_elliptical_and_spherical_isothermal():
    """Measured max|diff| = 1.207e-05 (relative 1.45e-06). Pinned an order looser."""
    grid = ag.Grid2D.uniform(shape_native=(40, 40), pixel_scales=0.1)
    ell, sph = _isothermal_pair()

    difference = np.max(
        np.abs(
            np.asarray(ell.convergence_2d_from(grid=grid))
            - np.asarray(sph.convergence_2d_from(grid=grid))
        )
    )

    assert difference < 1.0e-4


def test__b10__potential_agrees_between_elliptical_and_spherical_isothermal():
    """
    Measured max|diff| = 5.375e-03, which is a **relative** difference of 1.9e-03 —
    three orders of magnitude worse than the deflection and convergence agreement
    above, and NOT part of @rhayes777's original B10 report (he measured deflections
    only).

    This tolerance is therefore deliberately pinned at the currently-observed level
    rather than at a level anyone has argued is scientifically acceptable. It is a
    ratchet: it stops the agreement degrading further, and it is expected to be
    tightened when the potential discrepancy is investigated on its own.
    """
    grid = ag.Grid2D.uniform(shape_native=(40, 40), pixel_scales=0.1)
    ell, sph = _isothermal_pair()

    difference = np.max(
        np.abs(
            np.asarray(ell.potential_2d_from(grid=grid))
            - np.asarray(sph.potential_2d_from(grid=grid))
        )
    )

    assert difference < 1.0e-2


# ---------------------------------------------------------------------------
# `__model_valid__`, which PyAutoFit applies in JAX fits
# ---------------------------------------------------------------------------


def _ell_comps_pairs():
    """
    Pairs over the whole square of two (-1, 1) priors, pairs within a few 1e-16 of a magnitude of 1, and NaN.
    """
    rng = np.random.default_rng(1)
    angles = rng.uniform(0.0, 2.0 * np.pi, 2000)
    radii = 1.0 + rng.integers(-3, 4, 2000) * 2.0**-53

    return np.concatenate(
        [
            rng.uniform(-1.0, 1.0, (500, 2)),
            np.stack([radii * np.sin(angles), radii * np.cos(angles)], axis=1),
            [(0.6, 0.8), (1.0, 0.0), (0.0, -1.0), (0.0, 0.0)],
            [(np.nan, 0.0), (0.0, np.nan), (np.inf, 0.0)],
        ]
    )


def _is_accepted_by_guard(ell_comps):
    try:
        validate.validate_ell_comps(ell_comps=tuple(ell_comps))
    except ag.exc.ModelParameterException:
        return False
    return True


def _is_valid(ell_comps, xp=np):
    profile = ag.lp.Sersic()
    profile.ell_comps = ell_comps
    return profile.__model_valid__(xp=xp)


def test__model_valid__same_answer_as_the_guard():
    pairs = _ell_comps_pairs()
    accepted = [_is_accepted_by_guard(pair) for pair in pairs]

    assert 500 < sum(accepted) < 2000
    assert [bool(_is_valid(tuple(pair))) for pair in pairs] == accepted


def test__model_valid__same_answer_as_the_guard_when_jitted():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)

    pairs = _ell_comps_pairs()
    accepted = [_is_accepted_by_guard(pair) for pair in pairs]

    is_valid = jax.jit(jax.vmap(lambda pair: _is_valid(tuple(pair), xp=jax.numpy)))

    assert np.asarray(is_valid(pairs)).tolist() == accepted


def test__model_valid__declared_by_every_elliptical_profile_of_a_model():
    model = af.Collection(
        galaxies=af.Collection(
            lens=af.Model(
                ag.Galaxy, redshift=0.5, bulge=ag.lp_linear.Sersic, mass=ag.mp.Isothermal
            ),
            source=af.Model(ag.Galaxy, redshift=1.0, bulge=ag.lp.Exponential),
        ),
        ellipse=ag.Ellipse,
        shear=ag.mp.ExternalShear,
    )

    # `ExternalShear` is not elliptical but inherits the test, which always passes for it.
    # The two galaxies declare the test of their redshift.
    assert len(model.models_with_validity()) == 7
    assert all(
        bool(cls().__model_valid__()) for cls in (ag.mp.ExternalShear, ag.mp.PointMass)
    )


NOT_POSITIVE_FINITE = (np.nan, -np.inf, np.inf, -1.0, -1.0e-300, -0.0, 0.0)


class SersicOfLogIndex(ag.lp.Sersic):
    """A subclass with other parameters than its parent."""

    def __init__(self, centre=(0.0, 0.0), log_index=0.5):
        super().__init__(centre=centre, sersic_index=10.0**log_index - 1.0)


class OwnConstructor(ag.lp.Sersic):
    """A subclass which does not call the constructor of its parents."""

    def __init__(self, sersic_index=1.0):
        self.index = sersic_index


@pytest.mark.parametrize(
    "cls, name, values",
    [
        *[
            (cls, "sersic_index", NOT_POSITIVE_FINITE + (1.0e-300, 0.5, 4.0))
            for cls in (
                ag.lp.Sersic,
                ag.lp.SersicCoreSph,
                ag.lp_linear.SersicSph,
                ag.lp_snr.Sersic,
                ag.mp.Sersic,
                ag.mp.SersicGradientSph,
                ag.lmp.Sersic,
                ag.lmp_linear.SersicCore,
            )
        ],
        *[
            (cls, "scale_radius", NOT_POSITIVE_FINITE + (1.0e-50, 0.5, 30.0))
            for cls in (
                ag.mp.NFW,
                ag.mp.gNFWSph,
                ag.mp.cNFW,
                ag.mp.NFWTruncatedSph,
                ag.mp.KaplinghatCoredNFWSph,
                ag.mp.YangSIDMSph,
            )
        ],
        # These profiles compute the scale radius from their own parameters.
        (ag.mp.NFWMCRLudlowSph, "mass_at_200", (np.nan, -1.0e9, 0.0, 1.0e8, 1.0e13)),
        (ag.mp.cNFWMCRLudlow, "redshift_object", (np.nan, -1.0, 0.0, 0.2, 0.5)),
        *[
            (cls, "redshift", (np.nan, -np.inf, np.inf, -1.0e-300, -0.0, 0.0, 0.5))
            for cls in (ag.Galaxy, ag.MassField)
        ],
        (ag.mp.PowerLawMultipole, "slope", (1.5, 2.0, 2.5)),
        (partial(ag.mp.PowerLawMultipole, m=1), "slope", (1.5, 2.0, 2.5)),
        (
            ag.mp.PowerLawMultipoleElliptical,
            "slope",
            (np.nan, -np.inf, np.inf, 0.0, 1.0, 1.0 + 1e-15, 2.0, 3.0, 4.0),
        ),
        (
            ag.mp.PowerLawMultipoleElliptical,
            "einstein_radius",
            NOT_POSITIVE_FINITE + (1.0e-300, 1.0),
        ),
        (SersicOfLogIndex, "log_index", (np.nan, -0.1, 0.0, 0.1, 1.0)),
        # No limit is declared for these.
        (OwnConstructor, "sersic_index", (np.nan, -1.0, 1.0)),
        (ag.lp.Sersic, "effective_radius", (np.nan, -1.0, 1.0)),
        (ag.mp.PointMass, "einstein_radius", (np.nan, -1.0, 1.0)),
    ],
)
def test__model_valid__jax_rejects_what_the_constructor_rejects(cls, name, values):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)

    def is_accepted(value):
        try:
            with np.errstate(all="ignore"):
                instance = cls(**{name: np.float64(value)})
        except ag.exc.ModelParameterException:
            return False
        assert instance.__model_valid__()
        return True

    accepted = [is_accepted(value) for value in values]

    is_valid = jax.jit(
        lambda value: jax.numpy.asarray(
            cls(**{name: value}).__model_valid__(xp=jax.numpy)
        )
    )
    assert [bool(is_valid(value)) for value in values] == accepted


@pytest.mark.parametrize(
    "profile",
    [
        ag.lp.Sersic(ell_comps=None),
        ag.lp.Sersic(ell_comps=(0, 0), sersic_index=1),
        ag.lp.Sersic(ell_comps=[0.1, 0.2], sersic_index=np.float32(1.0)),
        ag.lp.Sersic(ell_comps=np.array([0.1, 0.2]), sersic_index=np.array(-1.0)),
        ag.Galaxy(redshift=None),
    ],
)
def test__model_valid__fixed_values_which_the_constructor_accepts(profile):
    jnp = pytest.importorskip("jax").numpy

    assert profile.__model_valid__()
    assert profile.__model_valid__(xp=jnp)


def test__jax_fit_rejects_the_draws_which_a_numpy_fit_rejects():
    """
    2,000 draws of each limit, from priors which reach the values it rejects.
    """
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)

    halo = af.Model(ag.mp.NFW, ell_comps=(0.1, 0.0))
    halo.scale_radius = af.UniformPrior(lower_limit=-2.0, upper_limit=10.0)
    bulge = af.Model(ag.lp_linear.Sersic, centre=(0.0, 0.0), effective_radius=1.0)
    bulge.sersic_index = af.GaussianPrior(mean=2.0, sigma=1.5)
    galaxy = af.Model(ag.Galaxy, redshift=0.5, bulge=bulge, halo=halo)
    galaxy.redshift = af.UniformPrior(lower_limit=-0.2, upper_limit=1.0)

    models = {
        "all": af.Collection(galaxies=af.Collection(galaxy=galaxy)),
        "scale_radius": af.Collection(halo=halo),
        "sersic_index": af.Collection(bulge=bulge),
        "redshift": af.Collection(galaxy=af.Model(ag.Galaxy, redshift=galaxy.redshift)),
    }

    class Analysis(af.Analysis):
        def log_likelihood_function(self, instance):
            return 1.0

    rng = np.random.default_rng(1)

    for name, model in models.items():
        vectors = np.array(
            [
                model.vector_from_unit_vector(unit_vector)
                for unit_vector in rng.uniform(size=(2000, model.prior_count))
            ]
        )

        fitness = [
            Fitness(
                model=model,
                analysis=Analysis(use_jax=use_jax),
                paths=None,
                fom_is_log_likelihood=True,
                resample_figure_of_merit=-1.0e99,
            )
            for use_jax in (False, True)
        ]
        via_numpy = np.array([fitness[0](vector) for vector in vectors])
        via_jax = np.asarray(jax.jit(jax.vmap(fitness[1].call))(vectors))

        assert 50 < np.sum(via_numpy == -1.0e99) < 1950, name
        np.testing.assert_array_equal(via_numpy, via_jax, err_msg=name)


@pytest.mark.parametrize("cls", [ag.Galaxy, ag.MassField])
def test__model_valid__subclass_which_sets_no_redshift_is_valid(cls):
    class NoRedshift(cls):
        def __init__(self):
            pass

    assert NoRedshift().__model_valid__(xp=np)
