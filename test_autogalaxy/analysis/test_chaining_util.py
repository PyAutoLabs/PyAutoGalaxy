from types import SimpleNamespace

import autofit as af
import autogalaxy as ag
import pytest

from autogalaxy.analysis import chaining_util


def test_mass_and_fields_from_carries_flat_field_with_updated_mass():
    mass = af.Model(ag.mp.PowerLaw)
    mass_result = af.Model(ag.mp.Isothermal)
    field_result = af.Model(
        ag.MassField, redshift=0.5, shear=af.Model(ag.mp.ExternalShear)
    )

    chained_mass, chained_field = chaining_util.mass_and_fields_from(
        mass=mass,
        mass_result=mass_result,
        fields_result=field_result,
    )

    model = af.Collection(
        galaxies=af.Collection(
            lens=af.Model(ag.Galaxy, redshift=0.5, mass=chained_mass)
        ),
        fields=chained_field,
    )

    assert chained_mass is mass
    assert chained_field is field_result
    assert ("fields", "shear", "gamma_1") in model.unique_prior_paths


def test_mass_and_fields_from_rejects_missing_field():
    with pytest.raises(ValueError, match="fields_result"):
        chaining_util.mass_and_fields_from(
            mass=af.Model(ag.mp.PowerLaw),
            mass_result=af.Model(ag.mp.Isothermal),
            fields_result=None,
        )


def chain_tracer_from(profile_list):
    """
    The object `lp_chain_tracer_from` returns is a PyAutoLens tracer, of which only the `galaxies` are used.
    """
    return SimpleNamespace(
        galaxies=[
            ag.Galaxy(redshift=0.5, bulge=ag.lp_basis.Basis(profile_list=profile_list))
        ]
    )


def chain_tracer_of_model_from(profile_list):
    """
    As `chain_tracer_from`, where the basis is an `af.Model`.
    """
    return SimpleNamespace(
        galaxies=[
            SimpleNamespace(
                bulge=af.Model(ag.lp_basis.Basis, profile_list=profile_list)
            )
        ]
    )


def basis_no_linear_instance_from(lp_chain_tracer):
    model = chaining_util.basis_no_linear_from(
        name="bulge", lp_chain_tracer=lp_chain_tracer
    )
    assert model.prior_count == 0

    return model.instance_from_vector(vector=[])


def gaussian_from(module, **kwargs):
    return module.Gaussian(centre=(0.05, 0.05), ell_comps=(0.1, 0.0), **kwargs)


@pytest.mark.parametrize(
    "operated",
    [
        ag.lp_linear_operated.Gaussian(centre=(0.05, 0.05), sigma=0.5),
        ag.lp_linear_operated.Moffat(centre=(0.05, 0.05), alpha=0.7),
        ag.lp_linear_operated.Sersic(centre=(0.05, 0.05), sersic_index=2.0),
        ag.lp_operated.Gaussian(centre=(0.05, 0.05), intensity=0.3, sigma=0.5),
    ],
)
@pytest.mark.parametrize("operated_is_first", [True, False])
def test__basis_no_linear_from__basis_with_operated_profile__gives_the_same_fit(
    operated, operated_is_first, masked_imaging_7x7
):
    """
    A profile which stopped being an operated one would be convolved with the PSF a second time.
    """
    profile_list = [
        ag.lp_linear.Gaussian(centre=(0.05, 0.05), sigma=2.0),
        ag.lp.Gaussian(centre=(0.05, 0.05), intensity=0.2, sigma=1.0),
    ]
    profile_list.insert(0 if operated_is_first else 2, operated)

    fit = ag.FitImaging(
        dataset=masked_imaging_7x7,
        galaxies=chain_tracer_from(profile_list=profile_list).galaxies,
    )

    basis = basis_no_linear_instance_from(
        lp_chain_tracer=SimpleNamespace(
            galaxies=fit.galaxies_linear_light_profiles_to_light_profiles
        )
    )

    fit_no_linear = ag.FitImaging(
        dataset=masked_imaging_7x7, galaxies=[ag.Galaxy(redshift=0.5, bulge=basis)]
    )

    assert not fit_no_linear.perform_inversion
    assert fit_no_linear.chi_squared == pytest.approx(fit.chi_squared, 1.0e-8)


@pytest.mark.parametrize(
    "light_profile, expected_cls",
    [
        (gaussian_from(ag.lp, intensity=2.0, sigma=0.7), ag.lp.Gaussian),
        (gaussian_from(ag.lp_linear, sigma=0.7), ag.lp.Gaussian),
        (gaussian_from(ag.lmp, intensity=2.0, sigma=0.7), ag.lp.Gaussian),
        (gaussian_from(ag.lmp_linear, intensity=1.0, sigma=0.7), ag.lp.Gaussian),
        (gaussian_from(ag.lp_operated, intensity=2.0), ag.lp_operated.Gaussian),
        (gaussian_from(ag.lp_linear_operated), ag.lp_operated.Gaussian),
        (ag.lp.Sersic(intensity=2.0, sersic_index=3.0), ag.lp.Sersic),
        (ag.lmp.DevVaucouleurs(intensity=2.0), ag.lp.Sersic),
        (
            ag.lp.GaussianMultipole(intensity=2.0, multipole_4_comps=(0.1, 0.05)),
            ag.lp.GaussianMultipole,
        ),
        (
            ag.lp_linear.ShapeletPolar(n=2, m=0, centre=(0.1, 0.0), beta=0.7),
            ag.lp.ShapeletPolar,
        ),
    ],
)
def test__basis_no_linear_from__profile_keeps_its_light(
    light_profile, expected_cls, grid_2d_7x7
):
    basis = basis_no_linear_instance_from(
        lp_chain_tracer=chain_tracer_from(profile_list=[light_profile])
    )

    (profile,) = basis.profile_list

    assert type(profile) is expected_cls

    for parameter, value in vars(profile).items():
        if parameter != "id":
            assert value == getattr(light_profile, parameter)

    assert profile.image_2d_from(grid=grid_2d_7x7).array == pytest.approx(
        light_profile.image_2d_from(grid=grid_2d_7x7).array, 1.0e-8
    )


def test__basis_no_linear_from__profile_without_light__is_left_out():
    basis = basis_no_linear_instance_from(
        lp_chain_tracer=chain_tracer_from(
            profile_list=[ag.lp.Gaussian(), ag.mp.Isothermal()]
        )
    )

    assert [type(profile) for profile in basis.profile_list] == [ag.lp.Gaussian]


SNR_NAMES = [
    name
    for name, cls in vars(ag.lp_snr).items()
    if isinstance(cls, type) and issubclass(cls, ag.LightProfile)
]


@pytest.mark.parametrize("name", SNR_NAMES)
def test__basis_no_linear_from__snr_profile__keeps_the_intensity_a_simulation_set(
    name, grid_2d_7x7
):
    """
    The constructor of a `lp_snr` profile fixes `intensity`, which a simulation sets afterwards.
    """
    light_profile = getattr(ag.lp_snr, name)(signal_to_noise_ratio=10.0)
    light_profile.set_intensity_from(grid=grid_2d_7x7, exposure_time=100.0)

    basis = basis_no_linear_instance_from(
        lp_chain_tracer=chain_tracer_from(profile_list=[light_profile])
    )

    (profile,) = basis.profile_list

    assert type(profile) is getattr(ag.lp, name)
    assert profile.intensity == light_profile.intensity
    assert basis.image_2d_from(grid=grid_2d_7x7).array == pytest.approx(
        light_profile.image_2d_from(grid=grid_2d_7x7).array, 1.0e-8
    )


@pytest.mark.parametrize(
    "module, expected_cls",
    [
        (ag.lp, ag.lp.Gaussian),
        (ag.lp_operated, ag.lp_operated.Gaussian),
        (ag.lmp, ag.lp.Gaussian),
        (ag.lmp_linear, ag.lp.Gaussian),
    ],
)
def test__basis_no_linear_from__basis_is_a_model__keeps_its_free_parameters(
    module, expected_cls
):
    free = af.Model(module.Gaussian)
    fixed = af.Model(
        module.Gaussian,
        centre=(0.1, 0.2),
        ell_comps=(0.1, 0.0),
        intensity=2.0,
        sigma=0.7,
    )

    model = chaining_util.basis_no_linear_from(
        name="bulge",
        lp_chain_tracer=chain_tracer_of_model_from(
            profile_list=[free, fixed, af.Model(ag.mp.Isothermal)]
        ),
    )

    assert [profile.cls for profile in model.profile_list] == [expected_cls] * 2
    assert model.prior_count == 6
    assert model.profile_list[0].sigma is free.sigma
    assert model.profile_list[1].prior_count == 0
    assert model.profile_list[1].intensity == 2.0
    assert model.profile_list[1].sigma == 0.7


@pytest.mark.parametrize(
    "cls, prior_count",
    [(ag.lp.GaussianSph, 4), (ag.lp.SersicSph, 5), (ag.lp.Exponential, 6)],
)
def test__basis_no_linear_from__model_whose_constructor_fixes_a_parameter__keeps_its_class(
    cls, prior_count
):
    """
    An `af.Model` has no attribute for a parameter which the constructor of its class fixes.
    """
    model = chaining_util.basis_no_linear_from(
        name="bulge",
        lp_chain_tracer=chain_tracer_of_model_from(profile_list=[af.Model(cls)]),
    )

    assert [profile.cls for profile in model.profile_list] == [cls]
    assert model.prior_count == prior_count


@pytest.mark.parametrize(
    "cls", [ag.lp_linear.Gaussian, ag.lp_linear_operated.Gaussian, ag.lp_snr.Gaussian]
)
def test__basis_no_linear_from__model_without_an_intensity__raises(cls):
    """
    Nothing has solved for or set the `intensity` of a model, so its light is not known.
    """
    with pytest.raises(AttributeError, match="intensity"):
        chaining_util.basis_no_linear_from(
            name="bulge",
            lp_chain_tracer=chain_tracer_of_model_from(profile_list=[af.Model(cls)]),
        )


def test__basis_no_linear_from__basis_without_light__raises():
    with pytest.raises(ag.exc.ProfileException, match="`bulge` contains no light"):
        chaining_util.basis_no_linear_from(
            name="bulge",
            lp_chain_tracer=chain_tracer_from(
                profile_list=[ag.mp.Isothermal(), ag.mp.Gaussian()]
            ),
        )


@pytest.mark.parametrize("linear_lp_to_standard", [True, False])
@pytest.mark.parametrize("use_gradient", [True, False])
@pytest.mark.parametrize(
    "operated", [ag.lp_operated.Gaussian(), ag.lp_linear_operated.Gaussian()]
)
def test__mass_light_dark_basis_from__operated_profile__raises(
    operated, linear_lp_to_standard, use_gradient
):
    """
    There is no operated light and mass profile, and an ordinary one would be convolved with the PSF a second time.
    """
    with pytest.raises(ag.exc.ProfileException, match="operated.gaussian.Gaussian"):
        chaining_util.mass_light_dark_basis_from(
            light_result=None,
            name="bulge",
            lp_chain_tracer=chain_tracer_from(
                profile_list=[ag.lp.Gaussian(), operated]
            ),
            linear_lp_to_standard=linear_lp_to_standard,
            use_gradient=use_gradient,
        )


def test__mass_light_dark_basis_from__operated_profile_is_a_model__raises():
    operated = af.Model(
        ag.lp_operated.Gaussian,
        centre=(0.0, 0.0),
        ell_comps=(0.0, 0.0),
        intensity=2.0,
        sigma=0.5,
    )

    with pytest.raises(ag.exc.ProfileException, match="operated.gaussian.Gaussian"):
        chaining_util.mass_light_dark_basis_from(
            light_result=None,
            name="bulge",
            lp_chain_tracer=chain_tracer_of_model_from(profile_list=[operated]),
        )


@pytest.mark.parametrize(
    "linear_lp_to_standard, use_gradient, expected_cls",
    [
        (True, False, ag.lmp.Gaussian),
        (True, True, ag.lmp.GaussianGradient),
        (False, False, ag.lmp_linear.Gaussian),
        (False, True, ag.lmp_linear.GaussianGradient),
    ],
)
def test__mass_light_dark_basis_from__no_operated_profile__light_and_mass_profiles(
    linear_lp_to_standard, use_gradient, expected_cls
):
    model = chaining_util.mass_light_dark_basis_from(
        light_result=None,
        name="bulge",
        lp_chain_tracer=chain_tracer_from(
            profile_list=[
                ag.lp.Gaussian(intensity=2.0, sigma=0.5),
                ag.lp.Gaussian(intensity=3.0, sigma=1.5),
            ]
        ),
        linear_lp_to_standard=linear_lp_to_standard,
        use_gradient=use_gradient,
    )

    assert [profile.cls for profile in model.profile_list] == [expected_cls] * 2
    assert [profile.intensity for profile in model.profile_list] == [2.0, 3.0]
    assert [profile.sigma for profile in model.profile_list] == [0.5, 1.5]

    # The mass-to-light parameters are shared by the profiles of the basis.
    assert model.prior_count == (2 if use_gradient else 1)


def light_result_from(bulge, bulge_model=None):
    """
    The part of a `Result` which `mass_light_dark_from` reads.
    """
    return SimpleNamespace(
        instance=SimpleNamespace(
            galaxies=SimpleNamespace(lens=SimpleNamespace(bulge=bulge))
        ),
        model=SimpleNamespace(
            galaxies=SimpleNamespace(lens=SimpleNamespace(bulge=bulge_model))
        ),
        max_log_likelihood_fit=None,
    )


def profiles_from(*modules):
    """
    An instance of every light and mass profile class of the modules.
    """
    kwargs_dict = {
        "ShapeletPolar": {"n": 2, "m": 0},
        "ShapeletCartesian": {"n_y": 1, "n_x": 1},
        "ShapeletExponential": {"n": 2, "m": 0},
    }

    return [
        cls(**kwargs_dict.get(cls.__name__.removesuffix("Sph"), {}))
        for module in modules
        for name, cls in vars(module).items()
        if isinstance(cls, type)
        and issubclass(cls, (ag.LightProfile, ag.mp.MassProfile))
        and not name.startswith("LightProfile")
    ]


ALL_PROFILES = profiles_from(
    ag.lp,
    ag.lp_linear,
    ag.lp_operated,
    ag.lp_linear_operated,
    ag.lp_snr,
    ag.lmp,
    ag.lmp_linear,
) + [ag.mp.Gaussian(), ag.mp.GaussianGradient(), ag.mp.Sersic(), ag.mp.Isothermal()]


def profile_id_from(profile):
    cls = profile.cls if isinstance(profile, af.Model) else type(profile)
    return f"{cls.__module__.removeprefix('autogalaxy.profiles.')}.{cls.__name__}"


@pytest.mark.parametrize("is_model", [False, True])
@pytest.mark.parametrize("profile", ALL_PROFILES, ids=profile_id_from)
def test__mass_light_dark_basis_from__every_profile_is_converted_or_refused_by_name(
    profile, is_model
):
    """
    Only the Gaussians can be converted. A model whose constructor fixes the `intensity` does not know it.
    """
    cls = type(profile)
    is_converted = (
        cls.__name__ in ("Gaussian", "GaussianSph", "GaussianGradient")
        or (cls.__name__ == "GaussianMultipole" and not is_model)
    ) and not (cls.__module__.startswith("autogalaxy.profiles.mass"))

    if issubclass(cls, ag.lp_operated.LightProfileOperated):
        is_converted = False

    if is_model:
        profile = af.Model(cls)
        is_converted = is_converted and hasattr(profile, "intensity")

    chain_tracer = (chain_tracer_of_model_from if is_model else chain_tracer_from)(
        profile_list=[profile]
    )

    if not is_converted:
        with pytest.raises(
            ag.exc.ProfileException, match=f"`bulge`.*{cls.__module__}.{cls.__name__}"
        ):
            chaining_util.mass_light_dark_basis_from(
                light_result=None, name="bulge", lp_chain_tracer=chain_tracer
            )
        return

    model = chaining_util.mass_light_dark_basis_from(
        light_result=None, name="bulge", lp_chain_tracer=chain_tracer
    )
    (lmp_model,) = model.profile_list

    assert lmp_model.cls is ag.lmp_linear.Gaussian

    for parameter in ("centre", "ell_comps", "intensity", "sigma"):
        assert getattr(lmp_model, parameter) == getattr(profile, parameter, (0.0, 0.0))


@pytest.mark.parametrize("module", [ag.lp, ag.lp_linear])
@pytest.mark.parametrize("name", ["multipole_3_comps", "multipole_4_comps"])
def test__mass_light_dark_basis_from__gaussian_multipole__raises_unless_it_is_a_gaussian(
    module, name, grid_2d_7x7
):
    with pytest.raises(ag.exc.ProfileException, match="GaussianMultipole"):
        chaining_util.mass_light_dark_basis_from(
            light_result=None,
            name="bulge",
            lp_chain_tracer=chain_tracer_from(
                profile_list=[
                    ag.lp.Gaussian(),
                    module.GaussianMultipole(**{name: (0.0, 0.1)}),
                ]
            ),
        )

    light_profile = module.GaussianMultipole(ell_comps=(0.1, 0.2), sigma=0.7)

    model = chaining_util.mass_light_dark_basis_from(
        light_result=None,
        name="bulge",
        lp_chain_tracer=chain_tracer_from(profile_list=[light_profile]),
        linear_lp_to_standard=True,
    )
    basis = model.instance_from_vector(vector=[2.0])

    assert basis.image_2d_from(grid=grid_2d_7x7).array == pytest.approx(
        light_profile.image_2d_from(grid=grid_2d_7x7).array, 1.0e-8
    )


@pytest.mark.parametrize("order", [3, 4])
@pytest.mark.parametrize("component", [0, 1])
@pytest.mark.parametrize("value", [0.0, 0, 0.1, "free"])
def test__mass_light_dark_basis_from__gaussian_multipole_model__components_set_one_at_a_time(
    value, component, order
):
    """
    The components of a model stay a `TuplePrior` when each is set, rather than becoming a tuple.
    """
    light_profile = af.Model(ag.lp.GaussianMultipole, intensity=2.0)

    for i in (3, 4):
        for j in (0, 1):
            if (i, j) != (order, component):
                setattr(
                    getattr(light_profile, f"multipole_{i}_comps"),
                    f"multipole_{i}_comps_{j}",
                    0.0,
                )

    if value != "free":
        setattr(
            getattr(light_profile, f"multipole_{order}_comps"),
            f"multipole_{order}_comps_{component}",
            value,
        )

    def model_from():
        return chaining_util.mass_light_dark_basis_from(
            light_result=None,
            name="bulge",
            lp_chain_tracer=chain_tracer_of_model_from(profile_list=[light_profile]),
        )

    if value != 0:
        with pytest.raises(ag.exc.ProfileException, match="GaussianMultipole"):
            model_from()
        return

    (lmp_model,) = model_from().profile_list

    assert lmp_model.cls is ag.lmp_linear.Gaussian
    assert lmp_model.sigma is light_profile.sigma
    assert lmp_model.intensity == 2.0


def test__mass_light_dark_basis_from__subclass_with_another_image__raises():
    class GaussianTwice(ag.lp.Gaussian):
        def image_2d_via_radii_from(self, grid_radii, xp=None):
            return 2.0 * super().image_2d_via_radii_from(grid_radii=grid_radii)

    class GaussianNamed(ag.lp.Gaussian):
        pass

    def model_from(cls):
        return chaining_util.mass_light_dark_basis_from(
            light_result=None,
            name="bulge",
            lp_chain_tracer=chain_tracer_from(profile_list=[cls(sigma=0.5)]),
        )

    with pytest.raises(ag.exc.ProfileException, match="GaussianTwice"):
        model_from(cls=GaussianTwice)

    assert model_from(cls=GaussianNamed).profile_list[0].sigma == 0.5


def test__mass_light_dark_basis_from__model_with_free_intensity__keeps_it_free():
    """
    The `float` of a prior is 1.0, which used to become the `intensity`.
    """
    free = af.Model(ag.lp.Gaussian)
    fixed = af.Model(ag.lp.GaussianSph, intensity=2.0, sigma=0.5)

    model = chaining_util.mass_light_dark_basis_from(
        light_result=None,
        name="bulge",
        lp_chain_tracer=chain_tracer_of_model_from(profile_list=[free, fixed]),
    )

    assert model.profile_list[0].intensity is free.intensity
    assert model.profile_list[1].intensity == 2.0
    assert model.profile_list[1].ell_comps == (0.0, 0.0)


@pytest.mark.parametrize("use_gradient", [True, False])
@pytest.mark.parametrize(
    "linear_lp_to_standard, module", [(True, ag.lmp), (False, ag.lmp_linear)]
)
@pytest.mark.parametrize("is_basis", [True, False])
def test__mass_light_dark_from__linear_lp_to_standard__same_for_a_basis(
    is_basis, linear_lp_to_standard, module, use_gradient
):
    if is_basis:
        bulge = ag.lp_basis.Basis(profile_list=[ag.lp_linear.Gaussian(sigma=0.5)])
        bulge_solved = ag.lp_basis.Basis(
            profile_list=[ag.lp.Gaussian(intensity=3.0, sigma=0.5)]
        )
    else:
        bulge = ag.lp_linear.Sersic(sersic_index=2.0)
        bulge_solved = ag.lp.Sersic(intensity=3.0, sersic_index=2.0)

    model = chaining_util.mass_light_dark_from(
        light_result=light_result_from(bulge=bulge),
        name="bulge",
        lp_chain_tracer=SimpleNamespace(
            galaxies=[ag.Galaxy(redshift=0.5, bulge=bulge_solved)]
        ),
        linear_lp_to_standard=linear_lp_to_standard,
        use_gradient=use_gradient,
    )

    if is_basis:
        (model,) = model.profile_list

    name = "Gaussian" if is_basis else "Sersic"

    assert model.cls is getattr(module, f"{name}Gradient" if use_gradient else name)
    assert model.intensity == 3.0


@pytest.mark.parametrize("light_is_model", [True, False])
@pytest.mark.parametrize("profile", ALL_PROFILES, ids=profile_id_from)
def test__mass_light_dark_from__every_profile_is_converted_or_refused_by_name(
    profile, light_is_model
):
    cls = type(profile)

    def model_from():
        return chaining_util.mass_light_dark_from(
            light_result=light_result_from(bulge=profile, bulge_model=af.Model(cls)),
            name="bulge",
            lp_chain_tracer=SimpleNamespace(
                galaxies=[ag.Galaxy(redshift=0.5, bulge=profile)]
            ),
            light_is_model=light_is_model,
        )

    if cls in (ag.lp.Sersic, ag.lp_linear.Sersic):
        assert model_from().prior_count > 0
        return

    with pytest.raises(
        ag.exc.ProfileException, match=f"`bulge`.*{cls.__module__}.{cls.__name__}"
    ):
        model_from()
