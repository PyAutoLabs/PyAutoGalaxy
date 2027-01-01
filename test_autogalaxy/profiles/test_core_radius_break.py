import inspect

import pytest

import autofit as af
import autogalaxy as ag

CORED = [
    pytest.param(cls, id=f"{namespace}.{name}")
    for namespace in ("lp", "lp_linear", "lp_snr", "mp", "lmp", "lmp_linear")
    for name, cls in sorted(vars(getattr(ag, namespace)).items())
    if inspect.isclass(cls)
    and "radius_break" in inspect.signature(cls.__init__).parameters
]


def test__every_cored_profile_is_found():
    assert len(CORED) == 15


@pytest.mark.parametrize("cls", CORED)
def test__radius_break__default_is_that_of_a_model_fit(cls):
    """
    A model takes its `radius_break` from the prior configs. A profile made by hand used 0.01 in most
    classes. As `intensity` is the value at the break radius, all of its image and mass was then fainter
    than those of the same profile in a fit, not only its core.
    """
    assert cls().radius_break == 0.025
    assert af.Model(cls).radius_break == 0.025
