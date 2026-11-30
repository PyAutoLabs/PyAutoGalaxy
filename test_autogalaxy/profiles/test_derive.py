import inspect
import pickle
from typing import Tuple

import pytest

import autogalaxy as ag
from autogalaxy.profiles.geometry_profiles import GeometryProfile


class Parent(GeometryProfile):
    def __init__(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        intensity: float = 0.1,
        size: float = 2.0,
    ):
        """
        A parent profile.

        Parameters
        ----------
        centre
            The (y,x) centre.
        intensity
            The intensity.
        size
            The size.
        """
        super().__init__(centre=centre)
        self.intensity = intensity
        self.size = size


class Fixed(Parent, fixed={"intensity": 1.0}, defaults={"size": 3.0}):
    """
    The parent with its intensity fixed.
    """


class Plain(Parent):
    pass


class Mixin:
    def __init__(self, ratio: float = 10.0):
        """
        A mixin.

        Parameters
        ----------
        ratio
            The ratio.
        """
        self.ratio = ratio


class WithMixin(Parent, Mixin, fixed={"intensity": 0.0}, after_init=Mixin):
    """
    The parent with a mixin.
    """


class Other(GeometryProfile):
    def __init__(self, centre: Tuple[float, float] = (0.0, 0.0), mass: float = 5.0):
        """
        Another parent.

        Parameters
        ----------
        centre
            The (y,x) centre.
        mass
            The mass.
        """
        super().__init__(centre=centre)
        self.mass = mass


class Both(Parent, Other, init_from=(Parent, Other), signature_from=Other):
    """
    Both parents.
    """


def test__fixed_parameter__removed_from_signature_and_passed_with_its_value():
    profile = Fixed(centre=(1.0, 2.0), size=4.0)

    assert str(inspect.signature(Fixed)) == (
        "(centre: Tuple[float, float] = (0.0, 0.0), size: float = 3.0)"
    )
    assert inspect.getfullargspec(Fixed.__init__).args == ["self", "centre", "size"]
    assert profile.centre == (1.0, 2.0)
    assert profile.intensity == 1.0
    assert profile.size == 4.0
    assert Fixed().size == 3.0


def test__class_without_keywords__keeps_its_parents_constructor():
    assert Plain.__init__ is Parent.__init__
    assert "__derivation__" not in Plain.__dict__


def test__after_init__parameters_first_and_constructor_called_last():
    profile = WithMixin(ratio=5.0, size=1.0)

    assert list(inspect.signature(WithMixin).parameters) == ["ratio", "centre", "size"]
    assert profile.ratio == 5.0
    assert profile.intensity == 0.0
    assert profile.size == 1.0


def test__init_from_two_parents__signature_from_the_named_parent():
    profile = Both(mass=2.0, size=7.0)

    assert list(inspect.signature(Both).parameters) == [
        "centre",
        "mass",
        "intensity",
        "size",
    ]
    assert profile.mass == 2.0
    assert profile.size == 7.0


def test__docstring__class_summary_and_parameters_from_parents():
    doc = WithMixin.__init__.__doc__

    assert doc.startswith("The parent with a mixin.")
    assert "ratio\n    The ratio." in doc
    assert "size\n    The size." in doc
    assert "intensity" not in doc


class WithClassParameters(Parent, fixed={"intensity": 1.0}):
    """
    A class documenting its own parameters.

    Parameters
    ----------
    size
        The size, as the class documents it.

    References
    ----------
    A reference.
    """


def test__docstring__class_parameters_preferred_and_later_sections_kept():
    doc = WithClassParameters.__init__.__doc__

    assert doc.count("Parameters\n----------") == 1
    assert "size\n    The size, as the class documents it." in doc
    assert "centre\n    The (y,x) centre." in doc
    assert doc.index("Parameters") < doc.index("References")
    assert doc.rstrip().endswith("A reference.")


def test__derivation_record():
    derivation = Fixed.__derivation__

    assert derivation.init_from == (Parent,)
    assert derivation.fixed == {"intensity": 1.0}
    assert derivation.defaults == {"size": 3.0}


def test__derived_constructor_has_class_qualname_and_module():
    assert Fixed.__init__.__qualname__ == "Fixed.__init__"
    assert Fixed.__init__.__module__ == __name__


def test__instance_pickles():
    profile = pickle.loads(pickle.dumps(Fixed(size=4.0)))

    assert isinstance(profile, Fixed)
    assert profile.size == 4.0
    assert profile.intensity == 1.0


def test__fixing_a_parameter_no_parent_takes__raises():
    with pytest.raises(TypeError, match="no parent constructor takes"):

        class Bad(Parent, fixed={"not_a_parameter": 1.0}):
            pass


def _derived_classes():
    for namespace_name in ("lp", "lp_linear", "lp_snr", "mp", "lmp", "lmp_linear"):
        namespace = getattr(ag, namespace_name)
        for name in sorted(dir(namespace)):
            cls = getattr(namespace, name)
            if inspect.isclass(cls) and "__derivation__" in cls.__dict__:
                yield f"{namespace_name}.{name}", cls


@pytest.mark.parametrize("name, cls", list(_derived_classes()))
def test__derived_profiles__document_every_parameter(name, cls):
    doc = cls.__init__.__doc__

    undocumented = [
        parameter
        for parameter in inspect.signature(cls).parameters
        if f"\n{parameter}\n    " not in doc
    ]

    assert not undocumented, f"{name} does not document {undocumented}"
