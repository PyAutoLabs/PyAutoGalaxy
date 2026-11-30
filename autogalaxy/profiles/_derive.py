"""
Build a profile class's constructor from a declared change to its parents' constructors.

Most profile variants differ from a parent only in their constructor. A linear light
profile is its standard profile with `intensity` fixed to 1, a spherical profile is
its elliptical profile with `ell_comps` fixed to (0, 0), and a signal-to-noise
profile replaces `intensity` with a `signal_to_noise_ratio`. Writing each of those
constructors by hand repeats the parent's signature and parameter documentation.

Instead, a variant declares the change with keywords on its class statement, which
`GeometryProfile.__init_subclass__` passes to `derived_init_from`:

    class Sersic(lp.Sersic, LightProfileLinear, fixed={"intensity": 1.0}):
        \"\"\"The elliptical Sersic light profile, with its intensity solved for by the inversion.\"\"\"

    class SersicSph(Sersic, fixed={"ell_comps": (0.0, 0.0)}):
        \"\"\"The spherical Sersic light profile, with its intensity solved for by the inversion.\"\"\"

The constructor is compiled from generated source, as `dataclasses` does, so it is an
ordinary function with a real signature: `inspect`, PyAutoFit's model composition,
the JAX pytree registration and `deflections_memo` see exactly what they would see
for a hand-written constructor. Its docstring is the class's own docstring followed
by a `Parameters` section assembled from the parents' documentation of the
parameters that remain.

The class keeps its module, qualified name and base classes, so its class path, its
default priors (which are looked up by class path, then through `__bases__`) and the
identifier of a model built from it are those of the hand-written class it replaces.
"""

import inspect
import re
from typing import Callable, Dict, Optional, Tuple

_EMPTY = inspect.Parameter.empty
_VARIADIC = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)


class Derivation:
    def __init__(
        self,
        init_from: Tuple[type, ...],
        signature_from: type,
        fixed: Dict[str, object],
        defaults: Dict[str, object],
        after_init: Optional[type],
        native_from: Optional[Callable] = None,
    ):
        """
        The record of how a profile class's constructor was derived, stored on the
        class as `__derivation__`.

        Parameters
        ----------
        init_from
            The parent classes whose constructors the derived constructor calls, in order.
        signature_from
            The parent class whose constructor's parameter order and defaults the derived
            signature follows.
        fixed
            The parameters removed from the signature and passed to the parents with the given value.
        defaults
            The parameters whose default value differs from the parent's.
        after_init
            A class whose constructor is called after the parents', with its parameters
            placed at the front of the derived signature.
        native_from
            For a parameterised profile, the function converting its own parameters to the
            native parameters of its shape (see `parameterised_init_from`).
        """
        self.init_from = init_from
        self.signature_from = signature_from
        self.fixed = fixed
        self.defaults = defaults
        self.after_init = after_init
        self.native_from = native_from

    def __repr__(self):
        parents = ", ".join(cls.__qualname__ for cls in self.init_from)
        return f"Derivation(init_from=({parents}), fixed={self.fixed!r})"


def _parameters_of(cls: type):
    """
    The named parameters of `cls.__init__`, excluding `self`.
    """
    parameters = list(inspect.signature(cls.__init__).parameters.values())[1:]

    for parameter in parameters:
        if parameter.kind in _VARIADIC:
            raise TypeError(
                f"Cannot derive a constructor from {cls.__qualname__}, whose constructor "
                f"takes *args or **kwargs."
            )

    return parameters


def _sections_from(doc: Optional[str]) -> Tuple[str, Dict[str, str], str]:
    """
    Split a numpy-style docstring around its `Parameters` section.

    Returns the text before the section, its entries keyed by parameter name (each
    with its description lines indented by four spaces), and the text of any sections
    after it (for example `References`). A docstring without a `Parameters` section
    is returned whole as the text before it.
    """
    if not doc:
        return "", {}, ""

    lines = inspect.cleandoc(doc).splitlines()

    def is_section_header(i):
        return (
            i + 1 < len(lines)
            and lines[i]
            and not lines[i][0].isspace()
            and set(lines[i + 1].strip()) == {"-"}
        )

    try:
        start = next(
            i
            for i in range(len(lines))
            if lines[i].strip() == "Parameters" and is_section_header(i)
        )
    except StopIteration:
        return "\n".join(lines).strip(), {}, ""

    entries = {}
    name = None
    end = len(lines)

    for i in range(start + 2, len(lines)):
        line = lines[i]

        if is_section_header(i):
            end = i
            break

        if line and not line[0].isspace():
            name = re.split(r"[\s:]", line.strip(), maxsplit=1)[0]
            entries[name] = []
        elif name is not None:
            entries[name].append(line)

    before = "\n".join(lines[:start]).strip()
    after = "\n".join(lines[end:]).strip()
    entries = {
        name: "\n".join(description).rstrip() for name, description in entries.items()
    }

    return before, entries, after


def _parameter_docs_from(doc: Optional[str]) -> Dict[str, str]:
    """
    The entries of the numpy-style `Parameters` section of a docstring, keyed by
    parameter name, each with its description lines indented by four spaces.
    """
    return _sections_from(doc)[1]


def _docstring_from(
    cls: type,
    names: Tuple[str, ...],
    after_init: Optional[type],
    extra_docs: Tuple[str, ...] = (),
) -> str:
    """
    The docstring of a derived constructor.

    It is the class's own docstring (or else the first paragraph of its first parent's
    constructor docstring) with a single `Parameters` section for the parameters of
    the signature, placed before any later sections of the class docstring such as
    `References`. Each parameter's entry is the first one found in the class
    docstring's own `Parameters` section, then in `extra_docs` (for example the
    docstring of a parameterised profile's `native_from` function), then in the
    documentation of `after_init`, then in the constructors of the classes of the MRO.
    """
    if cls.__doc__:
        summary, own_entries, after = _sections_from(cls.__doc__)
    else:
        parent_doc = cls.__mro__[1].__init__.__doc__ or ""
        summary, own_entries, after = (
            inspect.cleandoc(parent_doc).split("\n\n")[0],
            {},
            "",
        )

    sources = ([after_init] if after_init is not None else []) + list(cls.__mro__[1:])
    docs = list(extra_docs) + [source.__init__.__doc__ for source in sources]

    entries = []

    for name in names:
        description = own_entries.get(name)
        for doc in docs:
            if description is not None:
                break
            description = _parameter_docs_from(doc).get(name)
        entries.append(f"{name}\n{description}" if description else name)

    doc = summary

    if entries:
        doc += "\n\nParameters\n----------\n" + "\n".join(entries)

    if after:
        doc += "\n\n" + after

    return doc


def derived_init_from(
    cls: type,
    fixed: Optional[Dict[str, object]] = None,
    defaults: Optional[Dict[str, object]] = None,
    init_from: Optional[Tuple[type, ...]] = None,
    signature_from: Optional[type] = None,
    after_init: Optional[type] = None,
):
    """
    The constructor of a profile class derived from its parents' constructors, and the
    record of the derivation.

    The signature has the parameters of `after_init` first, then those of
    `signature_from` followed by any other parameter of an `init_from` parent, in
    their order and with their defaults and annotations, less the `fixed` parameters
    and with the `defaults` applied. The constructor calls each `init_from` parent's
    constructor with the parameters it accepts (a fixed parameter with its fixed
    value), then `after_init`'s constructor with its own parameters.

    Parameters
    ----------
    cls
        The class being declared. Its first base class is the default `init_from`.
    fixed
        Parameters removed from the signature and passed with the given value, for
        example `{"intensity": 1.0}` for a linear light profile or
        `{"ell_comps": (0.0, 0.0)}` for a spherical profile.
    defaults
        Parameters whose default differs from the parent's, for example `{"radius_break": 0.01}`.
    init_from
        The parent classes whose constructors are called, in order. Defaults to the first base class.
    signature_from
        The parent class whose parameter order the signature follows. Defaults to the first `init_from`.
    after_init
        A class whose constructor is called last, with its parameters placed at the
        front of the signature (for example `LightProfileSNR` and its `signal_to_noise_ratio`).
    """
    fixed = dict(fixed or {})
    defaults = dict(defaults or {})
    init_from = tuple(init_from or (cls.__bases__[0],))
    signature_from = signature_from or init_from[0]

    parameters = {}
    for parent in (signature_from,) + init_from:
        for parameter in _parameters_of(parent):
            parameters.setdefault(parameter.name, parameter)

    unknown = (set(fixed) | set(defaults)) - set(parameters)
    if unknown:
        raise TypeError(
            f"{cls.__qualname__} fixes or sets defaults for {sorted(unknown)}, which no "
            f"parent constructor takes."
        )

    after_parameters = _parameters_of(after_init) if after_init is not None else []

    signature = [
        parameter.replace(default=defaults.get(parameter.name, parameter.default))
        for parameter in after_parameters
        + [p for name, p in parameters.items() if name not in fixed]
    ]

    namespace = {"_init_from": init_from, "_after_init": after_init, "_fixed": fixed}

    arguments = []
    for parameter in signature:
        argument = parameter.name
        if parameter.annotation is not _EMPTY:
            namespace[f"_annotation_{parameter.name}"] = parameter.annotation
            argument += f": _annotation_{parameter.name}"
        if parameter.default is not _EMPTY:
            namespace[f"_default_{parameter.name}"] = parameter.default
            argument += f" = _default_{parameter.name}"
        arguments.append(argument)

    remaining = {parameter.name for parameter in signature}

    body = []
    for index, parent in enumerate(init_from):
        passed = ", ".join(
            f"{p.name}=_fixed[{p.name!r}]" if p.name in fixed else f"{p.name}={p.name}"
            for p in _parameters_of(parent)
            if p.name in fixed or p.name in remaining
        )
        body.append(f"    _init_from[{index}].__init__(self, {passed})")

    if after_init is not None:
        passed = ", ".join(f"{p.name}={p.name}" for p in after_parameters)
        body.append(f"    _after_init.__init__(self, {passed})")

    source = f"def __init__(self, {', '.join(arguments)}):\n" + "\n".join(body) + "\n"

    exec(
        compile(source, f"<derived {cls.__module__}.{cls.__qualname__}>", "exec"),
        namespace,
    )

    init = namespace["__init__"]
    init.__module__ = cls.__module__
    init.__qualname__ = f"{cls.__qualname__}.__init__"
    init.__doc__ = _docstring_from(
        cls=cls,
        names=tuple(parameter.name for parameter in signature),
        after_init=after_init,
    )

    derivation = Derivation(
        init_from=init_from,
        signature_from=signature_from,
        fixed=fixed,
        defaults=defaults,
        after_init=after_init,
    )

    return init, derivation


_GEOMETRY_PARAMETERS = ("centre", "ell_comps")


def parameterised_init_from(cls: type, native_from: Callable):
    """
    The constructor of a profile parameterised by physical parameters that a function
    converts to the native parameters of its shape, and the record of the derivation.

    For example the NFW profile parameterised by its mass at 200 times the critical
    density declares its shape and one pure function::

        def native_from(mass_at_200: float = 1e9, redshift_object: float = 0.5, ...):
            kappa_s, scale_radius, _ = mcr_util.kappa_s_and_scale_radius_for_duffy(...)
            return {"kappa_s": kappa_s, "scale_radius": scale_radius}

        class NFWMCRDuffySph(NFWSph, native_from=native_from):
            ...

    The signature is the shape's leading geometry parameters (`centre`, and `ell_comps`
    for an elliptical shape) followed by the function's parameters, with their defaults
    and annotations. The constructor stores the function's parameters that the shape
    does not take, in their declared order, then calls the shape with the geometry and
    the native parameters the function returns. A parameter the shape also takes (for
    example a gNFW's `inner_slope`) is passed to the shape through the returned dict,
    which stores it.

    Parameters
    ----------
    cls
        The class being declared. Its first base class is the shape.
    native_from
        The function converting the class's own parameters to a dict of the shape's native
        parameters.
    """
    shape = cls.__bases__[0]

    shape_parameters = _parameters_of(shape)
    shape_names = {parameter.name for parameter in shape_parameters}

    geometry = []
    for parameter in shape_parameters:
        if parameter.name not in _GEOMETRY_PARAMETERS:
            break
        geometry.append(parameter)

    own = list(inspect.signature(native_from).parameters.values())

    for parameter in own:
        if parameter.kind in _VARIADIC:
            raise TypeError(
                f"The native_from function of {cls.__qualname__} takes *args or **kwargs."
            )
        if parameter.name in _GEOMETRY_PARAMETERS:
            raise TypeError(
                f"The native_from function of {cls.__qualname__} takes {parameter.name}, "
                f"which the shape's constructor receives directly."
            )

    signature = geometry + own
    stored = [parameter.name for parameter in own if parameter.name not in shape_names]

    namespace = {"_shape": shape, "_native_from": native_from}

    arguments = []
    for parameter in signature:
        argument = parameter.name
        if parameter.annotation is not _EMPTY:
            namespace[f"_annotation_{parameter.name}"] = parameter.annotation
            argument += f": _annotation_{parameter.name}"
        if parameter.default is not _EMPTY:
            namespace[f"_default_{parameter.name}"] = parameter.default
            argument += f" = _default_{parameter.name}"
        arguments.append(argument)

    body = [f"    self.{name} = {name}" for name in stored]
    body.append(
        "    _native = _native_from("
        + ", ".join(f"{p.name}={p.name}" for p in own)
        + ")"
    )
    body.append(
        "    _shape.__init__(self, "
        + "".join(f"{p.name}={p.name}, " for p in geometry)
        + "**_native)"
    )

    source = f"def __init__(self, {', '.join(arguments)}):\n" + "\n".join(body) + "\n"

    exec(
        compile(source, f"<derived {cls.__module__}.{cls.__qualname__}>", "exec"),
        namespace,
    )

    init = namespace["__init__"]
    init.__module__ = cls.__module__
    init.__qualname__ = f"{cls.__qualname__}.__init__"
    init.__doc__ = _docstring_from(
        cls=cls,
        names=tuple(parameter.name for parameter in signature),
        after_init=None,
        extra_docs=(native_from.__doc__,),
    )

    derivation = Derivation(
        init_from=(shape,),
        signature_from=shape,
        fixed={},
        defaults={},
        after_init=None,
        native_from=native_from,
    )

    return init, derivation
