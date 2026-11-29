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
from typing import Dict, Optional, Tuple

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
        """
        self.init_from = init_from
        self.signature_from = signature_from
        self.fixed = fixed
        self.defaults = defaults
        self.after_init = after_init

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


def _parameter_docs_from(doc: Optional[str]) -> Dict[str, str]:
    """
    The entries of the numpy-style `Parameters` section of a docstring, keyed by
    parameter name, each with its description lines indented by four spaces.
    """
    if not doc:
        return {}

    lines = inspect.cleandoc(doc).splitlines()

    try:
        start = next(
            i
            for i, line in enumerate(lines[:-1])
            if line.strip() == "Parameters" and set(lines[i + 1].strip()) == {"-"}
        )
    except StopIteration:
        return {}

    entries = {}
    name = None

    for i in range(start + 2, len(lines)):
        line = lines[i]

        next_line = lines[i + 1] if i + 1 < len(lines) else ""
        if line and not line[0].isspace() and set(next_line.strip()) == {"-"}:
            break

        if line and not line[0].isspace():
            name = re.split(r"[\s:]", line.strip(), maxsplit=1)[0]
            entries[name] = []
        elif name is not None:
            entries[name].append(line)

    return {
        name: "\n".join(description).rstrip() for name, description in entries.items()
    }


def _docstring_from(
    cls: type,
    names: Tuple[str, ...],
    after_init: Optional[type],
) -> str:
    """
    The docstring of a derived constructor: the class's own docstring, or else the first
    paragraph of its first parent's, followed by a `Parameters` section built from the
    first entry for each parameter found in the documentation of `after_init` and then
    of the classes of the MRO.
    """
    if cls.__doc__:
        summary = inspect.cleandoc(cls.__doc__)
    else:
        parent_doc = cls.__mro__[1].__init__.__doc__ or ""
        summary = inspect.cleandoc(parent_doc).split("\n\n")[0]

    sources = ([after_init] if after_init is not None else []) + list(cls.__mro__[1:])

    entries = []

    for name in names:
        description = None
        for source in sources:
            description = _parameter_docs_from(source.__init__.__doc__).get(name)
            if description is not None:
                break
        entries.append(f"{name}\n{description}" if description else name)

    if not entries:
        return summary

    return summary + "\n\nParameters\n----------\n" + "\n".join(entries)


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
