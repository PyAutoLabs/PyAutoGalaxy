"""
Pin the model-composition identity of every public profile class.

A lens model's unique identifier is an md5 over its `af.Model`. For a profile it
depends on the class path, the constructor argument names, the default priors
and (through the prior lookup, which walks `__bases__`) the base classes. The
same class path is written into `model.json` and pickled samples and imported
back when a result is loaded.

This test records all of that for every public class reachable from the profile
namespaces of `autogalaxy` and compares it against a committed golden file:

- the class path and the MRO (full module paths);
- the constructor signature;
- the prior count and, for every prior of a default `af.Model`, its class and
  parameters;
- the model identifier (or the error a default `af.Model` raises today);
- for every linear light profile, the class path of its `standard_lp_parent`.

A refactor of `autogalaxy/profiles` that is meant to keep the API must leave
this test passing unchanged. The golden file is only ever rewritten on
purpose, when a change to it is intended and reviewed:

    python -m test_autogalaxy.profiles.test_profile_identity --write
"""

import inspect
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import pytest

import autofit as af
import autogalaxy as ag
from autofit.mapper.identifier import Identifier
from autogalaxy.profiles.light.linear.abstract import LightProfileLinear

GOLDEN_PATH = Path(__file__).resolve().parent / "files" / "profile_identity.json"

NAMESPACES = (
    "lp",
    "lp_linear",
    "lp_operated",
    "lp_linear_operated",
    "lp_snr",
    "lp_basis",
    "mp",
    "lmp",
    "lmp_linear",
    "ps",
)


def _normalise(text: str) -> str:
    """
    Remove what varies between runs and machines from a printed value: memory
    addresses of default objects and the file path of a printed module.
    """
    text = re.sub(r" at 0x[0-9a-fA-F]+>", ">", text)
    text = re.sub(r"<module '([\w.]+)' from '[^']*'>", r"<module '\1'>", text)
    return text


# `Union[`, `Optional[` or `typing.Union[`..., not part of a longer dotted name.
_UNION_HEAD = re.compile(r"(?<![\w.])(?:typing\.)?(Union|Optional)\[")


def _split_top_level(text: str) -> list:
    """
    Split `text` at the commas that are not inside brackets or parentheses.
    """
    parts, depth, start = [], 0, 0
    for i, char in enumerate(text):
        if char in "[(":
            depth += 1
        elif char in "])":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return [part.strip() for part in parts]


def _pep604(text: str) -> str:
    """
    Print every `Union[A, B]` as `A | B` and every `Optional[A]` as `A | None`,
    nested ones included.

    Python 3.14 prints unions this way and 3.12/3.13 do not, so the recorded
    signature would otherwise depend on the Python version (PyAutoGalaxy#815).
    Rewriting to the 3.14 form gives one golden file for every supported Python.
    """
    out, i = [], 0
    while True:
        match = _UNION_HEAD.search(text, i)
        if match is None:
            out.append(text[i:])
            return "".join(out)
        out.append(text[i : match.start()])
        depth, j = 1, match.end()
        while depth:
            depth += {"[": 1, "]": -1}.get(text[j], 0)
            j += 1
        args = [_pep604(arg) for arg in _split_top_level(text[match.end() : j - 1])]
        args = ["None" if arg == "NoneType" else arg for arg in args]
        if match.group(1) == "Optional":
            args.append("None")
        out.append(" | ".join(args))
        i = j


def _class_path(cls) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def _prior_record(prior) -> dict:
    record = dict(prior.dict())
    record.pop("id", None)
    return record


def _class_record(cls) -> dict:
    record = {
        "class_path": _class_path(cls),
        "mro": [_class_path(base) for base in cls.__mro__],
    }

    try:
        record["signature"] = _pep604(_normalise(str(inspect.signature(cls))))
    except (TypeError, ValueError) as e:
        record["signature"] = f"ERROR {type(e).__name__}"

    try:
        model = af.Model(cls)
        record["prior_count"] = model.prior_count
        record["priors"] = {
            ".".join(path): _prior_record(prior)
            for path, prior in model.path_priors_tuples
        }
        record["identifier"] = str(Identifier(model))
    except Exception as e:
        record["model_error"] = _normalise(f"{type(e).__name__}: {str(e)[:120]}")

    if issubclass(cls, LightProfileLinear):
        # `standard_lp_parent` reads only the class, so an uninitialised instance
        # serves for classes (the shapelets) whose constructor needs arguments.
        try:
            record["standard_lp_parent"] = _class_path(
                cls.__new__(cls).standard_lp_parent
            )
        except Exception as e:
            record["standard_lp_parent"] = _normalise(
                f"ERROR {type(e).__name__}: {str(e)[:120]}"
            )

    return record


def profile_identity_snapshot() -> dict:
    """
    The identity record of every public profile class, keyed by
    `<namespace>.<name>` (for example `lp_linear.Sersic`).
    """
    snapshot = {}
    for namespace_name in NAMESPACES:
        namespace = getattr(ag, namespace_name)
        for name in sorted(dir(namespace)):
            if name.startswith("_"):
                continue
            cls = getattr(namespace, name)
            if not inspect.isclass(cls) or not cls.__module__.startswith("autogalaxy"):
                continue
            snapshot[f"{namespace_name}.{name}"] = _class_record(cls)
    return snapshot


def _round_trip(snapshot: dict) -> dict:
    """
    The snapshot as it reads back from JSON, so tuples and lists compare equal.
    """
    return json.loads(json.dumps(snapshot, sort_keys=True))


def _load_golden() -> dict:
    if not GOLDEN_PATH.exists():
        return {}
    with open(GOLDEN_PATH) as f:
        return json.load(f)


@lru_cache(maxsize=None)
def _current_json() -> str:
    return json.dumps(profile_identity_snapshot(), sort_keys=True)


def _current() -> dict:
    return json.loads(_current_json())


GOLDEN = _load_golden()


def test__public_profile_names_are_unchanged():
    current = _current()

    missing = sorted(set(GOLDEN) - set(current))
    added = sorted(set(current) - set(GOLDEN))

    assert not missing and not added, (
        f"Public profile names changed. Missing: {missing}. Added: {added}. "
        "If intended, regenerate the golden file (see this module's docstring)."
    )


# Signatures as Python 3.12/3.13 and Python 3.14 print them, from the
# PyAutoHands Python Version Matrix run 46424517429 (PyAutoGalaxy#815).
_SIGNATURES_PY313_PY314 = [
    (
        "(deflections_y: numpy.ndarray, deflections_x: numpy.ndarray, image_plane_grid: Union[numpy.ndarray, autoarray.structures.grids.uniform_2d.Grid2D, autoarray.structures.grids.irregular_2d.Grid2DIrregular], mask: autoarray.mask.mask_2d.Mask2D, extrapolate: str = 'nearest', Hy: Optional[scipy.sparse._matrix.spmatrix] = None, Hx: Optional[scipy.sparse._matrix.spmatrix] = None)",
        "(deflections_y: numpy.ndarray, deflections_x: numpy.ndarray, image_plane_grid: numpy.ndarray | autoarray.structures.grids.uniform_2d.Grid2D | autoarray.structures.grids.irregular_2d.Grid2DIrregular, mask: autoarray.mask.mask_2d.Mask2D, extrapolate: str = 'nearest', Hy: scipy.sparse._matrix.spmatrix | None = None, Hx: scipy.sparse._matrix.spmatrix | None = None)",
    ),
    (
        "(grid: Union[numpy.ndarray, autoarray.structures.grids.uniform_1d.Grid1D, autoarray.structures.grids.uniform_2d.Grid2D, autoarray.structures.grids.irregular_2d.Grid2DIrregular], blurring_grid: Union[numpy.ndarray, autoarray.structures.grids.uniform_1d.Grid1D, autoarray.structures.grids.uniform_2d.Grid2D, autoarray.structures.grids.irregular_2d.Grid2DIrregular], psf: Optional[autoarray.operators.convolver.Convolver], light_profile_list: List[autogalaxy.profiles.light.linear.abstract.LightProfileLinear], regularization=typing.Optional[autoarray.inversion.regularization.abstract.AbstractRegularization], settings=<autoarray.settings.Settings object>, xp=<module 'numpy'>)",
        "(grid: numpy.ndarray | autoarray.structures.grids.uniform_1d.Grid1D | autoarray.structures.grids.uniform_2d.Grid2D | autoarray.structures.grids.irregular_2d.Grid2DIrregular, blurring_grid: numpy.ndarray | autoarray.structures.grids.uniform_1d.Grid1D | autoarray.structures.grids.uniform_2d.Grid2D | autoarray.structures.grids.irregular_2d.Grid2DIrregular, psf: autoarray.operators.convolver.Convolver | None, light_profile_list: List[autogalaxy.profiles.light.linear.abstract.LightProfileLinear], regularization=autoarray.inversion.regularization.abstract.AbstractRegularization | None, settings=<autoarray.settings.Settings object>, xp=<module 'numpy'>)",
    ),
    (
        "(lensing_potential: numpy.ndarray, image_plane_grid: Union[numpy.ndarray, autoarray.structures.grids.uniform_2d.Grid2D, autoarray.structures.grids.irregular_2d.Grid2DIrregular], mask: autoarray.mask.mask_2d.Mask2D, extrapolate: str = 'nearest', Hy: Optional[scipy.sparse._matrix.spmatrix] = None, Hx: Optional[scipy.sparse._matrix.spmatrix] = None, Hyy: Optional[scipy.sparse._matrix.spmatrix] = None, Hxx: Optional[scipy.sparse._matrix.spmatrix] = None)",
        "(lensing_potential: numpy.ndarray, image_plane_grid: numpy.ndarray | autoarray.structures.grids.uniform_2d.Grid2D | autoarray.structures.grids.irregular_2d.Grid2DIrregular, mask: autoarray.mask.mask_2d.Mask2D, extrapolate: str = 'nearest', Hy: scipy.sparse._matrix.spmatrix | None = None, Hx: scipy.sparse._matrix.spmatrix | None = None, Hyy: scipy.sparse._matrix.spmatrix | None = None, Hxx: scipy.sparse._matrix.spmatrix | None = None)",
    ),
    (
        "(profile_list: List[Union[autogalaxy.profiles.light.abstract.LightProfile, autogalaxy.profiles.mass.abstract.abstract.MassProfile]], regularization: Optional[autoarray.inversion.regularization.abstract.AbstractRegularization] = None)",
        "(profile_list: List[autogalaxy.profiles.light.abstract.LightProfile | autogalaxy.profiles.mass.abstract.abstract.MassProfile], regularization: autoarray.inversion.regularization.abstract.AbstractRegularization | None = None)",
    ),
]


@pytest.mark.parametrize("py313, py314", _SIGNATURES_PY313_PY314)
def test__signature_text_is_the_same_on_python_313_and_314(py313, py314):
    assert _pep604(py313) == py314
    assert _pep604(py314) == py314


def test__pep604_rewrites_nested_and_none_unions():
    assert _pep604("(a: Union[int, NoneType, str])") == "(a: int | None | str)"
    assert _pep604("(a: Optional[Tuple[float, float]])") == "(a: Tuple[float, float] | None)"
    assert _pep604("(a: List[Optional[Union[int, str]]])") == "(a: List[int | str | None])"
    assert _pep604("(a: mymodule.Union[int])") == "(a: mymodule.Union[int])"


@pytest.mark.parametrize("key", sorted(GOLDEN))
def test__profile_identity_is_unchanged(key):
    current = _current()

    if key not in current:
        pytest.fail(f"{key} is no longer public")

    expected = GOLDEN[key]
    actual = current[key]

    differences = [
        f"  {field}:\n    golden:  {expected.get(field)!r}\n    current: {actual.get(field)!r}"
        for field in sorted(set(expected) | set(actual))
        if expected.get(field) != actual.get(field)
    ]

    assert not differences, (
        f"The identity of {key} changed:\n"
        + "\n".join(differences)
        + "\nIf intended, regenerate the golden file (see this module's docstring)."
    )


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        sys.exit(
            "usage: python -m test_autogalaxy.profiles.test_profile_identity --write"
        )
    snapshot = _round_trip(profile_identity_snapshot())
    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(GOLDEN_PATH, "w") as f:
        json.dump(snapshot, f, indent=1, sort_keys=True)
        f.write("\n")
    with_identifier = sum("identifier" in record for record in snapshot.values())
    print(
        f"wrote {GOLDEN_PATH}: {len(snapshot)} names, {with_identifier} with an identifier"
    )
