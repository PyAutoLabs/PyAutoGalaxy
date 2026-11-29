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
        record["signature"] = _normalise(str(inspect.signature(cls)))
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
