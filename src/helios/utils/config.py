"""Strict YAML -> dataclass loading shared by the model, data and train configs.

- Unknown keys raise ``KeyError`` (catches typos such as ``btach_size``).
- Values are coerced to the declared type: ``1e-3`` (which YAML reads as a string)
  becomes a float, ``[0.9, 0.95]`` becomes ``tuple[float, float]``.
- Booleans must be real YAML booleans and ints must be whole numbers.
- Keys left out of the YAML fall back to the dataclass defaults.
"""

import types
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Union, get_args, get_origin, get_type_hints

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]


def build_dataclass(cls, data, prefix=""):
    """Recursively build ``cls`` from a (possibly partial) mapping."""
    where = prefix or "root"

    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise TypeError(f"config section '{where}' must be a mapping, got {type(data).__name__}")

    hints = get_type_hints(cls)
    known = {f.name for f in fields(cls)}

    unknown = set(data) - known
    if unknown:
        raise KeyError(f"unknown config key(s) in '{where}': {sorted(unknown)}")

    kwargs = {}
    for name, value in data.items():
        key = f"{prefix}.{name}" if prefix else name
        kwargs[name] = _coerce(hints[name], value, key)

    return cls(**kwargs)


def _coerce(hint, value, key):
    origin = get_origin(hint)
    args = get_args(hint)

    # Optional[T] / T | None
    if origin in (Union, types.UnionType):
        if value is None:
            if type(None) in args:
                return None
            raise TypeError(f"config key '{key}' must not be null")
        options = [a for a in args if a is not type(None)]
        errors = []
        for option in options:
            try:
                return _coerce(option, value, key)
            except (TypeError, ValueError) as e:
                errors.append(str(e))
        raise TypeError(f"config key '{key}': {'; '.join(errors)}")

    if is_dataclass(hint):
        return build_dataclass(hint, value, key)

    if origin in (list, tuple):
        if not isinstance(value, (list, tuple)):
            raise TypeError(f"config key '{key}' must be a list, got {value!r}")
        if origin is list:
            return [_coerce(args[0], v, f"{key}[{i}]") for i, v in enumerate(value)]
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_coerce(args[0], v, f"{key}[{i}]") for i, v in enumerate(value))
        if len(value) != len(args):
            raise TypeError(f"config key '{key}' must have {len(args)} items, got {len(value)}")
        return tuple(_coerce(a, v, f"{key}[{i}]") for i, (a, v) in enumerate(zip(args, value)))

    if value is None:
        raise TypeError(f"config key '{key}' must not be null")

    if hint is bool:
        if not isinstance(value, bool):
            raise TypeError(f"config key '{key}' must be true/false, got {value!r}")
        return value

    if hint is int:
        if isinstance(value, bool):
            raise TypeError(f"config key '{key}' must be an integer, got {value!r}")
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise TypeError(f"config key '{key}' must be an integer, got {value!r}") from None
        if not number.is_integer():
            raise TypeError(f"config key '{key}' must be an integer, got {value!r}")
        return int(number)

    if hint is float:
        if isinstance(value, bool):
            raise TypeError(f"config key '{key}' must be a number, got {value!r}")
        try:
            return float(value)
        except (TypeError, ValueError):
            raise TypeError(f"config key '{key}' must be a number, got {value!r}") from None

    if hint is str:
        return str(value)

    return hint(value)


def to_plain(obj):
    """Dataclass -> nested dict/list that ``yaml.safe_dump`` and ``json`` accept."""
    if is_dataclass(obj):
        return {f.name: to_plain(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, (list, tuple)):
        return [to_plain(v) for v in obj]
    if isinstance(obj, dict):
        return {k: to_plain(v) for k, v in obj.items()}
    if isinstance(obj, Path):
        return str(obj)
    return obj


def read_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f) or {}


def write_yaml(data, path):
    with open(path, "w") as f:
        yaml.safe_dump(to_plain(data), f, sort_keys=False)


def resolve_path(path):
    """Resolve a config path relative to the repo root (absolute paths are kept)."""
    path = Path(path).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path
