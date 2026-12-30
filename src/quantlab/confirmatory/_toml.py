"""Write plain settings as TOML. Python only reads it, and a library for one file would be one more to install."""

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

BARE = re.compile(r"[A-Za-z0-9_-]+")


def dumps(values: Mapping[str, Any], name: str = "") -> str:
    """Values first and tables after, as TOML asks. What is None is left out: TOML has no word for it."""
    given = {key: value for key, value in values.items() if value is not None}
    lines = [f"{_key(key)} = {_value(value)}\n" for key, value in given.items() if not isinstance(value, Mapping)]
    for key, value in given.items():
        if isinstance(value, Mapping):
            place = f"{name}.{_key(key)}" if name else _key(key)
            lines.append(f"\n[{place}]\n{dumps(value, place)}")
    return "".join(lines)


def _key(key: str) -> str:
    return key if BARE.fullmatch(key) else _text(key)


def _text(value: str) -> str:
    return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")


def _value(value: object) -> str:
    match value:
        case bool():
            return "true" if value else "false"
        case str():
            return _text(value)
        case int() | float():
            return repr(value)
        case Mapping():
            return "{ " + ", ".join(f"{_key(str(key))} = {_value(inner)}" for key, inner in value.items()) + " }"
        case Sequence():
            return "[" + ", ".join(_value(inner) for inner in value) + "]"
        case _:
            raise TypeError(f"TOML has no way to write {type(value).__name__}")
