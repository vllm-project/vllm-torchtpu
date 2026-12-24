# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Parse an ``--additional-config`` section into a frozen dataclass.

A section whose settings are the fields of a frozen dataclass is parsed with
``parse_section``. The accepted keys and their types come from the dataclass,
so a key it does not declare, or a value of the wrong type, raises
``ValueError`` at engine start instead of being ignored. A check that a type
cannot express, such as a positive int, goes in the dataclass's
``__post_init__``. This module imports only the standard library, so the
platform can parse sections before any model layer is loaded.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from collections.abc import Mapping
from typing import Any, ClassVar, Literal, Protocol, get_args, get_origin


class _Dataclass(Protocol):
    __dataclass_fields__: ClassVar[dict[str, dataclasses.Field[Any]]]


def _is_choice(value: Any, literal: Any) -> bool:
    """Whether ``value`` is one of the values of the ``Literal`` ``literal``."""
    # `True == 1` and `1 == True`, so compare the type as well.
    return any(type(value) is type(c) and value == c for c in get_args(literal))


def _type_name(alt: Any) -> str:
    if get_origin(alt) is Literal:
        return f"one of {list(get_args(alt))}"
    return getattr(alt, "__name__", repr(alt))


def _check_value(section: str, key: str, value: Any, expected: Any) -> None:
    origin = get_origin(expected)
    if origin is Literal:
        if not _is_choice(value, expected):
            raise ValueError(
                f"additional_config[{section!r}][{key!r}] must be one of "
                f"{list(get_args(expected))}, got {value!r}"
            )
        return
    if origin in (typing.Union, types.UnionType):
        alternatives = get_args(expected)
    else:
        alternatives = (expected,)
    for alt in alternatives:
        # A `Literal[...] | None` field: the Literal is one of the alternatives.
        if get_origin(alt) is Literal and _is_choice(value, alt):
            return
        if alt is type(None) and value is None:
            return
        if alt is bool and type(value) is bool:
            return
        # A bool is an int in Python; an int or float field must not take one.
        if alt is int and type(value) is int:
            return
        if alt is float and type(value) in (int, float):
            return
        if alt is str and isinstance(value, str):
            return
    names = " | ".join(_type_name(a) for a in alternatives)
    raise ValueError(
        f"additional_config[{section!r}][{key!r}] must be {names}, got "
        f"{type(value).__name__} {value!r}"
    )


def parse_section[T: _Dataclass](
    raw: Any, schema: type[T], *, section: str, kind: str
) -> T:
    """``schema`` built from one ``additional_config[section]`` value.

    ``schema`` is a frozen dataclass whose fields all have defaults; its field
    annotations may be ``bool``, ``int``, ``float``, ``str``, a ``Literal`` of
    such values, or a union of those with ``None``. ``kind`` names the
    settings in the unknown-key message ("Unknown <kind> setting(s)").

    ``None`` or an empty mapping gives the defaults. A value that is not a
    mapping, an unknown key, or a value of the wrong type raises
    ``ValueError``, as does any check in ``schema.__post_init__``.
    """
    if raw is None:
        return schema()
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"additional_config[{section!r}] must be a JSON object, got "
            f"{type(raw).__name__} {raw!r}"
        )
    hints = typing.get_type_hints(schema)
    types_by_key = {f.name: hints[f.name] for f in dataclasses.fields(schema)}
    unknown = sorted(str(k) for k in raw if k not in types_by_key)
    if unknown:
        known = ", ".join(sorted(types_by_key)) or "none yet"
        raise ValueError(
            f"Unknown {kind} setting(s) {unknown} in additional_config"
            f"[{section!r}]; known settings: {known}"
        )
    for key, value in raw.items():
        _check_value(section, key, value, types_by_key[key])
    return schema(**dict(raw))
