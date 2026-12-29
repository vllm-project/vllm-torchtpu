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
"""Strict parsing of one ``additional_config`` section into a frozen dataclass.

Shared by the option modules of the TPU sections and by the Qwen3.5 model
settings. The accepted keys and their types come from the dataclass's fields,
read with ``typing.get_type_hints``, so a module may use
``from __future__ import annotations``. A check that a type cannot express,
such as a positive int, goes in the dataclass's ``__post_init__``. This module
imports only the standard library, so the platform can parse a section before
any model layer is loaded.
"""

import dataclasses
import types
import typing
from collections.abc import Mapping
from typing import Any, Literal, get_args, get_origin


def _is_choice(value: Any, literal: Any) -> bool:
    """Whether ``value`` is one of the values of the ``Literal`` ``literal``."""
    # `True == 1` and `1 == True`, so compare the type as well.
    return any(type(value) is type(c) and value == c for c in get_args(literal))


def _is_instance(value: Any, want: type) -> bool:
    """Whether ``value`` has exactly the type ``want``: ``1`` is not a bool and
    ``True`` is not an int. A float field also takes an int."""
    return type(value) is want or (want is float and type(value) is int)


def _type_name(alt: Any) -> str:
    if get_origin(alt) is Literal:
        return f"one of {list(get_args(alt))}"
    return getattr(alt, "__name__", repr(alt))


def _check(section: str, name: str, value: Any, want: Any) -> None:
    """Raise ``ValueError`` unless ``value`` fits the field annotation
    ``want``: a class (``bool``, ``int``, ``float``, ``str``), a ``Literal``,
    or a union of those with ``None``."""
    origin = get_origin(want)
    if origin is None and isinstance(want, type):
        if not _is_instance(value, want):
            raise ValueError(
                f"additional_config.{section}.{name} must be a "
                f"{want.__name__}, got {value!r}"
            )
        return
    if origin is Literal:
        if not _is_choice(value, want):
            raise ValueError(
                f"additional_config.{section}.{name} must be one of "
                f"{list(get_args(want))}, got {value!r}"
            )
        return
    if origin not in (typing.Union, types.UnionType):
        raise TypeError(
            f"additional_config.{section}.{name}: unsupported field type {want!r}"
        )
    alternatives = get_args(want)
    for alt in alternatives:
        if alt is type(None):
            if value is None:
                return
        elif get_origin(alt) is Literal:
            if _is_choice(value, alt):
                return
        elif isinstance(alt, type) and _is_instance(value, alt):
            return
    names = " | ".join(_type_name(a) for a in alternatives)
    raise ValueError(
        f"additional_config.{section}.{name} must be {names}, got "
        f"{type(value).__name__} {value!r}"
    )


def parse[T](options_cls: type[T], section: str, raw: Any) -> T:
    """The section ``raw`` as ``options_cls``; None gives the defaults.

    Strict: a value that is not a mapping, an unknown key, or a value that
    does not fit its field's annotation (``1`` for a bool, say) raises
    ``ValueError``, as does any check in ``options_cls.__post_init__``.
    """
    if raw is None:
        return options_cls()
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"additional_config.{section} must be a JSON object, "
            f"got {type(raw).__name__}"
        )
    hints = typing.get_type_hints(options_cls)
    # dataclasses.fields is typed for DataclassInstance, which a type
    # parameter cannot name; every caller passes a frozen dataclass.
    # pyrefly: ignore[bad-argument-type]
    fields = {f.name: hints[f.name] for f in dataclasses.fields(options_cls)}
    unknown = sorted(str(k) for k in raw if k not in fields)
    if unknown:
        raise ValueError(
            f"additional_config.{section} has unknown keys {unknown}; "
            f"valid keys: {sorted(fields)}"
        )
    for name, value in raw.items():
        _check(section, name, value, fields[name])
    return options_cls(**dict(raw))


def get[T](options_cls: type[T], section: str, vllm_config: Any) -> T:
    """The section of ``vllm_config.additional_config`` as ``options_cls``."""
    additional = vllm_config.additional_config
    if not isinstance(additional, dict):
        return options_cls()
    return parse(options_cls, section, additional.get(section))
