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
"""The shared ``additional_config`` section parser, ``config_section``."""

import dataclasses
import types
from typing import Literal

import pytest

from vllm_torchtpu import config_section


@dataclasses.dataclass(frozen=True)
class _Classes:
    """Fields annotated with classes, as the TPU option modules write them."""

    flag: bool = False
    port: int = 0
    ratio: float = 1.0
    name: str = ""


@dataclasses.dataclass(frozen=True)
class _Typed:
    """String annotations, as a module with ``from __future__ import
    annotations`` has them, of a Literal and two optional fields."""

    mode: "Literal['off', 'pvs']" = "off"
    page: "int | None" = None
    choice: "Literal['off', 'pvs'] | None" = None

    def __post_init__(self) -> None:
        if self.page is not None and self.page <= 0:
            raise ValueError(f"page must be positive, got {self.page}")


@dataclasses.dataclass(frozen=True)
class _Unsupported:
    pages: list[int] = dataclasses.field(default_factory=list)


@pytest.mark.parametrize(
    "raw,match",
    [
        ({"flag": 1}, r"^additional_config\.s\.flag must be a bool, got 1$"),
        ({"port": True}, r"^additional_config\.s\.port must be a int, got True$"),
        ({"port": "1"}, r"^additional_config\.s\.port must be a int, got '1'$"),
        ({"ratio": False}, r"^additional_config\.s\.ratio must be a float, got False$"),
        ({"name": 3}, r"^additional_config\.s\.name must be a str, got 3$"),
        (
            {"other": 1},
            r"^additional_config\.s has unknown keys \['other'\]; "
            r"valid keys: \['flag', 'name', 'port', 'ratio'\]$",
        ),
        ("on", r"^additional_config\.s must be a JSON object, got str$"),
    ],
)
def test_class_fields_keep_their_messages(raw, match):
    """The messages the TPU option modules' callers and tests rely on."""
    with pytest.raises(ValueError, match=match):
        config_section.parse(_Classes, "s", raw)


def test_class_fields_accept_their_types():
    raw = {"flag": True, "port": 2, "ratio": 0.5, "name": "x"}
    assert config_section.parse(_Classes, "s", raw) == _Classes(True, 2, 0.5, "x")
    assert config_section.parse(_Classes, "s", None) == _Classes()
    assert config_section.parse(_Classes, "s", {}) == _Classes()


@pytest.mark.parametrize("value", [2, True])
def test_a_float_field_refuses_an_int_and_a_bool(value):
    """A float field takes only a float, as main's sections expect (the
    capacities of ``tpu_moe_exchange`` are written as floats)."""
    with pytest.raises(
        ValueError, match=rf"^additional_config\.s\.ratio must be a float, got {value}$"
    ):
        config_section.parse(_Classes, "s", {"ratio": value})


def test_a_read_only_mapping_is_a_section():
    raw = types.MappingProxyType({"flag": True})
    assert config_section.parse(_Classes, "s", raw) == _Classes(flag=True)


def test_string_annotations_are_resolved():
    raw = {"mode": "pvs", "page": 128, "choice": None}
    assert config_section.parse(_Typed, "t", raw) == _Typed("pvs", 128, None)
    assert config_section.parse(_Typed, "t", {"choice": "off"}).choice == "off"


@pytest.mark.parametrize(
    "raw,match",
    [
        ({"mode": "qk"}, r"^additional_config\.t\.mode must be one of "),
        ({"mode": True}, r"must be one of \['off', 'pvs'\], got True$"),
        ({"page": True}, r"page must be int \| NoneType, got bool True$"),
        ({"page": "128"}, r"page must be int \| NoneType, got str '128'$"),
        (
            {"choice": "qk"},
            r"choice must be one of \['off', 'pvs'\] \| NoneType, got str 'qk'$",
        ),
        ({"choice": 0}, r"choice must be one of"),
        ({"page": 0}, r"^page must be positive, got 0$"),
    ],
)
def test_literal_and_optional_fields_refuse_other_values(raw, match):
    with pytest.raises(ValueError, match=match):
        config_section.parse(_Typed, "t", raw)


def test_an_unsupported_annotation_is_a_type_error():
    with pytest.raises(TypeError, match="unsupported field type"):
        config_section.parse(_Unsupported, "u", {"pages": [1]})
