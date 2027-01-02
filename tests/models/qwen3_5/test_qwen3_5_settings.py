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
"""Tests for the Qwen3.5 settings parser (models/qwen3_5/settings.py)."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Literal

import pytest

from vllm_torchtpu.models.qwen3_5 import settings

QWEN35 = "Qwen3_5MoeForConditionalGeneration"


@dataclasses.dataclass(frozen=True)
class _Schema:
    """A stand-in schema with one field of every supported kind."""

    a_bool: bool = False
    a_float: float = 1.0
    a_int: int = 0
    a_mode: Literal["off", "pvs"] = "off"
    a_str: str = ""
    an_optional: int | None = None
    an_optional_mode: Literal["off", "pvs"] | None = None


@pytest.fixture
def schema(monkeypatch):
    monkeypatch.setattr(settings, "Qwen35Settings", _Schema)
    return _Schema


def _model_config(architecture: str, architectures: list[str] | None = None):
    """A model config as vLLM resolves it: the declared list and the
    architecture picked from it (the one config hooks dispatch on)."""
    return SimpleNamespace(
        architecture=architecture,
        architectures=[architecture] if architectures is None else architectures,
    )


def _vllm_config(arch: str | None, additional) -> SimpleNamespace:
    model_config = None if arch is None else _model_config(arch)
    return SimpleNamespace(model_config=model_config, additional_config=additional)


def test_empty_section_gives_defaults():
    assert settings.parse(None) == settings.Qwen35Settings()
    assert settings.parse({}) == settings.Qwen35Settings()


@pytest.mark.parametrize("raw", ["x", ["a"], 3, True])
def test_section_must_be_an_object(raw):
    with pytest.raises(ValueError, match="must be a JSON object"):
        settings.parse(raw)


def test_unknown_key_is_rejected_with_the_known_keys():
    with pytest.raises(ValueError, match=r"qwen3_5 has unknown keys \['typo'\]"):
        settings.parse({"typo": True})


def test_unknown_key_lists_the_schema(schema):
    with pytest.raises(ValueError, match=r"valid keys: \['a_bool', 'a_float'"):
        settings.parse({"a_boll": True})


def test_valid_values_are_accepted(schema):
    parsed = settings.parse(
        {
            "a_bool": True,
            "a_float": 2.0,
            "a_int": 3,
            "a_mode": "pvs",
            "a_str": "x",
            "an_optional": None,
            "an_optional_mode": "pvs",
        }
    )
    assert parsed == _Schema(
        a_bool=True,
        a_float=2.0,
        a_int=3,
        a_mode="pvs",
        a_str="x",
        an_optional=None,
        an_optional_mode="pvs",
    )
    assert settings.parse({"an_optional": 7}).an_optional == 7
    assert settings.parse({"an_optional_mode": None}).an_optional_mode is None
    assert settings.parse({"a_float": 0.5}).a_float == 0.5


@pytest.mark.parametrize(
    "key,value",
    [
        ("a_bool", 1),
        ("a_bool", "true"),
        ("a_bool", None),
        ("a_int", True),
        ("a_int", 1.5),
        ("a_int", "3"),
        ("a_float", False),
        ("a_float", 2),
        ("a_float", "1.0"),
        ("a_str", 3),
        ("a_mode", "qk"),
        ("a_mode", True),
        ("an_optional", "7"),
        ("an_optional", False),
        ("an_optional_mode", "qk"),
        ("an_optional_mode", True),
        ("an_optional_mode", 0),
    ],
)
def test_wrongly_typed_value_is_rejected(schema, key, value):
    with pytest.raises(ValueError, match=f"\\.qwen3_5\\.{key} must be"):
        settings.parse({key: value})


def test_an_optional_literal_names_its_values_when_refused(schema):
    with pytest.raises(
        ValueError, match=r"must be one of \['off', 'pvs'\] \| NoneType, got str 'qk'"
    ):
        settings.parse({"an_optional_mode": "qk"})


@pytest.mark.parametrize(
    "arch,expected",
    [
        (QWEN35, True),
        ("Qwen3_5ForConditionalGeneration", False),
        ("Qwen3_5MoeForCausalLM", False),
        ("Qwen3_5ForCausalLM", False),
        ("LlamaForCausalLM", False),
    ],
)
def test_is_qwen3_5(arch, expected):
    assert settings.is_qwen3_5(_model_config(arch)) is expected


@pytest.mark.parametrize(
    "resolved, declared, expected",
    [
        # vLLM resolved another name of the list: its hook ran, not ours.
        ("Qwen3_5ForCausalLM", ["Qwen3_5ForCausalLM", QWEN35], False),
        # vLLM resolved ours from a list that also names another one.
        (QWEN35, [QWEN35, "Qwen3_5ForCausalLM"], True),
        (QWEN35, ["SomethingElse", QWEN35], True),
    ],
)
def test_is_qwen3_5_follows_the_resolved_architecture(resolved, declared, expected):
    assert settings.is_qwen3_5(_model_config(resolved, declared)) is expected


def test_is_qwen3_5_without_a_model_config():
    assert settings.is_qwen3_5(None) is False


def test_get_parses_the_section_for_qwen3_5(schema):
    cfg = _vllm_config(QWEN35, {"qwen3_5": {"a_bool": True}, "other": 1})
    assert settings.get(cfg) == _Schema(a_bool=True)


def test_get_validates_the_section_for_qwen3_5():
    with pytest.raises(ValueError, match="qwen3_5 has unknown keys"):
        settings.get(_vllm_config(QWEN35, {"qwen3_5": {"typo": 1}}))


@pytest.mark.parametrize("arch", [QWEN35, "LlamaForCausalLM", None])
@pytest.mark.parametrize("additional", [None, {}, {"other": 1}])
def test_get_defaults_without_a_section(additional, arch):
    assert settings.get(_vllm_config(arch, additional)) == settings.Qwen35Settings()


@pytest.mark.parametrize("arch", ["LlamaForCausalLM", "Qwen3_5ForCausalLM", None])
def test_get_rejects_a_section_on_another_model(arch):
    with pytest.raises(ValueError, match="is not Qwen3.5"):
        settings.get(_vllm_config(arch, {"qwen3_5": {}}))
