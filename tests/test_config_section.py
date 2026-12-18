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
"""config_section.typed_fields: the typed field loop of the section parser and
the connector options reader."""

import dataclasses
import re

import pytest

from vllm_torchtpu import config_section
from vllm_torchtpu.distributed.kv_transfer import connector_options


@dataclasses.dataclass(frozen=True)
class _Options:
    flag: bool = False
    count: int = 0


def _must_be(name: str, want: type) -> str:
    return f"{name} must be a {want.__name__}"


def test_only_the_fields_are_returned():
    """A key that names no field is the caller's to judge."""
    values = config_section.typed_fields(
        _Options, {"flag": True, "other": "x"}, must_be=_must_be
    )
    assert values == {"flag": True}


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"flag": 1}, "flag must be a bool, got 1"),
        ({"flag": "true"}, "flag must be a bool, got 'true'"),
        ({"count": True}, "count must be a int, got True"),
        ({"count": 1.0}, "count must be a int, got 1.0"),
        ({"count": "1"}, "count must be a int, got '1'"),
    ],
)
def test_a_value_must_have_exactly_its_fields_type(raw, message):
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        config_section.typed_fields(_Options, raw, must_be=_must_be)


def test_a_negative_int_is_refused_only_when_the_caller_asks():
    assert config_section.typed_fields(_Options, {"count": -1}, must_be=_must_be) == {
        "count": -1
    }
    with pytest.raises(ValueError, match="^count must be a int, got -1$"):
        config_section.typed_fields(
            _Options, {"count": -1}, must_be=_must_be, non_negative_ints=True
        )
    assert config_section.typed_fields(
        _Options, {"count": 0}, must_be=_must_be, non_negative_ints=True
    ) == {"count": 0}


def test_the_section_parser_and_the_connector_reader_share_the_loop(monkeypatch):
    """Both readers check their values with typed_fields, so the two cannot
    drift apart again; the connector reader adds only the non-negative rule."""
    calls = []
    real = config_section.typed_fields

    def recording(options_cls, raw, **kwargs):
        calls.append((options_cls, kwargs.get("non_negative_ints", False)))
        return real(options_cls, raw, **kwargs)

    monkeypatch.setattr(config_section, "typed_fields", recording)
    assert config_section.parse(_Options, "tpu_x", {"flag": True}).flag
    options_cls = connector_options.RaidenTransferOptions
    assert connector_options.read_options(options_cls, {"async_register": True})
    assert calls == [(_Options, False), (options_cls, True)]
