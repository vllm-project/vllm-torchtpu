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
from types import SimpleNamespace

import pytest

from vllm_torchtpu.compilation import compile_options


def test_defaults_are_off():
    assert compile_options.get(None) == compile_options.CompileOptions()
    config = SimpleNamespace(additional_config={})
    assert compile_options.get(config).lean_aot_forward is False


def test_section_sets_options():
    config = SimpleNamespace(
        additional_config={compile_options.SECTION: {"lean_aot_forward": True}}
    )
    assert compile_options.get(config).lean_aot_forward is True


@pytest.mark.parametrize(
    "section,match",
    [
        ({"lean_aot_forward": 1}, "must be a bool"),
        ({"lean_aot_forward": "true"}, "must be a bool"),
        ({"lean_forward": True}, "unknown keys"),
        (["lean_aot_forward"], "must be a JSON object"),
    ],
)
def test_malformed_section_is_refused(section, match):
    with pytest.raises(ValueError, match=match):
        compile_options.parse(section)
