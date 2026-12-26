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
"""Defaults that the NemotronH config hook sets."""

from types import SimpleNamespace

from vllm_torchtpu.compilation import compile_options
from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.config import apply_defaults
from vllm_torchtpu.runner import decode_only_buckets
from vllm_torchtpu.worker import cpu_pinning


def test_defaults_turn_on_pinning_and_dispatch_shortcuts():
    vllm_config = SimpleNamespace(additional_config={})
    apply_defaults(vllm_config)
    assert cpu_pinning.enabled(vllm_config)
    assert cpu_pinning.serving_core_enabled(vllm_config)
    assert vllm_config.additional_config[compile_options.SECTION] == {
        "fast_compiled_call": True,
        "lean_aot_forward": True,
        "direct_split_call": True,
    }
    assert vllm_config.additional_config[decode_only_buckets.KEY] is True


def test_user_values_win():
    vllm_config = SimpleNamespace(
        additional_config={
            cpu_pinning.KEY: False,
            cpu_pinning.SERVING_CORE_KEY: False,
            compile_options.SECTION: {"fast_compiled_call": False},
            decode_only_buckets.KEY: False,
        }
    )
    apply_defaults(vllm_config)
    assert vllm_config.additional_config[decode_only_buckets.KEY] is False
    assert not cpu_pinning.enabled(vllm_config)
    assert not cpu_pinning.serving_core_enabled(vllm_config)
    assert (
        vllm_config.additional_config[compile_options.SECTION]["fast_compiled_call"]
        is False
    )
