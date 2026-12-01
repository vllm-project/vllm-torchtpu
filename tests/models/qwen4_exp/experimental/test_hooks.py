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
"""Registration hook of experimental Qwen3.8-Flash."""

from unittest import mock

from vllm_torchtpu.models.qwen4_exp.experimental import hooks


def test_register_runtime_registers_runner_extensions():
    with (
        mock.patch(
            "vllm_torchtpu.compilation.tpu_compiler.register_compile_cache_key"
        ) as cache_key,
        mock.patch(
            "vllm_torchtpu.runner.model_adapters.register_model_adapter"
        ) as model_adapter,
    ):
        hooks.register_runtime()
    assert cache_key.call_args.args == ("qwen4_exp",)
    adapter_archs, make_adapter = model_adapter.call_args.args
    assert set(adapter_archs) == set(hooks.QWEN4_EXP_ARCHITECTURES)
    assert make_adapter is hooks._make_adapter
    factors = cache_key.call_args.kwargs["env_factors"]()
    assert {"model_plan", "model_plan_features"} <= set(factors)
