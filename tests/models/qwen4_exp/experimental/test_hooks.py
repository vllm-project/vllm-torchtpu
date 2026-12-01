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

import pytest

from vllm_torchtpu.models.qwen4_exp.experimental import hooks


def test_register_runtime_registers_runner_extensions():
    with (
        mock.patch(
            "vllm_torchtpu.compilation.tpu_compiler.register_compile_cache_key"
        ) as cache_key,
        mock.patch(
            "vllm_torchtpu.runner.model_adapters.register_model_adapter"
        ) as model_adapter,
        mock.patch(
            "vllm_torchtpu.spec_decode.proposer_registry.register_draft_proposer"
        ) as draft_proposer,
        mock.patch(
            "vllm_torchtpu.models.qwen4_exp.experimental.runner.metadata."
            "_install_block_table_version"
        ) as block_table_version,
    ):
        hooks.register_runtime()
    owners = {c.args[0]: c.kwargs for c in cache_key.call_args_list}
    assert set(owners) == {"qwen4_exp", "qwen4_exp_megakernel"}
    adapter_archs, make_adapter = model_adapter.call_args.args
    assert set(adapter_archs) == set(hooks.QWEN4_EXP_ARCHITECTURES)
    assert make_adapter is hooks._make_adapter
    draft_archs, make_draft = draft_proposer.call_args.args
    assert tuple(draft_archs) == ("Qwen4ExpMTP",)
    assert make_draft is hooks._make_draft_proposer
    block_table_version.assert_called_once_with()
    # The registry calls env_factors(vllm_config).
    factors = owners["qwen4_exp"]["env_factors"](None)
    assert {"model_plan", "model_plan_features"} <= set(factors)
    mk_factors = owners["qwen4_exp_megakernel"]["env_factors"](None)
    assert "VLLM_TPU_MK_DRAFT" in mk_factors["mk_env"]
    from vllm_torchtpu import envs as shared_envs

    assert hooks._freeze_mk_envs in shared_envs._freeze_hooks


def test_runner_registers_runtime_before_the_shared_init():
    from vllm_torchtpu.models.qwen4_exp.experimental.runner import runner
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    order = []
    with (
        mock.patch.object(
            hooks, "register_runtime", side_effect=lambda: order.append("hooks")
        ),
        mock.patch.object(
            TPUModelRunner,
            "__init__",
            side_effect=lambda *a, **k: order.append("init") or _stop(),
        ),
        pytest.raises(_Stop),
    ):
        runner.Qwen38Runner()
    assert order == ["hooks", "init"]


class _Stop(Exception):
    pass


def _stop():
    raise _Stop
