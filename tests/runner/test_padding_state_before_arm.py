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
"""VLLM_TPU_PADDING_STATE_BEFORE_ARM: TPUModelRunner.load_model creates the MoE
padded-row state before the model adapter's bind_model arms the fused MoE decode
kernel, so FUSED_MOE_DECODE_KERNEL_PADDING_MASK finds it at arming. Off, the
state is created where it is without the knob, after the drafter."""

import contextlib
from types import SimpleNamespace as NS

import pytest
import torch

from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.runner import tpu_runner as runner_module
from vllm_torchtpu.runner.model_adapters import ModelAdapter
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

ENV = "VLLM_TPU_PADDING_STATE_BEFORE_ARM"


class _Bound(Exception):
    """Stops load_model at the adapter's bind_model."""


class _TorchOnCpu:
    """tpu_runner's ``torch`` with ``torch.device("tpu")`` on the CPU."""

    def __getattr__(self, name):
        return getattr(torch, name)

    @staticmethod
    def device(name):
        return torch.device("cpu")


def _runner():
    runner = object.__new__(TPUModelRunner)
    runner._token_padding_state = None
    runner.max_num_tokens = 64
    runner.max_num_reqs = 8
    runner.device = "cpu"
    runner.drafter = None
    runner.lora_config = None
    runner.vllm_config = NS(
        parallel_config=NS(use_sequence_parallel_moe=False), quant_config=None
    )
    runner._bf16_moe_skip_policy = NS(enabled=False)
    return runner


@pytest.fixture(autouse=True)
def _no_state(monkeypatch):
    monkeypatch.setenv("TPU_MOE_SKIP_PADDED_TOKENS", "1")
    token_padding.set_padding_state(None)
    yield
    token_padding.set_padding_state(None)


def test_create_installs_the_state(monkeypatch):
    runner = _runner()
    runner.model = torch.nn.Linear(2, 2)
    runner._create_token_padding_state()
    state = runner._token_padding_state
    assert state is not None and token_padding._padding_state is state
    assert state.local_padding_mask.shape[0] >= runner.max_num_tokens


@pytest.mark.parametrize("before", [False, True])
def test_bind_model_sees_the_state_only_with_the_knob(monkeypatch, before):
    """load_model up to the adapter's bind_model, the point where Qwen's adapter
    arms the target's fused MoE decode layers (arm_model with padding_mask)."""
    monkeypatch.setenv(ENV, "1" if before else "0")
    runner = _runner()
    model = torch.nn.Linear(2, 2)
    seen = []

    def bind_model(m):
        seen.append(token_padding._padding_state)
        raise _Bound

    no_op = {
        name: lambda self, *a, **k: None for name in ModelAdapter.__abstractmethods__
    }
    adapter = type("_BindOnlyAdapter", (ModelAdapter,), no_op)()
    adapter.bind_model = bind_model
    runner.kv_cache_manager = NS()
    runner.device_config = NS(device=None)
    runner.is_pooling_model = True
    runner.model_config = NS(quantization=None)
    runner.load_config = NS()
    runner.mesh = None
    runner._check_model_adapter_support = lambda: None
    runner._resolve_bf16_moe_skip_policy = lambda: NS(enabled=False)
    monkeypatch.setattr(runner_module, "torch", _TorchOnCpu())
    monkeypatch.setattr(runner_module, "select_model_adapter", lambda r: adapter)
    monkeypatch.setattr(runner_module, "get_tpu_quantization_config", lambda c: None)
    monkeypatch.setattr(
        runner_module,
        "get_model_loader",
        lambda c: NS(load_model=lambda vllm_config, model_config: model),
    )
    monkeypatch.setattr(runner_module, "validate_online_fp8", lambda m, q: None)
    monkeypatch.setattr(
        runner_module,
        "set_vllm_model_wrapper_context",
        lambda **kw: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        runner_module, "set_current_vllm_config", lambda c: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        runner_module.moe_skip_policy,
        "bf16_policy_scope",
        lambda p: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        runner_module.expert_placement, "reset_model_state", lambda: None
    )
    with pytest.raises(_Bound):
        runner.load_model()
    (state,) = seen
    if before:
        assert state is not None and state is runner._token_padding_state
    else:
        assert state is None and runner._token_padding_state is None


def test_knob_keys_the_compile_cache_only_when_set(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    assert ENV in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    unset = tpu_compiler._tpu_compile_env_factors()
    assert ENV not in unset
    monkeypatch.setenv(ENV, "0")
    assert tpu_compiler._tpu_compile_env_factors() == unset
    monkeypatch.setenv(ENV, "1")
    on = tpu_compiler._tpu_compile_env_factors()
    assert on.pop(ENV) == "1" and on == unset
    for off in ("false", "OFF", " no "):
        monkeypatch.setenv(ENV, off)
        assert tpu_compiler._tpu_compile_env_factors() == unset
