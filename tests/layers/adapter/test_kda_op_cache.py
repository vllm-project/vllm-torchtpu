# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""KDA registrations are shared by program configuration, not by layer name."""

import weakref
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_torchtpu.layers.adapter.custom_ops import kda_attention_op as ops

pytestmark = pytest.mark.usefixtures("cpu_model_tests")


@pytest.fixture
def registrations(monkeypatch):
    registered = {}

    def register(name, function, *, donate_argnums):
        assert name not in registered
        registered[name] = donate_argnums
        return Mock(side_effect=function)

    monkeypatch.setattr(ops.pallas, "jax_op", register)
    return registered


def _config():
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            block_size=16, get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBNHC
        ),
        model_config=SimpleNamespace(
            architecture="KimiLinearForCausalLM",
            hf_text_config=SimpleNamespace(linear_attn_config={"num_heads": 32}),
        ),
    )


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({}, id="same"),
        pytest.param({"lower_bound": -5.0}, id="lower_bound"),
        pytest.param({"eps": 1e-6}, id="eps"),
        pytest.param({"num_spec_tokens": 3}, id="verify_window"),
        pytest.param({"beta_scale": 2.0}, id="beta_scale"),
    ],
)
def test_layers_share_only_matching_kda_programs(monkeypatch, registrations, overrides):
    build_core = Mock(wraps=ops._build_fused_core)
    monkeypatch.setattr(ops, "_build_fused_core", build_core)
    kwargs = dict(lower_bound=None, eps=1e-5, num_spec_tokens=0, vllm_config=_config())
    dense, pooled = ops.build_kda_ops("layer.0", **kwargs)
    other_dense, other_pooled = ops.build_kda_ops("layer.1", **(kwargs | overrides))

    if overrides:
        assert dense is not other_dense
        assert pooled is not other_pooled
    else:
        assert dense is other_dense
        assert pooled is other_pooled
    count = 2 if overrides else 1
    assert build_core.call_count == count
    assert sorted(registrations.values()) == [(4,)] * count + [(4, 5)] * count


@pytest.mark.parametrize("changed", ["cache_config", "conv_shard_heads"])
def test_pool_config_only_affects_pooled_ops(monkeypatch, registrations, changed):
    monkeypatch.setenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER", "1")
    monkeypatch.setenv("TPU_RAIDEN_KIMIK3_ADMISSION", "1")
    monkeypatch.setenv("TPU_RAIDEN_TRANSFER_PARALLELISM", "8")
    kwargs = dict(lower_bound=None, eps=1e-5, num_spec_tokens=0, vllm_config=_config())
    dense, pooled = ops.build_kda_ops("layer.0", **kwargs)
    if changed == "cache_config":
        kwargs["vllm_config"] = _config()
    else:
        monkeypatch.setenv("TPU_RAIDEN_TRANSFER_PARALLELISM", "4")
    other_dense, other_pooled = ops.build_kda_ops("layer.1", **kwargs)
    assert dense is other_dense
    assert pooled is not other_pooled
    assert len(registrations) == 3


def test_shared_pool_does_not_retain_model_config(registrations):
    class Config(SimpleNamespace):
        pass

    config = Config(cache_config=_config().cache_config)
    ref = weakref.ref(config)
    ops.build_kimi_pooled_kda_op(
        "layer.0", lower_bound=None, eps=1e-5, vllm_config=config
    )
    del config
    assert ref() is None


def test_shared_dense_uses_per_layer_weights_and_state(monkeypatch, registrations):
    def core(*args):
        conv, recurrent, weight = args[4:7]
        return args[0] + weight, conv + 1, recurrent + 2

    monkeypatch.setattr(ops, "_build_fused_core", Mock(return_value=core))
    inputs = [torch.zeros(1) for _ in range(16)]
    for i in range(2):
        op = ops.build_kimi_dispatched_kda_op(f"layer.{i}", lower_bound=None, eps=1e-5)
        conv = torch.zeros(1)
        recurrent = torch.ones(1)
        weight = torch.tensor([float(i)])
        inputs[4:7] = conv, recurrent, weight
        torch.testing.assert_close(op(*inputs), weight)
        torch.testing.assert_close(conv, torch.ones(1))
        torch.testing.assert_close(recurrent, torch.full((1,), 3.0))
    assert len(registrations) == 1


def test_shared_pool_reads_final_block_size_and_writes_back(monkeypatch, registrations):
    config = _config()
    core = Mock(side_effect=lambda *args, **kwargs: (args[0] + 2, args[4] + 1))
    monkeypatch.setattr(ops, "_pooled_kda_core", core)
    first = ops.build_kimi_pooled_kda_op(
        "layer.0", lower_bound=None, eps=1e-5, vllm_config=config
    )
    # A different VllmConfig can still share the same finalized CacheConfig.
    other = _config()
    other.cache_config = config.cache_config
    second = ops.build_kimi_pooled_kda_op(
        "layer.1", lower_bound=None, eps=1e-5, vllm_config=other
    )
    config.cache_config.block_size = 256
    inputs = [torch.zeros(1) for _ in range(13)]
    pools = [torch.zeros(1), torch.full((1,), 10.0)]
    for call, pool in zip((first, second), pools, strict=True):
        inputs[4] = pool
        result = call(*inputs)
        torch.testing.assert_close(result, torch.full((1,), 2.0))
        assert core.call_args.kwargs["pool_block_tokens"] == 256
    torch.testing.assert_close(pools[0], torch.ones(1))
    torch.testing.assert_close(pools[1], torch.full((1,), 11.0))
    assert len(registrations) == 1
